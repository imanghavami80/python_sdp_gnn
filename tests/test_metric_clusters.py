"""Step-6 clustering candidates: metric clusters, local heads, defect-rate feature, cleaner experts."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from thesis_project.models import NDGEncoderConfig
from thesis_project.models.cluster_fusion import ClusterFusionRouter
from thesis_project.models.metric_clusters import (
    LocalClusterHeads, cluster_defect_rate_feature, fit_metric_clusters, soft_memberships,
)
from thesis_project.training.ndg import make_model
from thesis_project.training.within_project import split_files

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import evaluate_ndg_within_project as runner


def blobs(n=60, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    x[: n // 3, 0] += 6
    x[n // 3: 2 * n // 3, 1] += 6
    return x


def small_config(**changes):
    base = NDGEncoderConfig(metrics_dim=4, ast_dim=8, cfg_dim=8, num_edge_types=2, ndg_node_dim=7,
                            hidden_dim=8, output_dim=8, heads=2, dropout=0., attention_dropout=0.)
    return replace(base, **changes)


def inputs(n=24):
    torch.manual_seed(13)
    return dict(metrics_x=torch.randn(n, 4), ndg_node_x=torch.randn(n, 7),
                ast_x=torch.randn(n, 8), cfg_x=torch.randn(n, 8),
                view_mask=torch.ones(n, 4, dtype=torch.bool),
                edge_index=torch.tensor([list(range(n - 1)), list(range(1, n))]),
                edge_type=torch.zeros(n - 1, dtype=torch.long))


def test_metric_clusters_are_reproducible_and_memberships_sum_to_one():
    x = blobs()
    first, tau = fit_metric_clusters(x, np.ones(len(x)), 3, 43)
    second, tau2 = fit_metric_clusters(x, np.ones(len(x)), 3, 43)
    np.testing.assert_array_equal(first, second)
    assert tau == tau2 > 0
    q = soft_memberships(torch.as_tensor(x), torch.as_tensor(first), tau)
    torch.testing.assert_close(q.sum(1), torch.ones(len(x), dtype=q.dtype))
    assert len(np.unique(q.argmax(1).numpy())) == 3


def test_local_heads_start_as_the_global_model():
    torch.manual_seed(43)
    ordinary = make_model(small_config(), torch.device('cpu'))
    torch.manual_seed(43)
    local = make_model(small_config(cluster_method='local-heads'), torch.device('cpu'))
    for name, value in ordinary.state_dict().items():
        torch.testing.assert_close(value, local.state_dict()[name], rtol=0, atol=0)
    x = inputs()
    local.local_heads.initialize(x['metrics_x'], torch.arange(16), np.ones(16), 43)
    ordinary.eval(); local.eval()
    with torch.no_grad():
        torch.testing.assert_close(ordinary(**x), local(**x), rtol=0, atol=0)
    # Corrections are trainable and cluster-specific.
    with torch.no_grad():
        local.local_heads.bias.copy_(torch.tensor([1., -1., 0.]))
        assert (ordinary(**x) - local(**x)).abs().max() > .01


def test_local_heads_refuse_to_predict_before_fitting():
    heads = LocalClusterHeads(4, 8, 3)
    with pytest.raises(ValueError, match='fitted'):
        heads(torch.randn(5, 8), torch.randn(5, 4))


def test_defect_rate_feature_never_reads_held_out_or_own_fold_labels():
    x = blobs()
    paths = [f'f{i // 2}' for i in range(len(x))]  # two classes per source file
    y = np.array([1., 0., 0.] * 20)
    train = np.arange(40)
    hidden = y.copy(); hidden[40:] = np.nan
    feature, meta = cluster_defect_rate_feature(x, hidden, train, paths, 3, 43)
    assert np.isfinite(feature).all() and abs(feature[train].mean()) < 1e-9
    assert meta['training_hard_counts'] and len(meta['training_rates']) == 3
    # Held-out labels cannot matter: they are not even passed.
    other = hidden.copy(); other[40:] = 1
    np.testing.assert_array_equal(feature, cluster_defect_rate_feature(x, other, train, paths, 3, 43)[0])
    # A training row's own label (and its source-file partner's) never enters its raw value.
    flipped = hidden.copy(); flipped[0] = 1 - flipped[0]
    raw = lambda labels: cluster_defect_rate_feature(x, labels, train, paths, 3, 43, standardize=False)[0]
    assert raw(hidden)[0] == raw(flipped)[0] and raw(hidden)[1] == raw(flipped)[1]


def test_zero_expert_init_starts_identical_to_the_baseline():
    torch.manual_seed(43)
    ordinary = make_model(small_config(), torch.device('cpu'))
    torch.manual_seed(43)
    clustered = make_model(small_config(fusion_method='cluster', fusion_expert_init='zero'), torch.device('cpu'))
    x = inputs()
    clustered.eval(); ordinary.eval()
    with torch.no_grad():
        views = clustered.encoder(**x, return_fusion_inputs=True)
        clustered.encoder.late_fusion.cluster_router.initialize(views[:16], x['view_mask'][:16], torch.ones(16), 43)
        torch.testing.assert_close(ordinary(**x), clustered(**x), rtol=0, atol=1e-6)


def test_clean_routing_uses_supplied_dropout_free_views_in_training():
    generator = torch.Generator().manual_seed(7)
    views = torch.randn(30, 4, 8, generator=generator)
    mask = torch.ones(30, 4, dtype=torch.bool)
    router = ClusterFusionRouter(8, routing_input='clean')
    router.initialize(views, mask, torch.ones(30), 43)
    router.train()
    with pytest.raises(ValueError, match='Clean routing'):
        router(views, mask, torch.zeros(30, 4))
    router.routing_views = views
    _, clean = router(views + torch.randn(30, 4, 8, generator=generator), mask, torch.zeros(30, 4))
    router.eval()
    _, reference = router(views, mask, torch.zeros(30, 4))
    torch.testing.assert_close(clean['cluster_membership'], reference['cluster_membership'])


@pytest.mark.parametrize('extra', [['--cluster-method', 'local-heads'], ['--cluster-method', 'defect-rate'],
                                   ['--fusion', 'cluster', '--fusion-expert-init', 'zero',
                                    '--fusion-routing-input', 'clean', '--cluster-method', 'defect-rate']])
def test_end_to_end_clustering_methods_hide_test_labels_and_reload(tmp_path, monkeypatch, extra):
    rng = np.random.default_rng(42)
    n = 40
    names = [f'file_{i}' for i in range(n)]
    base = runner.common.BaseNDGProject('p', names, names, rng.normal(size=(n, 4)).astype('float32'),
                                       np.array([0, 1] * 20, dtype='float32'),
                                       np.array([np.arange(n - 1), np.arange(1, n)]), np.zeros(n - 1, dtype='int64'))
    split = split_files(names, names, base.y, 42)
    index = pd.DataFrame(dict(dataset_name='p', name=names, label=base.y))
    lookup = {('p', name): rng.normal(size=8).astype('float32') for name in names}
    args = runner.parse_args(['--ndg-epochs', '4', '--min-epochs', '2', '--patience', '2',
                              '--embedding-dim', '8', '--hidden-dim', '8', *extra])
    args.ndg_node_feature_names = [f'feature_{i}' for i in range(7)]
    config = small_config(fusion_method=args.fusion, fusion_expert_init=args.fusion_expert_init,
                          fusion_routing_input=args.fusion_routing_input, cluster_method=args.cluster_method)
    monkeypatch.setattr(runner, 'train_upstream', lambda *a: (lookup, {'selected_epochs': 1}, []))
    _, pred = runner.run_project(base, split, index, {}, index, ({},) * 4, [], config, args,
                                 torch.device('cpu'), tmp_path / 'a')
    altered = base.y.copy(); altered[split['test']] = 1 - altered[split['test']]
    changed_index = index.copy(); changed_index.label = altered
    _, changed = runner.run_project(replace(base, y=altered), split, changed_index, {}, changed_index, ({},) * 4, [], config,
                                    args, torch.device('cpu'), tmp_path / 'b')
    np.testing.assert_array_equal(pred.probability, changed.probability)
    saved = torch.load(tmp_path / 'a/ndg_encoder.pt', weights_only=False)
    assert saved['metric_clustering']['clusters'] == 3
    assert (tmp_path / 'a/metric_clustering.json').exists()
    model = make_model(NDGEncoderConfig(**saved['encoder_config']), torch.device('cpu'))
    model.load_state_dict(saved['model_state_dict']); model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(**saved['model_inputs'])).numpy()[split['test']]
    np.testing.assert_allclose(p, pred.probability, atol=1e-6)


def test_clustering_options_are_validated():
    with pytest.raises(SystemExit):
        runner.parse_args(['--fusion-expert-init', 'zero'])
    with pytest.raises(SystemExit):
        runner.parse_args(['--metric-clusters', '4'])
    assert runner.parse_args(['--cluster-method', 'local-heads', '--metric-clusters', '4']).metric_clusters == 4
