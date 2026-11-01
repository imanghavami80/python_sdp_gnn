"""Synthetic routing and mocked integration checks; no experiment training."""
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from thesis_project.models import NDGEncoderConfig
from thesis_project.models.cluster_fusion import ClusterFusionRouter
from thesis_project.training.ndg import ProjectGraph, make_model, model_inputs
from thesis_project.training.within_project import initialize_fusion, split_files, train_masked

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import evaluate_ndg_within_project as runner


def synthetic_views(n=48, d=8):
    generator = torch.Generator().manual_seed(7)
    views = torch.randn(n, 4, d, generator=generator)
    views[:n//2, :, 0] += 5
    views[n//2:, :, 0] -= 5
    mask = torch.ones(n, 4, dtype=torch.bool)
    mask[::5, 3] = False
    return views, mask


def initialized_router(views, mask, routing='cluster', clusters=3):
    torch.manual_seed(9)
    router = ClusterFusionRouter(views.size(-1), clusters=clusters, routing=routing)
    router.initialize(views[:32], mask[:32], torch.ones(32), 43)
    return router


def test_normalization_masks_missing_views_and_equalizes_scale():
    views, mask = synthetic_views()
    first = ClusterFusionRouter.normalized(views, mask)
    altered = views.clone()
    altered[:, 0] *= 1000
    altered[:, 1] *= .001
    altered[~mask] = float('nan')
    second = ClusterFusionRouter.normalized(altered, mask)
    torch.testing.assert_close(first, second, atol=1e-6, rtol=1e-5)
    assert second[~mask].eq(0).all()
    torch.testing.assert_close(second.norm(dim=-1)[mask], torch.ones_like(second.norm(dim=-1)[mask]))


def test_router_fit_is_reproducible_and_heldout_features_never_fit_centers():
    views, mask = synthetic_views()
    first = initialized_router(views, mask)
    altered = views.clone()
    altered[32:] *= -100
    second = initialized_router(altered, mask)
    torch.testing.assert_close(first.centroids, second.centroids, rtol=0, atol=0)
    first.update_centroids(views[:32], mask[:32], torch.ones(32))
    second.update_centroids(altered[:32], mask[:32], torch.ones(32))
    torch.testing.assert_close(first.centroids, second.centroids, rtol=0, atol=0)
    assert first.initialized
    assert 'centroids' in first.state_dict()
    assert first.centroids.requires_grad is False


def test_each_expert_and_final_fusion_mask_missing_views_and_sum_to_one():
    views, mask = synthetic_views()
    router = initialized_router(views, mask)
    logits = torch.zeros(len(views), 4)
    weights, info = router(views, mask, logits)
    torch.testing.assert_close(weights.sum(1), torch.ones(len(views)))
    torch.testing.assert_close(info['expert_view_weights'].sum(2), torch.ones(len(views), 3))
    assert weights[~mask].eq(0).all()
    assert info['expert_view_weights'].masked_select(~mask[:, None, :].expand(-1, 3, -1)).eq(0).all()
    torch.testing.assert_close(info['fusion_routes'].sum(1), torch.ones(len(views)))
    assert (weights-torch.softmax(logits.masked_fill(~mask, -1e9), -1)).abs().mean() > .001
    altered = views.clone()
    altered[~mask] = float('nan')
    changed, changed_info = router(altered, mask, logits)
    torch.testing.assert_close(changed, weights)
    torch.testing.assert_close(changed_info['fusion_routes'], info['fusion_routes'])


def test_uniform_control_has_identical_parameters_but_uniform_effective_routes():
    views, mask = synthetic_views()
    learned = initialized_router(views, mask)
    control = initialized_router(views, mask, routing='uniform')
    for name, parameter in learned.state_dict().items():
        torch.testing.assert_close(parameter, control.state_dict()[name])
    _, real = learned(views, mask, torch.zeros(48, 4))
    _, uniform = control(views, mask, torch.zeros(48, 4))
    torch.testing.assert_close(uniform['fusion_routes'], torch.full((48, 3), 1/3))
    assert (real['fusion_routes']-uniform['fusion_routes']).abs().max() > .01


def test_centroid_update_handles_temporarily_empty_cluster_and_missing_training_view():
    views, mask = synthetic_views()
    mask[:, 3] = False
    router = initialized_router(views, mask)
    assert not router.centroid_mask[:, 3].any()
    for _ in range(3):
        router.update_centroids(views[:2], mask[:2], torch.ones(2))
    assert torch.isfinite(router.centroids).all()
    q = router.memberships(router.normalized(views, mask), mask)
    assert torch.isfinite(q).all()
    torch.testing.assert_close(q.sum(1), torch.ones(48))


def config(fusion='cluster', routing='cluster'):
    return NDGEncoderConfig(metrics_dim=4, ast_dim=8, cfg_dim=8, num_edge_types=2,
                            ndg_node_dim=7, hidden_dim=8, output_dim=8, heads=2,
                            dropout=0., attention_dropout=0., fusion_method=fusion,
                            fusion_routing=routing)


def graph_inputs(n=24):
    torch.manual_seed(13)
    return dict(metrics_x=torch.randn(n, 4), ndg_node_x=torch.randn(n, 7),
                ndg_structural_x=torch.empty(n, 0), ast_x=torch.randn(n, 8), cfg_x=torch.randn(n, 8),
                view_mask=torch.ones(n, 4, dtype=torch.bool),
                edge_index=torch.tensor([list(range(n-1)), list(range(1, n))]),
                edge_type=torch.zeros(n-1, dtype=torch.long))


def bootstrap(model, x):
    model.eval()
    with torch.no_grad():
        views = model.encoder(**x, return_fusion_inputs=True)
    model.encoder.late_fusion.cluster_router.initialize(views[:16], x['view_mask'][:16], torch.ones(16), 43)


def test_shared_parameter_initialization_matches_baseline_and_active_fusion_differs():
    torch.manual_seed(43)
    ordinary = make_model(config('gated'), torch.device('cpu'))
    state = torch.get_rng_state().clone()
    torch.manual_seed(43)
    mixture = make_model(config(), torch.device('cpu'))
    assert torch.equal(state, torch.get_rng_state())
    for name, parameter in ordinary.state_dict().items():
        torch.testing.assert_close(parameter, mixture.state_dict()[name], rtol=0, atol=0)
    x = graph_inputs()
    bootstrap(mixture, x)
    ordinary.eval()
    mixture.eval()
    _, base = ordinary.encoder(**x, return_attention=True)
    _, routed = mixture.encoder(**x, return_attention=True)
    torch.testing.assert_close(base['ndg_embeddings'], routed['ndg_embeddings'], rtol=0, atol=0)
    assert (base['view_weights']-routed['view_weights']).abs().mean() > .001
    assert not torch.allclose(ordinary(**x), mixture(**x))


def test_expert_gradients_are_active_at_first_backward_and_do_not_change_ndg_encoding():
    model = make_model(config(), torch.device('cpu'))
    x = graph_inputs()
    bootstrap(model, x)
    logits = model(**x)
    torch.nn.functional.binary_cross_entropy_with_logits(logits[:16], torch.tensor([0., 1.]*8)).backward()
    router = model.encoder.late_fusion.cluster_router
    assert router.queries.grad.abs().sum() > 0
    assert router.bias.grad.abs().sum() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    _, first = model.encoder(**x, return_attention=True)
    x['metrics_x'] += 100
    x['ast_x'] *= 20
    x['cfg_x'] *= -10
    _, second = model.encoder(**x, return_attention=True)
    torch.testing.assert_close(first['ndg_embeddings'], second['ndg_embeddings'])


@pytest.mark.parametrize('mode,routing', [('gated','cluster'), ('cluster','cluster'), ('cluster','uniform')])
def test_runner_masking_source_weights_artifacts_and_checkpoint_replay(tmp_path, monkeypatch, mode, routing):
    rng = np.random.default_rng(42)
    n = 40
    names = [f'class_{i}' for i in range(n)]
    paths = [f'/tmp/source_{i//2}.java' for i in range(n)]
    labels = np.repeat([0,1]*10, 2).astype('float32')
    base = runner.common.BaseNDGProject('p', names, paths, rng.normal(size=(n,4)).astype('float32'),
        labels, np.array([np.arange(n-1), np.arange(1,n)]), np.zeros(n-1, dtype='int64'),
        np.empty((n,0), dtype='float32'))
    split = split_files(names, paths, labels, 43)
    index = pd.DataFrame(dict(dataset_name='p', name=names, label=labels))
    lookup = {('p',name):rng.normal(size=8).astype('float32') for name in names}
    options = ['--seed','43', '--embedding-dim','8', '--fusion',mode]
    if mode == 'cluster':
        options += ['--fusion-routing',routing]
    args = runner.parse_args(options)
    args.ndg_node_feature_names = [f'feature_{i}' for i in range(7)]

    def upstream(view, data, parts, *unused):
        assert data.iloc[parts['test']].label.eq(0).all()
        return lookup, {'selected_epochs':1}, []

    def mock_train(model, graph, train, validation, stage):
        assert torch.isnan(graph.y[split['test']]).all()
        assert stage.seed == 43
        assert graph.metrics_x.shape[1] == 4
        if mode == 'cluster':
            weights = initialize_fusion(model, graph, train, stage.seed)
            torch.testing.assert_close(weights, torch.full((len(train),), .5))
            # Exercise exactly the production refresh API, without an optimizer.
            with torch.no_grad():
                views = model.encoder(**model_inputs(graph), return_fusion_inputs=True)
            model.encoder.late_fusion.cluster_router.update_centroids(views[train], graph.view_mask[train], weights)
        return 1, .5, [dict(epoch=1, train_loss=.5, validation_loss=.5)]

    monkeypatch.setattr(runner,'train_upstream',upstream)
    monkeypatch.setattr(runner,'train_masked',mock_train)
    row, predicted = runner.run_project(base, split, index, {}, index, ({},)*4, [],
                                        config(mode,routing), args, torch.device('cpu'), tmp_path/'a')
    changed_labels = labels.copy()
    changed_labels[split['test']] = 1-changed_labels[split['test']]
    altered = index.copy()
    altered.label = changed_labels
    _, second = runner.run_project(replace(base,y=changed_labels),split,altered,{},altered,({},)*4,[],
                                    config(mode,routing),args,torch.device('cpu'),tmp_path/'b')
    np.testing.assert_array_equal(predicted.probability, second.probability)
    saved = torch.load(tmp_path/'a/ndg_encoder.pt', weights_only=False)
    model = make_model(NDGEncoderConfig(**saved['encoder_config']),torch.device('cpu'))
    model.load_state_dict(saved['model_state_dict'])
    model.eval()
    with torch.no_grad():
        replay = model(**saved['model_inputs']).sigmoid().numpy()[split['test']]
    np.testing.assert_allclose(replay, predicted.probability, atol=1e-7)
    assert row['fusion'] == mode
    if mode == 'cluster':
        summary = json.loads((tmp_path/'a/fusion_summary.json').read_text())
        assert summary['training_classes'] == len(split['train'])
        assert summary['training_weight_sum'] == len(split['train'])/2
        assert summary['routing'] == routing
        assert summary['mean_absolute_attention_change_from_shared_gate'] > .001
        assert len(pd.read_csv(tmp_path/'a/fusion_assignments.csv')) == n
        assert 'label' not in pd.read_csv(tmp_path/'a/fusion_assignments.csv')
        profiles = pd.read_csv(tmp_path/'a/fusion_profiles.csv')
        assert len(profiles) == 9
        with np.load(tmp_path/'a/fusion_routing.npz') as data:
            np.testing.assert_allclose(data['fusion_weights'].sum(1), 1, atol=1e-6)
    else:
        assert saved['fusion'] is None


def test_removed_community_flags_and_invalid_fusion_options_fail():
    for flags in [['--community-context','leiden'], ['--fusion-temperature','nan'],
                  ['--fusion-clusters','0'], ['--fusion-momentum','1'],
                  ['--fusion-routing','uniform']]:
        with pytest.raises(SystemExit):
            runner.parse_args(flags)
    assert runner.common_scenario(runner.parse_args([])) == 'four_view_structural_off'
    assert runner.common_scenario(runner.parse_args(['--fusion','cluster'])).endswith('cluster_fusion_cluster')


def test_uninitialized_router_fails_and_single_expert_is_supported():
    views, mask = synthetic_views()
    router = ClusterFusionRouter(8)
    with pytest.raises(ValueError, match='initialized'):
        router(views, mask, torch.zeros(48,4))
    single = initialized_router(views, mask, clusters=1)
    _, info = single(views, mask, torch.zeros(48,4))
    assert info['fusion_routes'].eq(1).all()


def test_training_loop_updates_only_training_centroids_and_restores_selected_buffers(monkeypatch):
    """Exercise the production loop with fake predictions and a no-update optimizer."""
    views, mask = synthetic_views(n=8)
    class FakeEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.late_fusion = torch.nn.Module()
            self.late_fusion.cluster_router = ClusterFusionRouter(8, clusters=2)

        def forward(self, **unused):
            return views

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = FakeEncoder()
            self.logit = torch.nn.Parameter(torch.tensor(0.))
            self.register_buffer('steps', torch.tensor(0))

        def forward(self, **unused):
            # Deliberately worse validation after epoch one, without fitting.
            offset = 0 if self.training or int(self.steps) < 2 else 4
            return self.logit.expand(8) + offset

    model = FakeModel()
    class NoUpdateOptimizer:
        def __init__(self, *unused, **kwargs):
            pass

        def zero_grad(self, **unused):
            model.zero_grad(set_to_none=True)

        def step(self):
            model.steps.add_(1)

    monkeypatch.setattr(torch.optim, 'AdamW', NoUpdateOptimizer)
    router = model.encoder.late_fusion.cluster_router
    original_update = router.update_centroids
    snapshots = []
    def update(training_views, training_mask, weights):
        torch.testing.assert_close(training_views, views[:4])
        torch.testing.assert_close(training_mask, mask[:4])
        assert int(model.steps) == len(snapshots)+1
        original_update(training_views, training_mask, weights)
        router.centroids.copy_(router.centroids.roll(1, dims=-1))
        snapshots.append(router.centroids.clone())
    monkeypatch.setattr(router, 'update_centroids', update)
    graph = ProjectGraph('p', list('abcdefgh'), [f'/tmp/f{i}.java' for i in range(8)],
                         views[:,0], views[:,2], views[:,3], mask,
                         torch.tensor([0.,1.,0.,1.,0.,1.,float('nan'),float('nan')]),
                         torch.empty((2,0),dtype=torch.long),torch.empty(0,dtype=torch.long),
                         ndg_node_x=views[:,0])
    epoch, threshold, history = train_masked(model, graph, np.arange(4), np.array([4,5]),
        SimpleNamespace(seed=43,lr=.001,weight_decay=.0001,epochs=4,min_delta=.0001,patience=1))
    assert epoch == 1 and len(history) == 2
    assert int(model.steps) == 1
    torch.testing.assert_close(router.centroids, snapshots[0], rtol=0, atol=0)
    assert not torch.equal(router.centroids, snapshots[1])
    assert 'routing_entropy' in history[0]
