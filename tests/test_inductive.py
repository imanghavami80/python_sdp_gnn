"""Inductive NDG option (R5): training never sees test classes, their features or their edges."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import evaluate_ndg_within_project as runner
from thesis_project.features.ndg_node_inputs import dependency_node_inputs
from thesis_project.models import NDGEncoderConfig
from thesis_project.training.ndg import ProjectGraph
from thesis_project.training.within_project import (
    apply_training_scaling, induced_subgraph, scale_from_training, split_files,
)


def small_graph():
    x = torch.tensor([[1., float('nan')], [3., 2.], [5., 4.], [100., 8.]])
    edges = torch.tensor([[0, 1, 2, 3, 1, 2, 3, 0], [1, 2, 3, 0, 0, 1, 2, 3]])
    types = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    return ProjectGraph('p', list('abcd'), list('abcd'), x, torch.zeros(4, 2), torch.zeros(4, 2),
                        torch.ones(4, 4, dtype=torch.bool), torch.tensor([0., 1., 0., float('nan')]), edges, types,
                        ndg_node_x=torch.as_tensor(dependency_node_inputs(4, edges.numpy(), types.numpy(), 1),
                                                   dtype=torch.float32))


def test_apply_training_scaling_matches_scale_from_training():
    g = small_graph()
    scaled, params = scale_from_training(g, np.array([0, 1, 2]))
    again = apply_training_scaling(g, params)
    torch.testing.assert_close(scaled.metrics_x, again.metrics_x)
    torch.testing.assert_close(scaled.ndg_node_x, again.ndg_node_x)


def test_induced_subgraph_drops_removed_nodes_and_their_edges():
    g = small_graph()
    sub, position = induced_subgraph(g, [0, 1, 2], 1)
    assert sub.names == list('abc') and position.tolist() == [0, 1, 2, -1]
    assert (sub.edge_index < 3).all() and sub.edge_index.shape[1] == 4
    expected = dependency_node_inputs(3, sub.edge_index.numpy(), sub.edge_type.numpy(), 1)
    np.testing.assert_allclose(sub.ndg_node_x.numpy(), expected)


def run(tmp_path, name, base, split, lookup, flags=()):
    index = pd.DataFrame(dict(dataset_name='p', name=base.names, label=base.y))
    args = runner.parse_args(['--ndg-epochs', '4', '--min-epochs', '2', '--patience', '2', '--embedding-dim', '8',
                              '--hidden-dim', '8', '--inductive-ndg', *flags])
    args.ndg_node_feature_names = [f'feature_{i}' for i in range(7)]
    config = NDGEncoderConfig(metrics_dim=4, ast_dim=8, cfg_dim=8, num_edge_types=2, hidden_dim=8, output_dim=8,
                              heads=2, dropout=0., ndg_node_dim=7)
    return runner.run_project(base, split, index, {}, index, ({},)*4, [], config, args,
                              torch.device('cpu'), tmp_path/name)


@pytest.mark.parametrize('flags', [['--no-rf-blend'], []])
def test_training_is_independent_of_test_classes(tmp_path, monkeypatch, flags):
    rng = np.random.default_rng(42)
    n = 40
    names = [f'file_{i}' for i in range(n)]
    y = np.array([0, 1]*20, dtype='float32')
    edges = np.array([np.arange(n-1), np.arange(1, n)])
    base = runner.common.BaseNDGProject('p', names, names, (rng.normal(size=(n, 4)) + y[:, None]).astype('float32'),
                                       y, edges, np.zeros(n-1, dtype='int64'))
    split = split_files(names, names, y, 42)
    test = np.asarray(split['test'])
    lookup = {('p', name): rng.normal(size=8).astype('float32') for name in names}
    calls = {}

    def upstream(view, data, parts, *unused):
        return calls.setdefault('lookup', lookup), {'selected_epochs': 1}, []
    monkeypatch.setattr(runner, 'train_upstream', upstream)
    run(tmp_path, 'a', base, split, lookup, flags)
    # Change everything about the test classes: labels, metrics, views and edges.
    y2 = y.copy(); y2[test] = 1 - y2[test]
    metrics2 = base.metrics_x.copy(); metrics2[test] = 99.
    extra = np.array([[t for t in test for _ in range(3)], [int(u) for t in test for u in rng.choice(n, 3)]])
    edges2 = np.concatenate([edges, extra], axis=1)
    changed = replace(base, y=y2, metrics_x=metrics2, edge_index=edges2,
                      edge_type=np.zeros(edges2.shape[1], dtype='int64'))
    for name in np.array(names)[test]:
        lookup[('p', name)] = lookup[('p', name)] * 50 + 3
    run(tmp_path, 'b', changed, split, lookup, flags)
    pa, pb = pd.read_csv(tmp_path/'a/predictions.csv'), pd.read_csv(tmp_path/'b/predictions.csv')
    va, vb = pa[pa.split.eq('validation')], pb[pb.split.eq('validation')]
    np.testing.assert_allclose(va.probability, vb.probability, atol=1e-6)  # incl. the RF blend weight
    a = torch.load(tmp_path/'a/checkpoints/ndg.pt', weights_only=False)
    b = torch.load(tmp_path/'b/checkpoints/ndg.pt', weights_only=False)
    for key, value in a['model_state_dict'].items():
        torch.testing.assert_close(value, b['model_state_dict'][key])
    assert a['selected_epochs'] == b['selected_epochs']
    assert a['preprocessing']['inductive_ndg'] is True
