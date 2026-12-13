"""Step-8 NDG options: metrics in the NDG node input (M7), edge reference counts (M8)."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from thesis_project.models import NDGEncoderConfig
from thesis_project.training.ndg import make_model
from thesis_project.training.within_project import split_files

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import evaluate_ndg_within_project as runner
import ndg_common as common


def config(**changes):
    base = NDGEncoderConfig(metrics_dim=4, ast_dim=8, cfg_dim=8, num_edge_types=2, ndg_node_dim=7,
                            hidden_dim=8, output_dim=8, heads=2, dropout=0., attention_dropout=0.)
    return replace(base, **changes)


def inputs(n=12):
    torch.manual_seed(3)
    return dict(metrics_x=torch.randn(n, 4), ndg_node_x=torch.randn(n, 7), ast_x=torch.randn(n, 8),
                cfg_x=torch.randn(n, 8), view_mask=torch.ones(n, 4, dtype=torch.bool),
                edge_index=torch.tensor([list(range(n - 1)), list(range(1, n))]),
                edge_type=torch.zeros(n - 1, dtype=torch.long))


def test_edge_counts_change_messages_only_when_enabled():
    torch.manual_seed(0)
    model = make_model(config(edge_count_feature=True), torch.device('cpu')).eval()
    x = inputs()
    # GATv2 uses edge attributes in attention only, so counts matter where a node has
    # several neighbors: here node 0 receives from every other node.
    x['edge_index'] = torch.tensor([list(range(1, 12)), [0] * 11])
    uneven = torch.ones(11); uneven[0] = 30.
    with torch.no_grad():
        once = model(**x, edge_count=torch.ones(11))
        often = model(**x, edge_count=uneven)
        scaled = model(**x, edge_count=torch.full((11,), 30.))
    assert (once - often)[0].abs() > 1e-4 and torch.allclose((once - often)[1:], torch.zeros(11))
    assert torch.isfinite(scaled).all()
    with pytest.raises(ValueError, match='required'):
        model(**x)
    plain = make_model(config(), torch.device('cpu')).eval()
    with pytest.raises(ValueError, match='does not use'):
        plain(**x, edge_count=torch.ones(11))


def write_counts(tmp_path, edge_index, edge_type, count):
    np.save(tmp_path / 'ei.npy', edge_index); np.save(tmp_path / 'et.npy', edge_type)
    np.save(tmp_path / 'ec.npy', count)
    pd.DataFrame([dict(dataset_name='p', edge_index_npy=str(tmp_path / 'ei.npy'),
                       edge_type_npy=str(tmp_path / 'et.npy'), edge_count_npy=str(tmp_path / 'ec.npy'))]
                 ).to_csv(tmp_path / 'index.csv', index=False)
    return tmp_path / 'index.csv'


def test_edge_counts_attach_only_to_identical_edges_and_cover_inverse_edges(tmp_path):
    forward_index, forward_type = np.array([[0, 1], [1, 2]]), np.array([0, 0])
    edge_index, edge_type = common.add_inverse_relations(forward_index, forward_type, 1)
    base = common.BaseNDGProject('p', ['a', 'b', 'c'], ['a', 'b', 'c'], np.zeros((3, 4), 'float32'),
                                 np.array([0, 1, 0], 'float32'), edge_index, edge_type)
    projects = {'p': base}
    common.attach_edge_counts(projects, write_counts(tmp_path, forward_index, forward_type, np.array([3, 1])), 1)
    np.testing.assert_array_equal(projects['p'].edge_count, [3, 1, 3, 1])
    other = write_counts(tmp_path, np.array([[0, 2], [1, 1]]), forward_type, np.array([3, 1]))
    with pytest.raises(ValueError, match='different edges'):
        common.attach_edge_counts({'p': base}, other, 1)


@pytest.mark.parametrize('extra', [['--ndg-node-input', 'dependencies+metrics'], []])
def test_end_to_end_ndg_options_hide_test_labels_and_reload(tmp_path, monkeypatch, extra):
    rng = np.random.default_rng(42)
    n = 40
    names = [f'file_{i}' for i in range(n)]
    edge_index, edge_type = common.add_inverse_relations(
        np.array([np.arange(n - 1), np.arange(1, n)]), np.zeros(n - 1, dtype='int64'), 1)
    base = common.BaseNDGProject('p', names, names, rng.normal(size=(n, 4)).astype('float32'),
                                 np.array([0, 1] * 20, dtype='float32'), edge_index, edge_type,
                                 edge_count=np.tile(rng.integers(1, 9, n - 1), 2).astype('float32'))
    split = split_files(names, names, base.y, 42)
    index = pd.DataFrame(dict(dataset_name='p', name=names, label=base.y))
    lookup = {('p', name): rng.normal(size=8).astype('float32') for name in names}
    args = runner.parse_args(['--ndg-epochs', '4', '--min-epochs', '2', '--patience', '2',
                              '--embedding-dim', '8', '--hidden-dim', '8', *extra])
    args.ndg_node_feature_names = [f'feature_{i}' for i in range(7)]
    node_dim = 7 + (4 if extra else 0)
    cfg = config(ndg_node_dim=node_dim, num_edge_types=2, edge_count_feature=True)
    monkeypatch.setattr(runner, 'train_upstream', lambda *a: (lookup, {'selected_epochs': 1}, []))
    _, pred = runner.run_project(base, split, index, {}, index, ({},) * 4, [], cfg, args,
                                 torch.device('cpu'), tmp_path / 'a')
    altered = base.y.copy(); altered[split['test']] = 1 - altered[split['test']]
    changed_index = index.copy(); changed_index.label = altered
    _, changed = runner.run_project(replace(base, y=altered), split, changed_index, {}, changed_index, ({},) * 4,
                                    [], cfg, args, torch.device('cpu'), tmp_path / 'b')
    np.testing.assert_array_equal(pred.probability, changed.probability)
    saved = torch.load(tmp_path / 'a/ndg_encoder.pt', weights_only=False)
    assert saved['model_inputs']['ndg_node_x'].shape == (n, node_dim)
    assert saved['model_inputs']['edge_count'].shape == (2 * (n - 1),)
    model = make_model(NDGEncoderConfig(**saved['encoder_config']), torch.device('cpu'))
    model.load_state_dict(saved['model_state_dict']); model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(**saved['model_inputs'])).numpy()[split['test']]
    np.testing.assert_allclose(p, pred.probability, atol=1e-6)
