"""Pooled training (P4): one model for all projects, per-project splits and scores."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import evaluate_ndg_within_project as runner
from thesis_project.models import NDGEncoderConfig
from thesis_project.training.within_project import split_files


def project(name, n, seed):
    rng = np.random.default_rng(seed)
    names = [f'{name}_{i}' for i in range(n)]
    y = np.array([0, 1]*(n//2), dtype='float32')
    base = runner.common.BaseNDGProject(name, names, names, (rng.normal(size=(n, 4)) + y[:, None]).astype('float32'),
                                       y, np.array([np.arange(n-1), np.arange(1, n)]), np.zeros(n-1, dtype='int64'))
    return base, split_files(names, names, y, 42)


def setup(monkeypatch, bases, blend):
    rng = np.random.default_rng(0)
    lookup = {(b.dataset_name, name): rng.normal(size=8).astype('float32') for b in bases for name in b.names}
    monkeypatch.setattr(runner, 'train_upstream', lambda *a: (lookup, {'selected_epochs': 1}, []))
    index = pd.concat([pd.DataFrame(dict(dataset_name=b.dataset_name, name=b.names, label=b.y)) for b in bases],
                      ignore_index=True)
    args = runner.parse_args(['--ndg-epochs', '4', '--min-epochs', '2', '--patience', '2', '--embedding-dim', '8',
                              '--hidden-dim', '8', '--pooled'] + ([] if blend else ['--no-rf-blend']))
    args.ndg_node_feature_names = [f'feature_{i}' for i in range(7)]
    config = NDGEncoderConfig(metrics_dim=4, ast_dim=8, cfg_dim=8, num_edge_types=2, hidden_dim=8, output_dim=8,
                              heads=2, dropout=0., ndg_node_dim=7)
    return index, args, config


@pytest.mark.parametrize('blend', [False, True])
def test_pooled_with_one_project_equals_the_per_project_run(tmp_path, monkeypatch, blend):
    base, split = project('a', 40, 1)
    index, args, config = setup(monkeypatch, [base], blend)
    row, pred = runner.run_project(base, split, index, {}, index, ({},)*4, [], config, args,
                                   torch.device('cpu'), tmp_path/'single')
    rows = runner.run_pooled({'a': base}, {'a': split}, index, {}, index, ({},)*4, [], config, args,
                             torch.device('cpu'), tmp_path/'pooled')
    pooled = pd.read_csv(tmp_path/'pooled/projects/a/predictions.csv')
    np.testing.assert_allclose(pred.probability, pooled.probability, atol=1e-6)
    assert rows[0]['f1'] == pytest.approx(row['f1'])


def test_pooled_hides_every_projects_test_labels(tmp_path, monkeypatch):
    (a, sa), (b, sb) = project('a', 40, 1), project('b', 30, 2)
    index, args, config = setup(monkeypatch, [a, b], True)
    rows = runner.run_pooled({'a': a, 'b': b}, {'a': sa, 'b': sb}, index, {}, index, ({},)*4, [], config, args,
                             torch.device('cpu'), tmp_path/'x')
    flipped = {}
    for base, split in [(a, sa), (b, sb)]:
        y = base.y.copy(); y[split['test']] = 1 - y[split['test']]
        flipped[base.dataset_name] = runner.replace(base, y=y)
    index2 = pd.concat([pd.DataFrame(dict(dataset_name=k, name=v.names, label=v.y)) for k, v in flipped.items()],
                       ignore_index=True)
    runner.run_pooled(flipped, {'a': sa, 'b': sb}, index2, {}, index2, ({},)*4, [], config, args,
                      torch.device('cpu'), tmp_path/'y')
    for name in ('a', 'b'):
        x = pd.read_csv(tmp_path/f'x/projects/{name}/predictions.csv')
        y = pd.read_csv(tmp_path/f'y/projects/{name}/predictions.csv')
        np.testing.assert_allclose(x.probability, y.probability, atol=1e-6)
        assert (tmp_path/f'x/projects/{name}/split.csv').is_file()
    assert [r['project'] for r in rows] == ['a', 'b']
    assert (tmp_path/'x/checkpoints/ndg.pt').is_file() and (tmp_path/'x/history.csv').is_file()


def test_pooled_rejects_rf_feature():
    with pytest.raises(SystemExit):
        runner.parse_args(['--pooled', '--rf-feature'])
