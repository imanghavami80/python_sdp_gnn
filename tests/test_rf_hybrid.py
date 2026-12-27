"""RF hybrid: training-only Random Forest probabilities and the validation blend weight."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import evaluate_ndg_within_project as runner
from thesis_project.models import NDGEncoderConfig
from thesis_project.training import rf_hybrid
from thesis_project.training.ndg import make_model
from thesis_project.training.within_project import split_files


def toy(n=60, seed=0):
    rng = np.random.default_rng(seed)
    y = np.array([0, 1]*(n//2), dtype='float32')
    x = rng.normal(size=(n, 4)) + y[:, None]
    x[3, 1] = np.nan
    groups = np.array([f'f{i//2}' for i in range(n)])
    return x, y, groups


def test_rf_probabilities_ignore_heldout_labels_and_cover_every_class():
    x, y, groups = toy()
    train = np.arange(36)
    p = rf_hybrid.rf_probabilities(x, y, train, groups, seed=1)
    assert p.shape == (60,) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    flipped = y.copy(); flipped[36:] = 1 - flipped[36:]
    np.testing.assert_allclose(p, rf_hybrid.rf_probabilities(x, flipped, train, groups, seed=1), atol=1e-12)
    changed = x.copy(); changed[36:] = 999.
    q = rf_hybrid.rf_probabilities(changed, y, train, groups, seed=1)
    np.testing.assert_allclose(p[train], q[train], atol=1e-12)  # held-out metrics do not move training rows


def test_training_rows_are_out_of_fold():
    # A label-identical twin in the same file would leak a training label if groups were split across folds.
    x, y, groups = toy()
    train = np.arange(40)
    oof = rf_hybrid.rf_probabilities(x, y, train, groups, seed=1)
    full = rf_hybrid.make_forest(1).fit(np.nan_to_num(x[train]), y[train].astype(int)).predict_proba(np.nan_to_num(x[train]))[:, 1]
    # In-sample forest probabilities are far more confident than out-of-fold ones.
    assert np.abs(full - y[train]).mean() < np.abs(oof[train] - y[train]).mean()


def test_blend_weight_follows_validation_loss():
    y = np.array([0, 1]*20)
    useless = np.full(40, .5)
    model = np.where(y == 1, .8, .2)
    assert rf_hybrid.choose_blend_weight(y, model, useless) == 0.0
    perfect = np.where(y == 1, .99, .01)
    assert rf_hybrid.choose_blend_weight(y, np.full(40, .5), perfect) == 0.75
    assert rf_hybrid.choose_blend_weight(y, model, model) == 0.0  # ties go to the smaller weight


def test_blend_is_default_and_requires_fixed_threshold():
    assert runner.parse_args([]).rf_blend and not runner.parse_args(['--no-rf-blend']).rf_blend
    with pytest.raises(SystemExit):
        runner.parse_args(['--threshold', 'val_f1'])
    assert not runner.parse_args(['--threshold', 'val_f1', '--no-rf-blend']).rf_blend


@pytest.mark.parametrize('flags', [['--rf-feature', '--no-rf-blend'], [], ['--rf-feature']])
def test_end_to_end_rf_options_hide_test_labels(tmp_path, monkeypatch, flags):
    rng = np.random.default_rng(42)
    n = 40
    names = [f'file_{i}' for i in range(n)]
    y = np.array([0, 1]*20, dtype='float32')
    base = runner.common.BaseNDGProject('p', names, names, (rng.normal(size=(n, 4)) + y[:, None]).astype('float32'), y,
                                       np.array([np.arange(n-1), np.arange(1, n)]), np.zeros(n-1, dtype='int64'))
    split = split_files(names, names, base.y, 42)
    index = pd.DataFrame(dict(dataset_name='p', name=names, label=base.y))
    lookup = {('p', name): rng.normal(size=8).astype('float32') for name in names}
    args = runner.parse_args(['--ndg-epochs', '4', '--min-epochs', '2', '--patience', '2',
                              '--embedding-dim', '8', '--hidden-dim', '8', *flags])
    args.ndg_node_feature_names = [f'feature_{i}' for i in range(7)]
    config = NDGEncoderConfig(metrics_dim=4+int(args.rf_feature), ast_dim=8, cfg_dim=8, num_edge_types=2,
                              hidden_dim=8, output_dim=8, heads=2, dropout=0., ndg_node_dim=7)
    monkeypatch.setattr(runner, 'train_upstream', lambda *a: (lookup, {'selected_epochs': 1}, []))
    row, pred = runner.run_project(base, split, index, {}, index, ({},)*4, [], config, args,
                                   torch.device('cpu'), tmp_path/'a')
    altered = base.y.copy(); altered[split['test']] = 1-altered[split['test']]
    changed_index = index.assign(label=altered)
    _, changed = runner.run_project(replace(base, y=altered), split, changed_index, {}, changed_index, ({},)*4, [], config, args,
                                    torch.device('cpu'), tmp_path/'b')
    np.testing.assert_allclose(pred.probability, changed.probability, atol=1e-6)
    assert list(pred.columns) == ['name', 'split', 'label', 'probability', 'prediction', 'rf_probability']
    saved = torch.load(tmp_path/'a/checkpoints/ndg.pt', weights_only=False)
    model = make_model(NDGEncoderConfig(**saved['encoder_config']), torch.device('cpu'))
    model.load_state_dict(saved['model_state_dict']); model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(**saved['model_inputs'])).numpy()[split['test']]
    test = pred[pred.split.eq('test')]
    alpha = saved['rf_blend_weight'] or 0.
    np.testing.assert_allclose((1-alpha)*p + alpha*test.rf_probability.to_numpy(), test.probability, atol=1e-6)
    assert ('rf_blend_weight' in row) == args.rf_blend
    if args.rf_feature:
        assert saved['model_inputs']['metrics_x'].shape == (n, 5)
