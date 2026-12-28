"""Profile-cluster experts (P3): label boundaries, controls and replay."""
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
from thesis_project.training import profile_experts as pe
from thesis_project.training.ndg import make_model
from thesis_project.training.within_project import split_files


def toy(n=90, seed=0):
    rng = np.random.default_rng(seed)
    profiles = rng.dirichlet(np.ones(4), size=n)
    h = rng.normal(size=(n, 6))
    y = (rng.random(n) < .4).astype(float)
    base = rng.normal(size=n)
    split = dict(train=np.arange(0, 54), validation=np.arange(54, 72), test=np.arange(72, 90))
    return profiles, h, base, y, split


def test_test_labels_are_never_read():
    profiles, h, base, y, split = toy()
    hidden = y.copy(); hidden[split['test']] = np.nan
    a = pe.profile_experts(profiles, h, base, hidden, split, 1, 'auto')
    flipped = y.copy(); flipped[split['test']] = 1 - flipped[split['test']]
    b = pe.profile_experts(profiles, h, base, flipped, split, 1, 'auto')
    np.testing.assert_array_equal(a.logits, b.logits)
    assert a.clusters in pe.CANDIDATE_K


def test_validation_never_gets_worse_than_the_baseline():
    profiles, h, base, y, split = toy()
    for k in (1, 3, 'auto'):
        r = pe.profile_experts(profiles, h, base, y, split, 1, k)
        assert r.validation_loss <= r.history[0]['validation_loss']
        if r.selected_epoch == 0:
            np.testing.assert_allclose(r.logits, base, atol=1e-6)
    # Noise-only experts: the baseline itself is kept (epoch 0) when every update hurts validation.
    rng = np.random.default_rng(3)
    noise_y = (rng.random(len(y)) < .5).astype(float)
    r = pe.fit_experts(rng.normal(size=h.shape), np.zeros(len(y)), noise_y, np.zeros(len(y), int), 1,
                       split['train'], split['validation'], 1)
    assert r.validation_loss <= r.history[0]['validation_loss']


def test_k1_and_random_control_keep_cluster_sizes():
    profiles, h, base, y, split = toy()
    one = pe.profile_experts(profiles, h, base, y, split, 1, 1)
    assert set(one.assignment) == {0}
    real, centroids = pe.assign_clusters(profiles, split['train'], 3, 1)
    shuffled = pe.shuffle_within_splits(real, split, 1)
    for idx in split.values():
        assert np.bincount(real[idx], minlength=3).tolist() == np.bincount(shuffled[idx], minlength=3).tolist()
    assert (real != shuffled).any()
    nearest = ((profiles[:, None] - centroids[None]) ** 2).sum(-1).argmin(1)
    np.testing.assert_array_equal(real, nearest)


def test_options_are_validated():
    with pytest.raises(SystemExit):
        runner.parse_args(['--fusion', 'cluster', '--profile-experts', '3'])
    with pytest.raises(SystemExit):
        runner.parse_args(['--profile-control', 'random'])


def test_end_to_end_profile_experts(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    n = 60
    names = [f'file_{i}' for i in range(n)]
    y = np.array([0, 1]*30, dtype='float32')
    base = runner.common.BaseNDGProject('p', names, names, (rng.normal(size=(n, 4)) + y[:, None]).astype('float32'), y,
                                       np.array([np.arange(n-1), np.arange(1, n)]), np.zeros(n-1, dtype='int64'))
    split = split_files(names, names, base.y, 42)
    index = pd.DataFrame(dict(dataset_name='p', name=names, label=base.y))
    lookup = {('p', name): rng.normal(size=8).astype('float32') for name in names}
    args = runner.parse_args(['--ndg-epochs', '4', '--min-epochs', '2', '--patience', '2', '--embedding-dim', '8',
                              '--hidden-dim', '8', '--no-rf-blend', '--profile-experts', 'auto'])
    args.ndg_node_feature_names = [f'feature_{i}' for i in range(7)]
    config = NDGEncoderConfig(metrics_dim=4, ast_dim=8, cfg_dim=8, num_edge_types=2, hidden_dim=8, output_dim=8,
                              heads=2, dropout=0., ndg_node_dim=7)
    monkeypatch.setattr(runner, 'train_upstream', lambda *a: (lookup, {'selected_epochs': 1}, []))
    row, pred = runner.run_project(base, split, index, {}, index, ({},)*4, [], config, args,
                                   torch.device('cpu'), tmp_path/'a')
    altered = base.y.copy(); altered[split['test']] = 1-altered[split['test']]
    changed_index = index.assign(label=altered)
    _, changed = runner.run_project(replace(base, y=altered), split, changed_index, {}, changed_index, ({},)*4, [],
                                    config, args, torch.device('cpu'), tmp_path/'b')
    np.testing.assert_allclose(pred.probability, changed.probability, atol=1e-7)
    saved = torch.load(tmp_path/'a/checkpoints/ndg.pt', weights_only=False)
    model = make_model(NDGEncoderConfig(**saved['encoder_config']), torch.device('cpu'))
    model.load_state_dict(saved['model_state_dict']); model.eval()
    with torch.no_grad():
        emb = model.encoder(**saved['model_inputs']).numpy()
        logit = model.classifier(torch.as_tensor(emb)).view(-1).numpy()
    e = saved['profile_experts']
    logit = logit + (emb * e['weight'][e['assignment']]).sum(1) + e['bias'][e['assignment']]
    test = pred[pred.split.eq('test')]
    np.testing.assert_allclose(1/(1+np.exp(-logit[split['test']])), test.probability, atol=1e-6)
    assert row['profile_clusters'] == e['clusters'] and row['profile_epoch'] == e['selected_epoch']
    assert (tmp_path/'a/clusters.csv').is_file() and (tmp_path/'a/cluster_summary.json').is_file()
    history = pd.read_csv(tmp_path/'a/history.csv')
    assert history.stage.eq('profile').sum() == pe.EPOCHS + 1


def test_recalibration_reads_no_test_labels_and_can_keep_the_baseline():
    profiles, h, base, y, split = toy()
    hidden = y.copy(); hidden[split['test']] = np.nan
    a = pe.profile_recalibration(profiles, base, hidden, split, 1, 'auto')
    flipped = y.copy(); flipped[split['test']] = 1 - flipped[split['test']]
    b = pe.profile_recalibration(profiles, base, flipped, split, 1, 'auto')
    np.testing.assert_array_equal(a.logits, b.logits)
    assert set(a.oof_losses) == {0, *pe.CANDIDATE_K} and a.clusters == min(a.oof_losses, key=a.oof_losses.get)
    if a.clusters == 0:
        np.testing.assert_allclose(a.logits, base)


def test_recalibration_fixes_a_miscalibrated_baseline():
    rng = np.random.default_rng(5)
    n = 300
    profiles = rng.dirichlet(np.ones(4), size=n)
    signal = rng.normal(size=n)
    y = (rng.random(n) < 1/(1+np.exp(-signal))).astype(float)
    base = 4*signal + 3  # far too confident and shifted
    split = dict(train=np.arange(0, 100), validation=np.arange(100, 250), test=np.arange(250, 300))
    r = pe.profile_recalibration(profiles, base, y, split, 1, 'auto')
    assert r.clusters >= 1 and r.oof_losses[r.clusters] < r.oof_losses[0]
    assert (r.scale < 1).all() and (r.bias < 0).all()


def test_end_to_end_validation_fitted_recalibration(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    n = 80
    names = [f'file_{i}' for i in range(n)]
    y = np.array([0, 1]*40, dtype='float32')
    base = runner.common.BaseNDGProject('p', names, names, (rng.normal(size=(n, 4)) + y[:, None]).astype('float32'), y,
                                       np.array([np.arange(n-1), np.arange(1, n)]), np.zeros(n-1, dtype='int64'))
    split = split_files(names, names, base.y, 42)
    index = pd.DataFrame(dict(dataset_name='p', name=names, label=base.y))
    lookup = {('p', name): rng.normal(size=8).astype('float32') for name in names}
    args = runner.parse_args(['--ndg-epochs', '4', '--min-epochs', '2', '--patience', '2', '--embedding-dim', '8',
                              '--hidden-dim', '8', '--no-rf-blend', '--profile-experts', '2',
                              '--profile-fit', 'validation'])
    args.ndg_node_feature_names = [f'feature_{i}' for i in range(7)]
    config = NDGEncoderConfig(metrics_dim=4, ast_dim=8, cfg_dim=8, num_edge_types=2, hidden_dim=8, output_dim=8,
                              heads=2, dropout=0., ndg_node_dim=7)
    monkeypatch.setattr(runner, 'train_upstream', lambda *a: (lookup, {'selected_epochs': 1}, []))
    row, pred = runner.run_project(base, split, index, {}, index, ({},)*4, [], config, args,
                                   torch.device('cpu'), tmp_path/'a')
    altered = base.y.copy(); altered[split['test']] = 1-altered[split['test']]
    changed_index = index.assign(label=altered)
    _, changed = runner.run_project(replace(base, y=altered), split, changed_index, {}, changed_index, ({},)*4, [],
                                    config, args, torch.device('cpu'), tmp_path/'b')
    np.testing.assert_allclose(pred.probability, changed.probability, atol=1e-7)
    saved = torch.load(tmp_path/'a/checkpoints/ndg.pt', weights_only=False)
    model = make_model(NDGEncoderConfig(**saved['encoder_config']), torch.device('cpu'))
    model.load_state_dict(saved['model_state_dict']); model.eval()
    with torch.no_grad():
        logit = model(**saved['model_inputs']).numpy()
    e = saved['profile_experts']
    assert e['fit'] == 'validation' and e['clusters'] == 2 == row['profile_clusters']
    final = e['scale'][e['assignment']] * logit + e['bias'][e['assignment']]
    test = pred[pred.split.eq('test')]
    np.testing.assert_allclose(1/(1+np.exp(-final[split['test']])), test.probability, atol=1e-6)
