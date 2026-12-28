import json
"""Within-project split, leakage boundary, and saved-model integration checks."""
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import evaluate_ndg_within_project as runner
from thesis_project.training.within_project import split_files, scale_from_training, InsufficientClassSupport
from thesis_project.training import upstream
from thesis_project.training.ndg import ProjectGraph, make_model
from thesis_project.models import NDGEncoderConfig


def test_split_grouping_reproducibility_and_rare_classes():
    y = np.array([0]*20+[1]*20)
    paths = [f'/tmp/file_{i//2}' for i in range(40)]
    names = [str(i) for i in range(40)]
    a = split_files(names, paths, y, 42)
    b = split_files(names, paths, y, 42)
    assert set(np.concatenate(list(a.values()))) == set(range(40))
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
        assert len(np.unique(y[a[k]])) == 2
        for other in a:
            if k != other:
                assert not set(np.array(paths)[a[k]]) & set(np.array(paths)[a[other]])
    with pytest.raises(InsufficientClassSupport):
        split_files(names, names, np.array([1]*38+[0]*2), 42)


def test_scaling_ignores_heldout_metrics_and_labels():
    x = torch.tensor([[1., float('nan')], [3., float('nan')], [100., 8.]])
    g = ProjectGraph('p', ['a','b','c'], ['a','b','c'], x, torch.zeros(3,2), torch.zeros(3,2),
                     torch.ones(3,4,dtype=torch.bool), torch.tensor([0.,1.,float('nan')]),
                     torch.empty(2,0,dtype=torch.long), torch.empty(0,dtype=torch.long),
                     ndg_node_x=torch.tensor([[1.], [3.], [100.]]))
    normalized, params = scale_from_training(g, np.array([0,1]))
    assert params['metric_mean'] == [2.,0.]
    assert params['ndg_node_mean'] == [2.]
    assert normalized.ndg_node_x[2, 0] == 98
    assert normalized.metrics_x[:,1].eq(0).all()
    other = replace(g, metrics_x=torch.tensor([[1.,float('nan')],[3.,float('nan')],[-999.,100.]]),
                    ndg_node_x=torch.tensor([[1.], [3.], [-999.]]))
    _, other_params = scale_from_training(other, np.array([0,1]))
    assert params == other_params


@pytest.mark.parametrize('fusion', ['gated', 'cluster'])
def test_end_to_end_masking_and_checkpoint(tmp_path, monkeypatch, fusion):
    rng = np.random.default_rng(42)
    n = 40
    names = [f'file_{i}' for i in range(n)]
    base = runner.common.BaseNDGProject('p', names, names, rng.normal(size=(n,4)).astype('float32'),
                                       np.array([0,1]*20,dtype='float32'),
                                       np.array([np.arange(n-1),np.arange(1,n)]), np.zeros(n-1,dtype='int64'))
    split = split_files(names,names,base.y,42)
    index = pd.DataFrame(dict(dataset_name='p',name=names,label=base.y))
    lookup = {('p',name):rng.normal(size=8).astype('float32') for name in names}
    config = NDGEncoderConfig(metrics_dim=4,ast_dim=8,cfg_dim=8,num_edge_types=2,hidden_dim=8,output_dim=8,heads=2,dropout=0.,ndg_node_dim=7,fusion_method=fusion)
    args = runner.parse_args(['--fusion',fusion,'--ndg-epochs','4','--min-epochs','2','--patience','2','--embedding-dim','8','--hidden-dim','8','--no-rf-blend'])  # GNN path only; RF blend: test_rf_hybrid.py
    args.ndg_node_feature_names = [f'feature_{i}' for i in range(7)]
    calls=[]

    def upstream(view, data, parts, *unused):
        # Loader inputs contain no held-out test labels. Only train/val define supervised fitting.
        assert data.iloc[parts['test']].label.eq(0).all()
        assert not set(parts['train']) & set(parts['test'])
        calls.append(view)
        return lookup, {'selected_epochs':1}, []
    monkeypatch.setattr(runner,'train_upstream',upstream)
    row,pred = runner.run_project(base,split,index,{},index,({},)*4,[],config,args,torch.device('cpu'),tmp_path/'a')
    altered = base.y.copy();altered[split['test']] = 1-altered[split['test']]
    changed_index=index.copy();changed_index.label=altered
    _,changed=runner.run_project(replace(base,y=altered),split,changed_index,{},changed_index,({},)*4,[],config,args,torch.device('cpu'),tmp_path/'b')
    np.testing.assert_array_equal(pred.probability,changed.probability)
    assert calls == ['ast','cfg','ast','cfg']  # no final retraining
    saved=torch.load(tmp_path/'a/checkpoints/ndg.pt',weights_only=False)
    model=make_model(NDGEncoderConfig(**saved['encoder_config']),torch.device('cpu'))
    model.load_state_dict(saved['model_state_dict']);model.eval()
    test_pred = pred[pred.split.eq('test')]
    with torch.no_grad():
        p=torch.sigmoid(model(**saved['model_inputs'])).numpy()[split['test']]
    np.testing.assert_allclose(p,test_pred.probability,atol=1e-7)
    assert saved['refit_after_selection'] is False
    assert set(test_pred.name) == set(np.array(names)[split['test']])
    assert set(pred.name[pred.split.eq('validation')]) == set(np.array(names)[split['validation']])
    assert (pred.prediction == (pred.probability >= row['threshold'])).all()
    assert list(pred.columns) == ['name', 'split', 'label', 'probability', 'prediction']
    history = pd.read_csv(tmp_path/'a/history.csv')
    ndg = history[history.stage.eq('ndg')]
    assert len(ndg) > 0 and ndg.selected.sum() == 1 and int(ndg.epoch[ndg.selected].iloc[0]) == row['ndg_epoch']
    assert row['seconds'] >= 0 and row['test'] == len(split['test'])
    assert saved['model_inputs']['ndg_node_x'].shape == (n, 7)
    files = sorted(str(f.relative_to(tmp_path/'a')) for f in (tmp_path/'a').rglob('*') if f.is_file())
    expected = ['checkpoints/ast.pt', 'checkpoints/cfg.pt', 'checkpoints/ndg.pt',
                'history.csv', 'predictions.csv', 'split.csv']
    if fusion == 'cluster':
        expected += ['cluster_summary.json', 'clusters.csv']
    assert files == sorted(expected)


def test_retired_clustering_flag_is_rejected():
    with pytest.raises(SystemExit):
        runner.parse_args(['--embedding-cluster-loss'])


def test_preflight_reports_rare_projects_without_training():
    projects, indices = {}, []
    for name, labels in [('normal', [0, 1]*10), ('forrest', [0]*30+[1]*2), ('xalan', [0]+[1]*898)]:
        names = [f'{name}_{i}' for i in range(len(labels))]
        projects[name] = SimpleNamespace(names=names, source_paths=names, y=np.array(labels), dataset_name=name)
        indices.append(pd.DataFrame(dict(dataset_name=name, name=names, label=labels)))
    index = pd.concat(indices, ignore_index=True)
    report, splits = runner.preflight(projects, list(projects), index, index, runner.parse_args([]))
    assert set(splits) == {'normal'}
    assert report.status.tolist() == ['eligible', 'ineligible', 'ineligible']
    assert report.clean_nodes.tolist() == [10, 30, 1]
    assert report.defective_nodes.tolist() == [10, 2, 898]
    assert report.iloc[1].reason and report.iloc[2].reason


def test_input_fingerprints_detect_tensor_changes(tmp_path):
    tensor = tmp_path/'x.npy'
    np.save(tensor, np.array([1.]))
    index = tmp_path/'graph_index.csv'
    pd.DataFrame(dict(dataset_name=['p'], x_npy=[str(tensor)])).to_csv(index, index=False)
    before = runner.audit.fingerprint_inputs([index], ['p'], lambda p: p.resolve())
    np.save(tensor, np.array([2.]))
    after = runner.audit.fingerprint_inputs([index], ['p'], lambda p: p.resolve())
    assert before[str(index)] == after[str(index)]
    assert before[str(tensor)] != after[str(tensor)]


def test_macro_scores_weight_projects_equally(tmp_path):
    metrics = pd.DataFrame({
        'project': ['small', 'large'], 'test': [6, 600], 'test_defective': [2, 200],
        **{metric: [0.2, 0.8] for metric in runner.METRIC_COLUMNS},
    })
    runner.write_summary(tmp_path, metrics, runner.parse_args([]), [], 'start', 1.0)
    summary = json.loads((tmp_path / 'summary.json').read_text())
    assert summary['mean_over_projects']['f1'] == pytest.approx(0.5)
    assert summary['model'] == 'baseline' and summary['test_classes'] == 606
    table = (tmp_path / 'summary.md').read_text()
    assert '| **Mean** | 606 (202) | **0.500** |' in table


@pytest.mark.parametrize('flag,value', [
    ('--lr', 'nan'), ('--lr', '0'), ('--lr', 'inf'),
    ('--weight-decay', '-1'), ('--weight-decay', 'nan'),
    ('--min-delta', '-1'), ('--min-delta', 'inf'),
    ('--hidden-dim', '127'), ('--embedding-dim', '0'),
    ('--ast-layers', '0'), ('--cfg-layers', '0'), ('--ndg-layers', '0'),
    ('--heads', '0'), ('--dropout', 'nan'), ('--attention-dropout', '1'),
    ('--num-workers', '-1'), ('--seed', '-1'), ('--seed', str(2**32 - 2000)),
])
def test_invalid_training_settings_fail_before_loading_data(flag, value):
    with pytest.raises(SystemExit):
        runner.parse_args([flag, value])


def test_default_experiment_seed_is_43():
    assert runner.parse_args([]).seed == 43


@pytest.mark.parametrize('view', ['ast', 'cfg'])
@pytest.mark.parametrize('failure', ['loss', 'gradient'])
def test_upstream_nonfinite_values_stop_before_optimizer_step(view, failure):
    from torch_geometric.data import Data

    class TinyClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.))

        def forward(self, *inputs):
            return self.weight.expand(2)

    model = TinyClassifier()
    if failure == 'gradient':
        model.weight.register_hook(lambda grad: torch.full_like(grad, float('inf')))
    fields = dict(node_type_id=torch.zeros(2, dtype=torch.long), edge_index=torch.empty(2, 0, dtype=torch.long))
    if view == 'cfg':
        fields.update(stmt_kind_id=torch.zeros(2, dtype=torch.long), invoke_kind_id=torch.zeros(2, dtype=torch.long),
                      edge_type=torch.empty(0, dtype=torch.long))
    batch = Data(x=torch.ones(2, 1), y=torch.tensor([0., 1.]), batch=torch.arange(2), **fields)
    criterion = torch.nn.BCEWithLogitsLoss()
    if failure == 'loss':
        criterion = lambda logits, targets: logits.sum() * float('nan')
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    with pytest.raises((ValueError, RuntimeError), match='[Nn]on-finite|non-finite'):
        upstream.run_epoch(model, [batch], criterion, torch.device('cpu'), optimizer)
    assert model.weight.item() == 1.
    assert not optimizer.state


def test_reused_upstream_encoder_must_match_settings(tmp_path):
    from dataclasses import asdict
    from types import SimpleNamespace
    from thesis_project.features.ast_schema import FEATURE_DIM, NODE_TYPES
    stage = SimpleNamespace(ast_feature_dim=FEATURE_DIM, node_type_embedding_dim=32, hidden_dim=16,
                            output_dim=8, num_layers=1, dropout=0.0)
    model, config = upstream.build_ast_model(stage, len(NODE_TYPES), torch.device('cpu'))
    other = asdict(config) | {'hidden_dim': 32}
    (tmp_path/'checkpoints').mkdir()
    torch.save(dict(model_state_dict=model.state_dict(), encoder_config=other), tmp_path/'checkpoints/ast.pt')
    with pytest.raises(ValueError, match='settings differ'):
        runner.reuse_upstream('ast', None, model, config, stage, torch.device('cpu'), tmp_path)


class ScriptedValidationModel(torch.nn.Module):
    """Validation logits follow a script per optimizer step; class 1 is node 5, class 0 node 4."""

    def __init__(self, script):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor(0.))
        self.register_buffer('steps', torch.tensor(0))
        self.script = script
        self.encoder = torch.nn.Module()
        self.encoder.late_fusion = torch.nn.Module()
        self.encoder.late_fusion.cluster_router = None

    def forward(self, **unused):
        if self.training:
            self.steps += 1
            return self.w.expand(6)
        c = self.script[int(self.steps) - 1]
        return self.w * 0 + torch.tensor([0., 0., 0., 0., -c, c])


def scripted_run(script, **options):
    graph = ProjectGraph('p', list('abcdef'), [f'/tmp/{i}' for i in range(6)], torch.zeros(6, 2),
                         torch.zeros(6, 2), torch.zeros(6, 2), torch.ones(6, 4, dtype=torch.bool),
                         torch.tensor([0., 1., 0., 1., 0., 1.]),
                         torch.empty(2, 0, dtype=torch.long), torch.empty(0, dtype=torch.long),
                         ndg_node_x=torch.zeros(6, 1))
    args = SimpleNamespace(seed=0, lr=1e-3, weight_decay=0., epochs=len(script), min_delta=1e-4,
                           patience=50, **options)
    return runner.train_masked(ScriptedValidationModel(script), graph, np.arange(4), np.array([4, 5]), args)


# Validation loss falls as c rises: a lucky spike at epoch 2, a stable low plateau at epochs 5-7.
SCRIPT = [0., 3., -1., 1., 1.5, 1.5, 1.5, -2., -2., -2.]


def test_default_selection_keeps_lowest_validation_loss_and_f1_threshold():
    epoch, threshold, history = scripted_run(SCRIPT)
    assert epoch == 2
    assert 'selection_score' not in history[0]


def test_smoothed_selection_prefers_stable_plateau_over_spike():
    epoch, _, history = scripted_run(SCRIPT, selection='smoothed')
    assert epoch == 7
    assert history[2]['selection_score'] == pytest.approx(np.mean([h['validation_loss'] for h in history[:3]]))


def test_min_epochs_and_fixed_threshold():
    epoch, threshold, _ = scripted_run(SCRIPT, min_epochs=4, threshold='fixed')
    assert epoch == 5 and threshold == 0.5


def test_final_selection_trains_every_epoch_and_keeps_the_last_average():
    script = [0., 3.] + [-2.] * 8  # validation would favour epoch 2 and early stopping
    args = dict(selection='final', threshold='fixed')
    epoch, threshold, history = scripted_run(script, **args)
    assert epoch == len(script) and len(history) == len(script) and threshold == 0.5
    assert 'selection_score' not in history[0]


def test_ema_average_and_live_weights_are_restored():
    from thesis_project.training.within_project import evaluate_ema, update_ema
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.)
    ema = update_ema(None, model)
    with torch.no_grad():
        model.weight.fill_(3.)
    ema = update_ema(ema, model, decay=.9)
    assert float(ema['weight']) == pytest.approx(1.2)
    criterion = lambda logits, targets: ((logits.view(-1) - targets) ** 2).mean()
    inputs = dict(input=torch.ones(1, 1))

    class Wrap(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input):
            return self.inner(input).view(-1)

    wrapped = Wrap(model)
    ema = {f'inner.{k}': v for k, v in ema.items()}
    loss, state = evaluate_ema(wrapped, ema, inputs, criterion, torch.tensor([0]), torch.tensor([0.]))
    assert loss == pytest.approx(1.2 ** 2)
    assert float(state['inner.weight']) == pytest.approx(1.2)
    assert float(model.weight) == 3.


def test_invalid_selection_settings_are_rejected():
    with pytest.raises(ValueError):
        scripted_run(SCRIPT, selection='best_test')
    with pytest.raises(SystemExit):
        runner.parse_args(['--min-epochs', '0'])


def test_ndg_stage_regularization_overrides_only_the_ndg_stage():
    default = runner.parse_args([])
    assert runner.common.ndg_args(default).dropout == default.dropout
    assert runner.common.ndg_args(default).weight_decay == default.weight_decay
    args = runner.parse_args(['--ndg-dropout', '0.5', '--ndg-weight-decay', '0.01'])
    ndg = runner.common.ndg_args(args)
    assert (ndg.dropout, ndg.weight_decay) == (0.5, 0.01)
    assert (args.dropout, args.weight_decay) == (default.dropout, default.weight_decay)  # AST/CFG unchanged
    for bad in (['--ndg-dropout', '1'], ['--ndg-weight-decay', '-1']):
        with pytest.raises(SystemExit):
            runner.parse_args(bad)
