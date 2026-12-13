#!/usr/bin/env python3
"""Recompute the fixed seed-43 comparison from saved, matched predictions.

This is an artifact audit, not hyperparameter selection or model training.
Project-level exact tests are descriptive and conditional on these six projects.
"""
import argparse
import itertools
import inspect
from dataclasses import fields
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix

from ndg_common import REPO_ROOT
from thesis_project.models import NDGEncoderConfig
from thesis_project.training.ndg import binary_metrics, make_model


ROOT = REPO_ROOT / 'outputs/promise/within_project'


def read_json(path):
    return json.loads(path.read_text())


def paired_statistics(differences):
    values = np.asarray(differences, dtype=float)
    signs = np.asarray(list(itertools.product([-1, 1], repeat=len(values))))
    distribution = (signs * values).mean(axis=1)
    p = float(np.mean(np.abs(distribution) >= abs(values.mean()) - 1e-12))
    return dict(mean_difference=float(values.mean()), median_difference=float(np.median(values)),
                wins=int((values > 0).sum()), ties=int((values == 0).sum()),
                losses=int((values < 0).sum()),
                exact_two_sided_sign_flip_p=p, permutations=len(distribution))


def replay(directory, predictions):
    """Adapt only the documented legacy schema of the trusted seed-43 files."""
    saved = torch.load(directory/'ndg_encoder.pt', map_location='cpu', weights_only=False)
    keys = {field.name for field in fields(NDGEncoderConfig)}
    config = NDGEncoderConfig(**{k: v for k, v in saved['encoder_config'].items() if k in keys})
    model = make_model(config, torch.device('cpu'))
    model.load_state_dict(saved['model_state_dict'], strict=True)
    model.eval()
    input_keys = set(inspect.signature(model.encoder.forward).parameters)
    inputs = {k: v for k, v in saved['model_inputs'].items() if k in input_keys}
    with torch.no_grad():
        probabilities = torch.sigmoid(model(**inputs)).numpy()
    test = saved['split']['test']
    replayed = pd.Series(probabilities[test], index=np.asarray(saved['node_names'])[test])
    error = float(np.max(np.abs(replayed.loc[predictions.index].to_numpy()-predictions.probability.to_numpy())))
    if error > 1e-6:
        raise ValueError(f'Checkpoint replay mismatch: {directory}: {error}')
    return error


def compare(baseline, cluster):
    manifests = [read_json(d/'run_manifest.json') for d in (baseline, cluster)]
    for key in ('input_sha256', 'source_sha256', 'stage_seeds', 'protocol'):
        if manifests[0][key] != manifests[1][key]:
            raise ValueError(f'Mismatched experiment {key}')
    ignored = {'fusion', 'output_dir'}
    args = [{k: v for k, v in m['arguments'].items() if k not in ignored} for m in manifests]
    if args[0] != args[1] or args[0]['seed'] != 43:
        raise ValueError('Expected matched seed-43 training settings')
    if [m['arguments']['fusion'] for m in manifests] != ['gated', 'cluster']:
        raise ValueError('Expected gated baseline and cluster comparison')
    tables = [pd.read_csv(d/'project_metrics.csv').set_index('project').sort_index()
              for d in (baseline, cluster)]
    if not tables[0].index.equals(tables[1].index) or tables[0].index.has_duplicates:
        raise ValueError('Project identities do not match')
    summaries = [read_json(d/'within_project_summary.json') for d in (baseline, cluster)]
    for summary in summaries:
        if summary['skipped_projects'] or summary['completed_projects'] != len(tables[0]):
            raise ValueError('Incomplete project comparison')
    projects, histories, recomputed = [], [], [[], []]
    for name in tables[0].index:
        dirs = [d/'projects'/name for d in (baseline, cluster)]
        if (dirs[0]/'split.csv').read_bytes() != (dirs[1]/'split.csv').read_bytes():
            raise ValueError(f'Split mismatch: {name}')
        frames = [pd.read_csv(d/'test_node_predictions.csv', float_precision='round_trip')
                  .set_index('name').sort_index() for d in dirs]
        if (frames[0].index.has_duplicates or frames[1].index.has_duplicates
                or not frames[0].index.equals(frames[1].index)):
            raise ValueError(f'Test identities do not match: {name}')
        pd.testing.assert_frame_equal(frames[0][['label', 'source_path']], frames[1][['label', 'source_path']])
        record = dict(project=name, test_nodes=len(frames[0]))
        for j, (directory, frame, table) in enumerate(zip(dirs, frames, tables, strict=True)):
            scenario = ['baseline', 'cluster'][j]
            # Stored decisions preserve the original float32 threshold boundary.
            threshold = float(frame.decision_threshold.iloc[0])
            scores = binary_metrics(frame.label.to_numpy(), frame.probability.to_numpy(),
                                    threshold, frame.prediction.to_numpy())
            for metric, value in scores.items():
                if not np.isclose(value, table.loc[name, f'model_{metric}'], atol=1e-7):
                    raise ValueError(f'Saved metric mismatch: {name}/{scenario}/{metric}')
            recomputed[j].append(scores)
            fixed = binary_metrics(frame.label.to_numpy(), frame.probability.to_numpy(), .5)
            record[scenario] = dict(metrics=scores, threshold=threshold, f1_at_half=fixed['f1'],
                                   checkpoint_replay_max_error=replay(directory, frame),
                                   confusion_tn_fp_fn_tp=confusion_matrix(frame.label, frame.prediction, labels=[0, 1]).ravel().tolist())
            for stage in ('ast', 'cfg', 'ndg'):
                history = pd.read_csv(directory/f'{stage}_selection_history.csv')
                loss_column = 'validation_loss' if stage == 'ndg' else 'val_loss'
                if not np.isfinite(history[['train_loss', loss_column]].to_numpy()).all():
                    raise ValueError(f'Non-finite history: {directory}/{stage}')
                best_loss, best_epoch, stale = float('inf'), 0, 0
                for row in history.itertuples():
                    loss = getattr(row, loss_column)
                    if loss < best_loss - args[0]['min_delta']:
                        best_loss, best_epoch, stale = loss, int(row.epoch), 0
                    else:
                        stale += 1
                if best_epoch != int(table.loc[name, f'{stage}_selected_epochs']):
                    raise ValueError('Selected epoch does not follow the recorded stopping rule')
                cap = args[0]['ndg_epochs' if stage == 'ndg' else 'upstream_epochs']
                histories.append(dict(project=name, scenario=scenario, stage=stage,
                                      selected_epoch=best_epoch, epochs_run=len(history), cap=cap,
                                      hit_cap=len(history) == cap, stopped_by_patience=stale >= args[0]['patience'],
                                      selected_validation_loss=best_loss,
                                      absolute_minimum_epoch=int(history.loc[history[loss_column].idxmin(), 'epoch'])))
        record['fusion'] = read_json(dirs[1]/'fusion_summary.json')
        projects.append(record)
    macro = {}
    for metric in recomputed[0][0]:
        a, b = [float(np.mean([p[metric] for p in group])) for group in recomputed]
        for value, summary in zip((a, b), summaries, strict=True):
            if not np.isclose(value, summary['model_macro_project_metrics'][metric]['mean'], atol=1e-7):
                raise ValueError('Macro summary mismatch')
        macro[metric] = dict(baseline=a, cluster=b, difference=b-a)
    return dict(baseline=str(baseline.relative_to(REPO_ROOT)), cluster=str(cluster.relative_to(REPO_ROOT)),
                integrity=dict(identical_inputs=len(manifests[0]['input_sha256']), identical_source=True,
                               identical_splits=True, identical_training_settings=True,
                               stage_seeds=manifests[0]['stage_seeds'], test_nodes=sum(p['test_nodes'] for p in projects)),
                macro=macro, projects=projects, training_histories=histories,
                paired={metric: paired_statistics([p['cluster']['metrics'][metric]-p['baseline']['metrics'][metric]
                                                   for p in projects]) for metric in ('f1', 'mcc', 'pr_auc')},
                fixed_half_macro_f1={scenario: float(np.mean([p[scenario]['f1_at_half'] for p in projects]))
                                     for scenario in ('baseline', 'cluster')})


def audit_uniform(directory):
    original = ROOT/'cluster_seed43'
    old, new = [read_json(d/'run_manifest.json') for d in (original, directory)]
    for key in ('input_sha256', 'stage_seeds', 'environment', 'protocol'):
        if old[key] != new[key]:
            raise ValueError(f'Uniform control mismatch: {key}')
    retired = {'ndg_structural_index', 'ndg_structural_feature_names', 'ndg_structural_features'}
    if old['arguments'].get('ndg_structural_features') is not False:
        raise ValueError('Only the documented inactive structural-feature schema is supported')
    ignored = retired | {'output_dir', 'fusion_routing'}
    if ({k: v for k, v in old['arguments'].items() if k not in ignored}
            != {k: v for k, v in new['arguments'].items() if k not in ignored}):
        raise ValueError('Uniform control training arguments differ')
    if new['arguments']['fusion_routing'] != 'uniform':
        raise ValueError('Expected a uniform-router control')
    table = pd.read_csv(directory/'project_metrics.csv').set_index('project').sort_index()
    expected = pd.read_csv(original/'project_metrics.csv').set_index('project').sort_index()
    if not table.index.equals(expected.index):
        raise ValueError('Uniform control projects differ')
    records = []
    for project in table.index:
        a, b = [d/'projects'/project for d in (original, directory)]
        if (a/'split.csv').read_bytes() != (b/'split.csv').read_bytes():
            raise ValueError('Uniform control split mismatch')
        for stage in ('ast', 'cfg'):
            states = [torch.load(d/f'{stage}_encoder.pt', weights_only=False, map_location='cpu')['model_state_dict'] for d in (a, b)]
            if states[0].keys() != states[1].keys() or not all(torch.equal(v, states[1][k]) for k, v in states[0].items()):
                raise ValueError('Uniform control upstream weights differ')
        inputs = [torch.load(d/'ndg_encoder.pt', weights_only=False, map_location='cpu')['model_inputs'] for d in (a, b)]
        if not all(k in inputs[0] and torch.equal(v, inputs[0][k]) for k, v in inputs[1].items()):
            raise ValueError('Uniform control model inputs differ')
        frame = pd.read_csv(b/'test_node_predictions.csv', float_precision='round_trip').set_index('name').sort_index()
        reference = pd.read_csv(a/'test_node_predictions.csv').set_index('name').sort_index()
        pd.testing.assert_frame_equal(frame[['label', 'source_path']], reference[['label', 'source_path']])
        scores = binary_metrics(frame.label.to_numpy(), frame.probability.to_numpy(),
                                float(frame.decision_threshold.iloc[0]), frame.prediction.to_numpy())
        for metric, value in scores.items():
            if not np.isclose(value, table.loc[project, f'model_{metric}'], atol=1e-7):
                raise ValueError('Uniform control metric mismatch')
        records.append(dict(project=project, metrics=scores,
                            replay_max_error=replay(b, frame)))
    return dict(path=str(directory.relative_to(REPO_ROOT)), matched_upstream_weights=True,
                matched_model_inputs=True, matched_splits=True, matched_environment=True,
                source_hashes_identical=old['source_sha256'] == new['source_sha256'],
                projects=records, macro={k: float(np.mean([r['metrics'][k] for r in records])) for k in records[0]['metrics']})


def verify_training():
    """Retrain only the final stage on identical frozen inputs; never use test labels."""
    from types import SimpleNamespace
    from ndg_common import set_seed, ndg_args
    from thesis_project.training.ndg import ProjectGraph
    from thesis_project.training.within_project import train_masked

    torch.use_deterministic_algorithms(True)
    records = []
    for scenario in ('baseline_seed43', 'cluster_seed43'):
        directory = ROOT/scenario
        args = SimpleNamespace(**read_json(directory/'run_manifest.json')['arguments'])
        for project in sorted((directory/'projects').iterdir()):
            saved = torch.load(project/'ndg_encoder.pt', weights_only=False, map_location='cpu')
            split = pd.read_csv(project/'split.csv').sort_values('node_index')
            labels = torch.tensor(split.label.to_numpy(), dtype=torch.float32)
            labels[saved['split']['test']] = float('nan')
            inputs = {k: v for k, v in saved['model_inputs'].items()
                      if k in inspect.signature(ProjectGraph).parameters}
            graph = ProjectGraph(dataset_name=project.name, names=split.name.tolist(),
                                 source_paths=split.source_path.tolist(), y=labels, **inputs)
            keys = {field.name for field in fields(NDGEncoderConfig)}
            config = NDGEncoderConfig(**{k: v for k, v in saved['encoder_config'].items() if k in keys})
            set_seed(args.seed+2000)
            model = make_model(config, torch.device('cpu'))
            epoch, threshold, history = train_masked(model, graph, saved['split']['train'],
                                                    saved['split']['validation'], ndg_args(args))
            # Exact selected-state equality is stronger than matching rounded scores.
            identical = all(torch.equal(value, saved['model_state_dict'][key])
                            for key, value in model.state_dict().items())
            if not identical or epoch != saved['selected_epochs'] or threshold != saved['decision_threshold']:
                raise ValueError(f'Final-stage training no longer reproduces {scenario}/{project.name}')
            records.append(dict(scenario=scenario, project=project.name, selected_state_identical=True,
                                selected_epoch=epoch, threshold=threshold, epochs_run=len(history)))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=REPO_ROOT/'experiments/seed43_audit.json')
    parser.add_argument("--verify-training", action="store_true", help="Retrain the final stage on saved frozen inputs to check exact reproducibility")
    args = parser.parse_args()
    result = compare(ROOT/'baseline_seed43', ROOT/'cluster_seed43')
    uniform = ROOT/'cluster_uniform_audit_seed43'
    if (uniform/'within_project_summary.json').exists():
        result['uniform_control'] = audit_uniform(uniform)
    if args.verify_training:
        result['final_stage_training_replication'] = verify_training()
    # Historical variants are inventoried, never substituted for the primary pair.
    result['historical_run_inventory'] = {}
    for directory in sorted(ROOT.iterdir()):
        summary_path = directory/'within_project_summary.json'
        if summary_path.exists():
            summary = read_json(summary_path)
            result['historical_run_inventory'][directory.name] = summary.get('model_macro_project_metrics', {})
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(macro=result['macro'], paired=result['paired'],
                          integrity=result['integrity'], fixed_half=result['fixed_half_macro_f1']), indent=2))


if __name__ == '__main__':
    main()
