#!/usr/bin/env python3
"""Within-project, transductive four-view defect prediction."""
from __future__ import annotations

import argparse
from types import SimpleNamespace
import json
import os
import time
from datetime import datetime, timezone
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import ndg_common as common
import experiment_audit as audit
from thesis_project.models import NDGEncoderConfig
from thesis_project.features.ndg_node_inputs import dependency_feature_names
from thesis_project.training import upstream
from thesis_project.training.ndg import binary_metrics, make_model, model_inputs
from thesis_project.training import rf_hybrid
from thesis_project.training.within_project import (
    InsufficientClassSupport, split_files, scale_from_training, train_masked,
)

PROTOCOL = "within_project_transductive_grouped_holdout"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train four-view AST, CFG, NDG, and metrics models within each project.")
    parser.add_argument("--ndg-index", type=Path, default=Path("outputs/promise/ndg/graph_index.csv"))
    parser.add_argument("--ndg-edge-vocab", type=Path, default=Path("outputs/promise/ndg/edge_type_vocab.json"))
    parser.add_argument("--ndg-feature-names", type=Path, default=Path("outputs/promise/ndg/feature_names.json"))
    parser.add_argument("--ast-index", type=Path, default=Path("outputs/promise/ast/graph_index.csv"))
    parser.add_argument("--ast-node-vocab", type=Path, default=Path("outputs/promise/ast/node_type_vocab.json"))
    parser.add_argument("--cfg-index", type=Path, default=Path("outputs/promise/cfg/graph_index.csv"))
    parser.add_argument("--cfg-node-vocab", type=Path, default=Path("outputs/promise/cfg/node_type_vocab.json"))
    parser.add_argument("--cfg-stmt-vocab", type=Path, default=Path("outputs/promise/cfg/stmt_kind_vocab.json"))
    parser.add_argument("--cfg-invoke-vocab", type=Path, default=Path("outputs/promise/cfg/invoke_kind_vocab.json"))
    parser.add_argument("--cfg-edge-vocab", type=Path, default=Path("outputs/promise/cfg/edge_type_vocab.json"))
    parser.add_argument("--cfg-feature-names", type=Path, default=Path("outputs/promise/cfg/feature_names.json"))
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Default: outputs/promise/within_project/<scenario>/seed_<seed>. Must be empty.")
    parser.add_argument("--upstream-epochs", type=int, default=50)
    parser.add_argument("--ndg-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--ast-batch-size", type=int, default=32)
    parser.add_argument("--cfg-batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--ast-layers", type=int, default=3)
    parser.add_argument("--cfg-layers", type=int, default=3)
    parser.add_argument("--ndg-layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--attention-dropout", type=float, default=0.15)
    parser.add_argument("--fusion", choices=["gated", "cluster"], default="gated",
                        help="Ordinary attention or online-cluster-routed fusion experts.")
    parser.add_argument("--fusion-clusters", type=int, default=3)
    parser.add_argument("--fusion-temperature", type=float, default=0.2)
    parser.add_argument("--fusion-momentum", type=float, default=0.8)
    parser.add_argument("--fusion-routing", choices=["cluster", "uniform"], default="cluster",
                        help="Use soft cluster memberships or a matched uniform-routing control.")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--preflight-only", action="store_true", help="Audit every selected project and save the run manifest without training.")
    parser.add_argument("--require-all-projects", action="store_true", help="Fail before training if any selected project is ineligible.")
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True,
                        help="Require deterministic PyTorch algorithms; unsupported operations fail explicitly.")
    parser.add_argument("--selection", choices=["loss", "smoothed", "ema", "final"], default="ema",
                        help="NDG/fusion checkpoint rule: lowest validation loss, lowest 3-epoch trailing mean, "
                             "an exponential moving average of the weights, or (final) the moving average after "
                             "--ndg-epochs epochs with no early stopping.")
    parser.add_argument("--min-epochs", type=int, default=50,
                        help="First NDG/fusion epoch that may be selected; patience counts eligible epochs only.")
    parser.add_argument("--threshold", choices=["val_f1", "fixed"], default="fixed",
                        help="Decision threshold: maximize validation F1, or fixed 0.5.")
    parser.add_argument("--reuse-upstream", type=Path, default=None,
                        help="Finished run folder whose selected AST/CFG encoders are loaded instead of retrained. "
                             "Its split files must match this run's.")
    parser.add_argument("--rf-feature", action="store_true",
                        help="Add a Random Forest defect probability (out-of-fold on training classes) as one "
                             "extra metrics-view input.")
    parser.add_argument("--rf-blend", action=argparse.BooleanOptionalAction, default=True,
                        help="Blend the final probability with a Random Forest's: (1-a)*model + a*RF, with a "
                             "chosen on validation from 0, 0.25, 0.5, 0.75 (default on; --no-rf-blend turns it off).")
    parser.add_argument("--views", default="ndg,metrics,ast,cfg",
                        help="Comma-separated views the fusion may use (ablation, gated baseline only); "
                             "left-out views are masked like a missing CFG.")
    parser.add_argument("--pooled", action="store_true",
                        help="Train one model on the training classes of all selected projects together "
                             "(same per-project splits; each project is still scored on its own test classes).")
    parser.add_argument("--project", action="append", default=[], help="Run only this project; repeat to select several.")
    args = parser.parse_args(argv)
    if min(args.upstream_epochs, args.ndg_epochs, args.patience, args.ast_batch_size, args.cfg_batch_size) <= 0:
        parser.error("Epochs, patience and batch sizes must be positive")
    if not 1 <= args.min_epochs <= args.ndg_epochs:
        parser.error("--min-epochs must be between 1 and --ndg-epochs")
    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("Learning rate must be finite and positive")
    for name in ("weight_decay", "min_delta"):
        value = getattr(args, name)
        if not np.isfinite(value) or value < 0:
            parser.error(f"{name} must be finite and nonnegative")
    if min(args.hidden_dim, args.embedding_dim, args.ast_layers,
           args.cfg_layers, args.ndg_layers, args.heads) <= 0:
        parser.error("Dimensions, layer counts and heads must be positive")
    if args.hidden_dim % args.heads:
        parser.error("Hidden dimension must be divisible by heads")
    for name in ("dropout", "attention_dropout"):
        if not 0 <= getattr(args, name) < 1:
            parser.error(f"{name} must be in [0, 1)")
    if args.num_workers < 0:
        parser.error("Number of workers must be nonnegative")
    if not 0 <= args.seed < 2**32 - 2000:
        parser.error("Seed and stage offsets must fit the NumPy seed range")
    if not 0 < args.validation_fraction < 1 or not 0 < args.test_fraction < 1 or args.validation_fraction + args.test_fraction >= 1:
        parser.error("Validation/test fractions must be positive and sum to less than one")
    if args.fusion_clusters < 1 or not np.isfinite(args.fusion_temperature) or args.fusion_temperature <= 0:
        parser.error("Fusion cluster count and temperature must be finite and positive")
    if not 0 <= args.fusion_momentum < 1:
        parser.error("Fusion momentum must be in [0, 1)")
    if args.fusion == 'gated' and (args.fusion_clusters != 3 or args.fusion_temperature != .2
                                  or args.fusion_momentum != .8 or args.fusion_routing != 'cluster'):
        parser.error("Cluster routing options require --fusion cluster")
    if args.pooled and args.rf_feature:
        parser.error("--pooled does not support --rf-feature")
    views = tuple(v.strip() for v in args.views.split(",") if v.strip())
    if not views or len(set(views)) != len(views) or set(views) - {"ndg", "metrics", "ast", "cfg"}:
        parser.error("--views must be a comma-separated subset of ndg,metrics,ast,cfg")
    if args.fusion != "gated" and len(views) != 4:
        parser.error("--views ablation requires --fusion gated")
    args.views = tuple(v for v in ("ndg", "metrics", "ast", "cfg") if v in views)
    if args.rf_blend and args.threshold != 'fixed':
        parser.error("--rf-blend uses the fixed 0.5 threshold; add --no-rf-blend for --threshold val_f1")
    return args


def preflight(projects, selected, ast, cfg, args):
    """Assess every project before training; extraction validity and split support differ."""
    rows, splits = [], {}
    for name in selected:
        base = projects[name]
        counts = np.bincount(base.y.astype(int), minlength=2)
        row = dict(project=name, nodes=len(base.y), clean_nodes=int(counts[0]),
                   defective_nodes=int(counts[1]), status='eligible', reason='')
        try:
            split = split_files(base.names, base.source_paths, base.y, args.seed,
                                args.validation_fraction, args.test_fraction)
            if args.fusion == 'cluster' and len(split['train']) < args.fusion_clusters:
                raise InsufficientClassSupport('Fewer training classes than fusion clusters')
            if ast is not None and cfg is not None:
                for view, index in [('ast', ast), ('cfg', cfg)]:
                    _, parts = upstream_indices(index, base, split)
                    row[f'{view}_available_nodes'] = sum(map(len, parts.values()))
            for part, indices in split.items():
                cc = np.bincount(base.y[indices].astype(int), minlength=2)
                row.update({f'{part}_nodes': len(indices), f'{part}_clean': int(cc[0]),
                            f'{part}_defective': int(cc[1])})
            splits[name] = split
        except InsufficientClassSupport as exc:
            row.update(status='ineligible', reason=str(exc))
        rows.append(row)
    return pd.DataFrame(rows), splits

def upstream_indices(index, base, split):
    """Align class views to NDG identities, and hide test labels before any loader."""
    index = index[index.dataset_name.astype(str).eq(base.dataset_name) & index.name.astype(str).isin(base.names)].copy().reset_index(drop=True)
    if index.name.duplicated().any():
        raise ValueError('Duplicate file identities in upstream index')
    by_name = dict(zip(base.names, base.y, strict=True))
    if any(float(row.label) != float(by_name[str(row['name'])]) for _, row in index.iterrows()):
        raise ValueError('Upstream and NDG labels disagree')
    parts = {key: np.flatnonzero(index.name.isin([base.names[i] for i in rows]).to_numpy()) for key, rows in split.items()}
    for key in ['train', 'validation']:
        if len(np.unique(index.iloc[parts[key]].label)) < 2:
            raise InsufficientClassSupport(f'Available upstream {key} graphs lack both classes')
    index.loc[parts['test'], 'label'] = 0  # Test labels are not given to upstream code, even during encoding.
    return index, parts


def reuse_upstream(view, index, model, config, stage, device, source):
    """Load a previous run's selected encoder for this project instead of retraining it.

    The caller has already verified that the source run used the same split. The
    encoder configuration must match exactly, so the embeddings are identical to
    retraining with the same seed.
    """
    checkpoint = torch.load(source/'checkpoints'/f'{view}.pt', map_location='cpu', weights_only=False)
    # Rebuild the saved settings so options added later compare at their defaults.
    if asdict(type(config)(**checkpoint['encoder_config'])) != asdict(config):
        raise ValueError(f'{view} encoder settings differ from the reused run {source}')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    lookup = common.encode_view(view, model, index, np.arange(len(index)), stage, device)
    history = pd.read_csv(source/'history.csv')
    history = history[history.stage.eq(view)].drop(columns=['stage', 'selected']).dropna(axis=1, how='all')
    history = history.to_dict('records')
    return lookup, dict(checkpoint, reused_from=str(source)), history


def train_upstream(view, index, parts, vocab, feature_names, args, device, reuse_from=None):
    stage = common.ast_args(args) if view == 'ast' else common.cfg_args(args)
    dataset_cls = upstream.ASTGraphDataset if view == 'ast' else upstream.CFGGraphDataset
    if view == 'ast':
        model, config = upstream.build_ast_model(stage, len(vocab), device)
    else:
        model, config = upstream.build_cfg_model(stage, *vocab, feature_names, device)
    if reuse_from is not None:
        return reuse_upstream(view, index, model, config, stage, device, reuse_from)
    train_loader = upstream.make_loader(dataset_cls(index, parts['train'], normalize_structural_features=True),
                                        stage.batch_size, shuffle=True, num_workers=stage.num_workers)
    val_loader = upstream.make_loader(dataset_cls(index, parts['validation'], normalize_structural_features=True),
                                      stage.batch_size, shuffle=False, num_workers=stage.num_workers)
    state, history, best = upstream.train_model(model, train_loader, val_loader, index.label.to_numpy(),
                                                parts['train'], stage, device, view)
    model.load_state_dict(state)
    model.eval()
    lookup = common.encode_view(view, model, index, np.arange(len(index)), stage, device)
    return lookup, dict(model_state_dict=state, encoder_config=asdict(config), selected_epochs=best['best_epoch'],
                        protocol=PROTOCOL, refit_after_selection=False), history


def run_project(base, split, ast_data, ast_vocab, cfg_data, cfg_vocabs, cfg_features,
                config, args, device, directory):
    started = time.perf_counter()
    directory.mkdir(parents=True, exist_ok=True)
    if config.fusion_method != args.fusion:
        raise ValueError('Model configuration and fusion experiment mode disagree')
    # Check both views before spending time training either encoder.
    ai, ap = upstream_indices(ast_data, base, split)
    ci, cp = upstream_indices(cfg_data, base, split)
    rows = []
    for part, indices in split.items():
        for i in indices:
            rows.append(dict(dataset_name=base.dataset_name, name=base.names[i], source_path=base.source_paths[i],
                             node_index=int(i), split=part, label=int(base.y[i])))
    pd.DataFrame(rows).to_csv(directory/'split.csv', index=False)
    reuse_from = None
    if args.reuse_upstream is not None:
        reuse_from = common.resolve_path(args.reuse_upstream)/'projects'/base.dataset_name
        if (reuse_from/'split.csv').read_bytes() != (directory/'split.csv').read_bytes():
            raise ValueError(f'Reused upstream run has a different split: {reuse_from}')
    common.set_seed(args.seed)
    ast, ast_checkpoint, ah = train_upstream('ast', ai, ap, ast_vocab, [], args, device, reuse_from)
    common.set_seed(args.seed+1000)
    cfg, cfg_checkpoint, ch = train_upstream('cfg', ci, cp, cfg_vocabs, cfg_features, args, device, reuse_from)
    graph = common.assemble_ndgs(
        {base.dataset_name: base}, ast, cfg, args.embedding_dim, [base.dataset_name],
        num_forward_relations=config.num_edge_types // 2,
    )[base.dataset_name]
    graph, preprocessing = scale_from_training(graph, split['train'])
    rf_probability = None
    if args.rf_feature or args.rf_blend:
        rf_probability = rf_hybrid.rf_probabilities(base.metrics_x, base.y, np.asarray(split['train']),
                                                    np.asarray(base.source_paths), args.seed+3000)
    if args.rf_feature:
        column = torch.as_tensor(rf_probability, dtype=graph.metrics_x.dtype)
        mean, std = column[split['train']].mean(), column[split['train']].std(unbiased=False)
        column = (column-mean)/(std if std > 1e-6 else 1.)
        graph = replace(graph, metrics_x=torch.cat([graph.metrics_x, column[:, None]], dim=1))
        preprocessing.update(rf_feature_mean=float(mean), rf_feature_std=float(std))
    # Expose no test labels to loss/epoch/threshold code.
    hidden_y = graph.y.clone()
    hidden_y[split['test']] = float('nan')
    graph = replace(graph, y=hidden_y).to(device)
    common.set_seed(args.seed+2000)
    model = make_model(config, device)
    epoch, threshold, history = train_masked(
        model, graph, split['train'], split['validation'], common.ndg_args(args))
    model.eval()
    with torch.no_grad():
        embeddings, view_info = model.encoder(**model_inputs(graph), return_attention=True)
        probabilities = torch.sigmoid(model.classifier(embeddings).view(-1)).cpu().numpy()
    test, val = split['test'], split['validation']
    rf_alpha = None
    if args.rf_blend:
        rf_alpha = rf_hybrid.choose_blend_weight(base.y[val], probabilities[val], rf_probability[val])
        probabilities = (1-rf_alpha)*probabilities + rf_alpha*rf_probability
    rows = np.concatenate([val, test])
    predictions = pd.DataFrame(dict(name=np.array(base.names)[rows],
                                    split=['validation'] * len(val) + ['test'] * len(test),
                                    label=base.y[rows].astype(int), probability=probabilities[rows],
                                    prediction=(probabilities[rows] >= threshold).astype(int)))
    if rf_probability is not None:
        predictions['rf_probability'] = rf_probability[rows]
    predictions.to_csv(directory/'predictions.csv', index=False)
    cluster_summary = save_cluster_outputs(model, graph, base, split, view_info, epoch, directory)
    selected = dict(ast=ast_checkpoint['selected_epochs'], cfg=cfg_checkpoint['selected_epochs'], ndg=epoch)
    pd.concat([history_frame(stage, h, selected[stage]) for stage, h in
               [('ast', ah), ('cfg', ch), ('ndg', history)]], ignore_index=True).reindex(
        columns=HISTORY_COLUMNS).to_csv(directory/'history.csv', index=False)
    checkpoints = directory/'checkpoints'
    checkpoints.mkdir(exist_ok=True)
    for name, checkpoint in [('ast', ast_checkpoint), ('cfg', cfg_checkpoint)]:
        torch.save(checkpoint, checkpoints/f'{name}.pt')
    # Self-contained: reloading this file with its saved inputs reproduces the predictions.
    torch.save(dict(protocol=PROTOCOL, encoder_config=asdict(config), model_state_dict=model.cpu().state_dict(),
                    selected_epochs=epoch, decision_threshold=threshold, preprocessing=preprocessing,
                    ndg_node_feature_names=args.ndg_node_feature_names, fusion=cluster_summary,
                    node_names=base.names, split={k: v.tolist() for k,v in split.items()},
                    model_inputs={k: v.detach().cpu() for k,v in model_inputs(graph).items()},
                    rf_blend_weight=rf_alpha, refit_after_selection=False), checkpoints/'ndg.pt')
    metrics = binary_metrics(base.y[test], probabilities[test], threshold)
    row = dict(project=base.dataset_name, train=len(split['train']), validation=len(val), test=len(test),
               test_defective=int(base.y[test].sum()), threshold=threshold,
               **{metric: metrics[metric] for metric in METRIC_COLUMNS},
               ast_epoch=selected['ast'], cfg_epoch=selected['cfg'], ndg_epoch=epoch,
               seconds=round(time.perf_counter()-started, 1))
    if args.rf_blend:
        row['rf_blend_weight'] = rf_alpha
    return row, predictions


def split_frame(base, split):
    rows = []
    for part, indices in split.items():
        for i in indices:
            rows.append(dict(dataset_name=base.dataset_name, name=base.names[i], source_path=base.source_paths[i],
                             node_index=int(i), split=part, label=int(base.y[i])))
    return pd.DataFrame(rows)


def pooled_upstream_indices(data, projects, splits):
    """Concatenate each project's aligned upstream rows; parts are offset into the joint index."""
    frames, parts, offset = [], {k: [] for k in ('train', 'validation', 'test')}, 0
    for name, base in projects.items():
        index, local = upstream_indices(data, base, splits[name])
        frames.append(index)
        for key in parts:
            parts[key].append(local[key] + offset)
        offset += len(index)
    return (pd.concat(frames, ignore_index=True),
            {k: np.concatenate(v).astype(int) for k, v in parts.items()})


def union_graph(graphs):
    """Disjoint union of project graphs (no edges between projects)."""
    offsets = np.cumsum([0] + [g.num_nodes for g in graphs])[:-1]
    cat = lambda field: torch.cat([getattr(g, field) for g in graphs])  # noqa: E731
    return replace(graphs[0], dataset_name='pooled',
                   names=[n for g in graphs for n in g.names],
                   source_paths=[p for g in graphs for p in g.source_paths],
                   metrics_x=cat('metrics_x'), ast_x=cat('ast_x'), cfg_x=cat('cfg_x'),
                   view_mask=cat('view_mask'), y=cat('y'), edge_type=cat('edge_type'),
                   ndg_node_x=cat('ndg_node_x'),
                   edge_index=torch.cat([g.edge_index + int(o) for g, o in zip(graphs, offsets, strict=True)], dim=1)
                   ), offsets


def run_pooled(projects, splits, ast_data, ast_vocab, cfg_data, cfg_vocabs, cfg_features,
               config, args, device, output):
    """P4: one AST encoder, one CFG encoder and one NDG/fusion model for all projects.

    Splits are the per-project splits; metrics and NDG node inputs are scaled
    per project from that project's training classes; the RF blend stays per
    project. Test labels are hidden in every project before any training code.
    """
    started = time.perf_counter()
    if config.fusion_method != args.fusion:
        raise ValueError('Model configuration and fusion experiment mode disagree')
    ai, ap = pooled_upstream_indices(ast_data, projects, splits)
    ci, cp = pooled_upstream_indices(cfg_data, projects, splits)
    for name, base in projects.items():
        directory = output/'projects'/name
        directory.mkdir(parents=True, exist_ok=True)
        split_frame(base, splits[name]).to_csv(directory/'split.csv', index=False)
    reuse_from = None
    if args.reuse_upstream is not None:
        reuse_from = common.resolve_path(args.reuse_upstream)
        for name in projects:
            if ((reuse_from/'projects'/name/'split.csv').read_bytes()
                    != (output/'projects'/name/'split.csv').read_bytes()):
                raise ValueError(f'Reused upstream run has a different split for {name}: {reuse_from}')
    common.set_seed(args.seed)
    ast, ast_checkpoint, ah = train_upstream('ast', ai, ap, ast_vocab, [], args, device, reuse_from)
    common.set_seed(args.seed+1000)
    cfg, cfg_checkpoint, ch = train_upstream('cfg', ci, cp, cfg_vocabs, cfg_features, args, device, reuse_from)
    assembled = common.assemble_ndgs(projects, ast, cfg, args.embedding_dim, list(projects),
                                     num_forward_relations=config.num_edge_types // 2)
    graphs, preprocessing, rf, global_split = [], {}, {}, {k: [] for k in ('train', 'validation', 'test')}
    offset = 0
    for name, base in projects.items():
        split = splits[name]
        graph, preprocessing[name] = scale_from_training(assembled[name], split['train'])
        if args.rf_blend:
            rf[name] = rf_hybrid.rf_probabilities(base.metrics_x, base.y, np.asarray(split['train']),
                                                  np.asarray(base.source_paths), args.seed+3000)
        hidden_y = graph.y.clone()
        hidden_y[split['test']] = float('nan')
        graphs.append(replace(graph, y=hidden_y))
        for key in global_split:
            global_split[key].append(np.asarray(split[key]) + offset)
        offset += graph.num_nodes
    global_split = {k: np.concatenate(v).astype(int) for k, v in global_split.items()}
    graph, offsets = union_graph(graphs)
    graph = graph.to(device)
    common.set_seed(args.seed+2000)
    model = make_model(config, device)
    epoch, threshold, history = train_masked(
        model, graph, global_split['train'], global_split['validation'], common.ndg_args(args))
    model.eval()
    with torch.no_grad():
        embeddings, view_info = model.encoder(**model_inputs(graph), return_attention=True)
        all_probabilities = torch.sigmoid(model.classifier(embeddings).view(-1)).cpu().numpy()
    names = [f'{n}::{c}' for n, b in projects.items() for c in b.names]
    cluster_summary = save_cluster_outputs(model, graph, SimpleNamespace(names=names), global_split,
                                           view_info, epoch, output)
    selected = dict(ast=ast_checkpoint['selected_epochs'], cfg=cfg_checkpoint['selected_epochs'], ndg=epoch)
    pd.concat([history_frame(stage, h, selected[stage]) for stage, h in
               [('ast', ah), ('cfg', ch), ('ndg', history)]], ignore_index=True).reindex(
        columns=HISTORY_COLUMNS).to_csv(output/'history.csv', index=False)
    checkpoints = output/'checkpoints'
    checkpoints.mkdir(exist_ok=True)
    for name, checkpoint in [('ast', ast_checkpoint), ('cfg', cfg_checkpoint)]:
        torch.save(checkpoint, checkpoints/f'{name}.pt')
    rows, blend = [], {}
    for (name, base), start in zip(projects.items(), offsets, strict=True):
        split = splits[name]
        probabilities = all_probabilities[int(start):int(start)+len(base.names)].copy()
        test, val = split['test'], split['validation']
        rf_alpha = None
        if args.rf_blend:
            rf_alpha = rf_hybrid.choose_blend_weight(base.y[val], probabilities[val], rf[name][val])
            probabilities = (1-rf_alpha)*probabilities + rf_alpha*rf[name]
            blend[name] = rf_alpha
        order = np.concatenate([val, test])
        predictions = pd.DataFrame(dict(name=np.array(base.names)[order],
                                        split=['validation'] * len(val) + ['test'] * len(test),
                                        label=base.y[order].astype(int), probability=probabilities[order],
                                        prediction=(probabilities[order] >= threshold).astype(int)))
        if args.rf_blend:
            predictions['rf_probability'] = rf[name][order]
        predictions.to_csv(output/'projects'/name/'predictions.csv', index=False)
        metrics = binary_metrics(base.y[test], probabilities[test], threshold)
        row = dict(project=name, train=len(split['train']), validation=len(val), test=len(test),
                   test_defective=int(base.y[test].sum()), threshold=threshold,
                   **{metric: metrics[metric] for metric in METRIC_COLUMNS},
                   ast_epoch=selected['ast'], cfg_epoch=selected['cfg'], ndg_epoch=epoch,
                   seconds=round((time.perf_counter()-started)/len(projects), 1))
        if args.rf_blend:
            row['rf_blend_weight'] = rf_alpha
        rows.append(row)
        print(f'project={name} status=finished f1={row["f1"]:.4f}', flush=True)
    torch.save(dict(protocol=PROTOCOL, pooled=True, encoder_config=asdict(config),
                    model_state_dict=model.cpu().state_dict(), selected_epochs=epoch, decision_threshold=threshold,
                    preprocessing=preprocessing, ndg_node_feature_names=args.ndg_node_feature_names,
                    fusion=cluster_summary, node_names=names, project_offsets=dict(zip(projects, map(int, offsets))),
                    split={k: v.tolist() for k, v in global_split.items()},
                    model_inputs={k: v.detach().cpu() for k, v in model_inputs(graph).items()},
                    rf_blend_weight=blend or None, refit_after_selection=False), checkpoints/'ndg.pt')
    return rows


HISTORY_COLUMNS = ['stage', 'epoch', 'train_loss', 'validation_loss', 'selection_score', 'selected']
METRIC_COLUMNS = ['f1', 'mcc', 'precision', 'recall', 'accuracy', 'balanced_accuracy', 'g_mean',
                  'roc_auc', 'pr_auc', 'brier_score']


def history_frame(stage, history, selected_epoch):
    """Loss curve of one training stage; ``selected`` marks the kept checkpoint."""
    frame = pd.DataFrame(history, columns=None if history else ['epoch'])
    frame = frame.rename(columns={'val_loss': 'validation_loss'})
    keep = [c for c in ['epoch', 'train_loss', 'validation_loss', 'selection_score'] if c in frame]
    frame = frame[keep]
    frame.insert(0, 'stage', stage)
    frame['selected'] = frame.epoch.eq(selected_epoch)
    return frame


def save_cluster_outputs(model, graph, base, split, info, epoch, directory):
    """Cluster model only: each class's cluster and view weights, plus a short summary.

    Clusters are numbered by K-means, not ranked by defect labels.
    """
    router = model.encoder.late_fusion.cluster_router
    if router is None:
        return None
    q = info['cluster_membership'].cpu().numpy()
    weights = info['view_weights'].cpu().numpy()
    views = info['view_embeddings']
    with torch.no_grad():  # view weights the shared gate alone would give
        shared = model.encoder.late_fusion.gate(views).squeeze(-1)
        shared = torch.softmax(shared.masked_fill(~graph.view_mask, torch.finfo(views.dtype).min), dim=1).cpu().numpy()
    roles = np.empty(len(base.names), dtype=object)
    for role, indices in split.items():
        roles[indices] = role
    clusters = pd.DataFrame(dict(name=base.names, split=roles, cluster=q.argmax(1),
                                 membership=q.max(1).round(4)))
    for view, column in zip(['ndg', 'metrics', 'ast', 'cfg'], weights.T, strict=True):
        clusters[f'weight_{view}'] = column.round(4)
    clusters.to_csv(directory/'clusters.csv', index=False)
    train = split['train']
    sizes = {role: np.bincount(q[idx].argmax(1), minlength=router.clusters).tolist() for role, idx in split.items()}
    mean_weights = {f'cluster_{k}': {view: float(weights[train][q[train].argmax(1) == k, j].mean())
                                     if (q[train].argmax(1) == k).any() else None
                                     for j, view in enumerate(['ndg', 'metrics', 'ast', 'cfg'])}
                    for k in range(router.clusters)}
    summary = dict(router.fit_metadata, routing=router.routing, selected_epoch=epoch,
                   cluster_sizes=sizes, mean_training_view_weights=mean_weights,
                   mean_absolute_view_weight_change_from_shared_gate=float(np.abs(weights - shared).mean()),
                   extra_parameters=sum(p.numel() for p in router.parameters()))
    (directory/'cluster_summary.json').write_text(json.dumps(summary, indent=2))
    return summary


def main():
    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    args = parse_args()
    if args.deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(args.deterministic)
    torch.backends.cudnn.benchmark = False
    device = common.choose_device(args.device)
    output = common.resolve_path(args.output_dir or Path('outputs/promise/within_project')/common_scenario(args)/f'seed_{args.seed}')
    ndg_vocab = common.load_json(common.resolve_path(args.ndg_edge_vocab))
    if sorted(ndg_vocab.values()) != list(range(len(ndg_vocab))):
        raise ValueError('NDG relation IDs must be contiguous from zero')
    relation_names = [name for name, _ in sorted(ndg_vocab.items(), key=lambda item: item[1])]
    args.ndg_node_feature_names = dependency_feature_names(relation_names)
    metric_names = common.load_json(common.resolve_path(args.ndg_feature_names))
    projects = common.load_base_ndgs(common.resolve_path(args.ndg_index), len(ndg_vocab))
    selected = args.project or sorted(projects)
    if len(set(selected)) != len(selected) or set(selected)-set(projects):
        raise ValueError('Requested projects must be unique and exist in the NDG index')
    ast, ast_vocab = upstream.load_ast_inputs(common.resolve_path(args.ast_index), common.resolve_path(args.ast_node_vocab))
    args.ast_feature_dim = int(ast.feature_dim.iloc[0])
    cfg, nv, sv, iv, ev, cfg_features = upstream.load_cfg_inputs(*[common.resolve_path(p) for p in
        [args.cfg_index, args.cfg_node_vocab, args.cfg_stmt_vocab, args.cfg_invoke_vocab, args.cfg_edge_vocab, args.cfg_feature_names]])
    common.validate_cfg_inputs(common.resolve_path(args.cfg_index), ev)
    config = NDGEncoderConfig(metrics_dim=len(metric_names)+int(args.rf_feature), ast_dim=args.embedding_dim, cfg_dim=args.embedding_dim,
                              num_edge_types=2*len(ndg_vocab), ndg_node_dim=len(args.ndg_node_feature_names),
                              hidden_dim=args.hidden_dim,
                              output_dim=args.embedding_dim, num_layers=args.ndg_layers, heads=args.heads,
                              dropout=args.dropout, attention_dropout=args.attention_dropout,
                              fusion_method=args.fusion, fusion_clusters=args.fusion_clusters,
                              fusion_temperature=args.fusion_temperature,
                              fusion_momentum=args.fusion_momentum, fusion_routing=args.fusion_routing,
                              views=args.views)
    eligibility, splits = preflight(projects, selected, ast, cfg, args)
    print(eligibility[['project', 'clean_nodes', 'defective_nodes', 'status', 'reason']].to_string(index=False), flush=True)
    paths = [args.ast_index, args.ast_node_vocab, args.cfg_index, args.cfg_node_vocab,
             args.cfg_stmt_vocab, args.cfg_invoke_vocab, args.cfg_edge_vocab,
             args.cfg_feature_names, args.ndg_index, args.ndg_edge_vocab, args.ndg_feature_names]
    print('Recording environment, source and extracted-input fingerprints...', flush=True)
    input_hashes = audit.fingerprint_inputs(paths, selected, common.resolve_path)
    common.prepare_output_dir(output)
    manifest = dict(protocol=PROTOCOL, model=common_scenario(args), seed=args.seed, started_at=started_at,
                    project_eligibility=eligibility.to_dict('records'), environment=audit.environment(device),
                    stage_seeds=dict(split=args.seed, ast=args.seed, cfg=args.seed+1000, ndg=args.seed+2000),
                    arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                    source_sha256=audit.fingerprint_source(common.REPO_ROOT),
                    input_sha256=input_hashes)
    (output/'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    skipped = eligibility.loc[eligibility.status.eq('ineligible'), ['project', 'reason']].to_dict('records')
    if args.require_all_projects and skipped:
        raise ValueError('Some projects cannot support this protocol. See project_eligibility in '
                         'run_manifest.json; no models were trained.')
    if args.preflight_only:
        print(f'preflight=finished eligible={len(splits)} ineligible={len(skipped)} report={output / "run_manifest.json"}', flush=True)
        return
    if args.pooled:
        eligible = [name for name in selected if name in splits]
        print(f'pooled projects={",".join(eligible)} protocol={PROTOCOL} status=started', flush=True)
        rows = run_pooled({n: projects[n] for n in eligible}, {n: splits[n] for n in eligible}, ast, ast_vocab,
                          cfg, (nv,sv,iv,ev), cfg_features, config, args, device, output)
        pd.DataFrame(rows).to_csv(output/'metrics.csv', index=False)
        write_summary(output, pd.DataFrame(rows), args, skipped, started_at, time.perf_counter()-started)
        print(f'completed={len(rows)} skipped={len(skipped)} summary={output / "summary.md"}', flush=True)
        return
    rows = []
    for name in selected:
        if name not in splits:
            print(f'project={name} status=ineligible; see run_manifest.json', flush=True)
            continue
        print(f'project={name} protocol={PROTOCOL} status=started', flush=True)
        row, _ = run_project(projects[name], splits[name], ast, ast_vocab, cfg, (nv,sv,iv,ev), cfg_features,
                             config, args, device, output/'projects'/name)
        rows.append(row)
        pd.DataFrame(rows).to_csv(output/'metrics.csv', index=False)
        print(f'project={name} status=finished f1={row["f1"]:.4f} seconds={row["seconds"]:.1f}', flush=True)
    write_summary(output, pd.DataFrame(rows), args, skipped, started_at, time.perf_counter()-started)
    print(f'completed={len(rows)} skipped={len(skipped)} summary={output / "summary.md"}', flush=True)


def write_summary(output, metrics, args, skipped, started_at, seconds):
    """summary.json (means over projects, for scripts) and summary.md (for reading)."""
    model = common_scenario(args)
    mean = {m: float(pd.to_numeric(metrics[m]).mean()) for m in METRIC_COLUMNS} if len(metrics) else {}
    std = ({m: float(pd.to_numeric(metrics[m]).std(ddof=1)) for m in METRIC_COLUMNS}
           if len(metrics) else {})
    summary = dict(model=model, seed=args.seed, projects=metrics.project.tolist() if len(metrics) else [],
                   skipped_projects=skipped, mean_over_projects=mean, std_over_projects=std,
                   test_classes=int(metrics.test.sum()) if len(metrics) else 0,
                   protocol=PROTOCOL, test_labels_used_for_training=False,
                   started_at=started_at, finished_at=datetime.now(timezone.utc).isoformat(),
                   elapsed_seconds=round(seconds, 1))
    (output/'summary.json').write_text(json.dumps(summary, indent=2))
    shown = ['f1', 'mcc', 'pr_auc', 'roc_auc', 'precision', 'recall', 'brier_score']
    lines = [f'# {model} model, seed {args.seed}', '',
             'Test-set scores per project. Each model is trained on the project\'s training classes, '
             'its epoch is chosen on validation classes, and the test classes are scored once. '
             '"Mean" averages the projects equally. Threshold and epochs are in `metrics.csv`.', '',
             '| Project | Test classes (defective) | ' + ' | '.join(HEADERS[c] for c in shown) + ' |',
             '|---|---:|' + '---:|' * len(shown)]
    for r in metrics.itertuples(index=False):
        lines.append(f'| {r.project} | {r.test} ({r.test_defective}) | '
                     + ' | '.join(fmt(getattr(r, c)) for c in shown) + ' |')
    if len(metrics):
        lines.append(f'| **Mean** | {int(metrics.test.sum())} ({int(metrics.test_defective.sum())}) | '
                     + ' | '.join(f'**{fmt(mean[c])}**' for c in shown) + ' |')
    if skipped:
        lines += ['', 'Skipped: ' + ', '.join(f"{s['project']} ({s['reason']})" for s in skipped)]
    lines += ['', 'Lower is better for Brier score; higher is better for the others.']
    (output/'summary.md').write_text('\n'.join(lines) + '\n')


HEADERS = dict(f1='F1', mcc='MCC', pr_auc='PR AUC', roc_auc='ROC AUC', precision='Precision',
               recall='Recall', brier_score='Brier score')


def fmt(value):
    return '–' if value is None or pd.isna(value) else f'{float(value):.3f}'


def common_scenario(args):
    if args.fusion == "gated":
        return "baseline"
    return "cluster" if args.fusion_routing == "cluster" else "cluster_uniform"


if __name__ == '__main__':
    main()
