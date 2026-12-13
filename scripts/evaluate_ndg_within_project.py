#!/usr/bin/env python3
"""Within-project, transductive four-view defect prediction."""
from __future__ import annotations

import argparse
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
from thesis_project.models.metric_clusters import cluster_defect_rate_feature
from thesis_project.features.ndg_node_inputs import dependency_feature_names
from thesis_project.training import upstream
from thesis_project.training.ndg import binary_metrics, make_model, model_inputs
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
    parser.add_argument("--fusion-expert-init", choices=["random", "zero"], default="random",
                        help="Cluster experts start random (original) or at zero (identical to the baseline).")
    parser.add_argument("--fusion-routing-input", choices=["dropout", "clean"], default="dropout",
                        help="During training, route with dropout views (original) or dropout-free views.")
    parser.add_argument("--cluster-method", choices=["none", "local-heads", "defect-rate"], default="none",
                        help="Metric clustering of classes: per-cluster logit corrections or a cluster "
                             "defect-rate feature (training classes only).")
    parser.add_argument("--metric-clusters", type=int, default=3)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--preflight-only", action="store_true", help="Audit every selected project and save the run manifest without training.")
    parser.add_argument("--require-all-projects", action="store_true", help="Fail before training if any selected project is ineligible.")
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True,
                        help="Require deterministic PyTorch algorithms; unsupported operations fail explicitly.")
    parser.add_argument("--selection", choices=["loss", "smoothed", "ema"], default="ema",
                        help="NDG/fusion checkpoint rule: lowest validation loss, lowest 3-epoch trailing mean, "
                             "or an exponential moving average of the weights.")
    parser.add_argument("--min-epochs", type=int, default=10,
                        help="First NDG/fusion epoch that may be selected; patience counts eligible epochs only.")
    parser.add_argument("--threshold", choices=["val_f1", "fixed"], default="fixed",
                        help="Decision threshold: maximize validation F1, or fixed 0.5.")
    parser.add_argument("--reuse-upstream", type=Path, default=None,
                        help="Finished run folder whose selected AST/CFG encoders are loaded instead of retrained. "
                             "Its split files must match this run's.")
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
    if args.fusion == 'gated' and (args.fusion_expert_init != 'random' or args.fusion_routing_input != 'dropout'):
        parser.error("Expert initialization and routing input require --fusion cluster")
    if args.metric_clusters < 1 or (args.cluster_method == 'none' and args.metric_clusters != 3):
        parser.error("--metric-clusters must be positive and requires --cluster-method")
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
            if args.cluster_method != 'none' and len(split['train']) < args.metric_clusters:
                raise InsufficientClassSupport('Fewer training classes than metric clusters')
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
    checkpoint = torch.load(source/f'{view}_encoder.pt', map_location='cpu', weights_only=False)
    if checkpoint['encoder_config'] != asdict(config):
        raise ValueError(f'{view} encoder settings differ from the reused run {source}')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    lookup = common.encode_view(view, model, index, np.arange(len(index)), stage, device)
    history = pd.read_csv(source/f'{view}_selection_history.csv').to_dict('records')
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
    metadata = dict(protocol=PROTOCOL, seed=args.seed, grouping='resolved Java source path',
                    full_unlabeled_graph_visible=True, test_labels_used_for_training=False,
                    refit_after_selection=False, counts={k: len(v) for k, v in split.items()},
                    class_counts={k: np.bincount(base.y[v].astype(int), minlength=2).tolist() for k,v in split.items()})
    (directory/'split.json').write_text(json.dumps(metadata, indent=2))
    reuse_from = None
    if args.reuse_upstream is not None:
        reuse_from = common.resolve_path(args.reuse_upstream)/'projects'/base.dataset_name
        if (reuse_from/'split.csv').read_bytes() != (directory/'split.csv').read_bytes():
            raise ValueError(f'Reused upstream run has a different split: {reuse_from}')
    common.set_seed(args.seed)
    stage_started = time.perf_counter()
    ast, ast_checkpoint, ah = train_upstream('ast', ai, ap, ast_vocab, [], args, device, reuse_from)
    ast_seconds = time.perf_counter()-stage_started
    common.set_seed(args.seed+1000)
    stage_started = time.perf_counter()
    cfg, cfg_checkpoint, ch = train_upstream('cfg', ci, cp, cfg_vocabs, cfg_features, args, device, reuse_from)
    cfg_seconds = time.perf_counter()-stage_started
    graph = common.assemble_ndgs(
        {base.dataset_name: base}, ast, cfg, args.embedding_dim, [base.dataset_name],
        num_forward_relations=config.num_edge_types // 2,
    )[base.dataset_name]
    graph, preprocessing = scale_from_training(graph, split['train'])
    metric_clustering = None
    if config.cluster_method == 'defect-rate':
        # Uses training labels only; computed before test labels are hidden
        # but never reads them (see cluster_defect_rate_feature).
        feature, metric_clustering = cluster_defect_rate_feature(
            graph.metrics_x.cpu().numpy(), np.where(np.isin(np.arange(len(base.y)), split['train']), base.y, np.nan),
            split['train'], base.source_paths, config.metric_clusters, args.seed)
        extra = torch.as_tensor(feature, dtype=graph.metrics_x.dtype).unsqueeze(1)
        graph = replace(graph, metrics_x=torch.cat([graph.metrics_x, extra], dim=1))
        config = replace(config, metrics_dim=config.metrics_dim + 1)
        preprocessing['cluster_defect_rate'] = metric_clustering
    # Expose no test labels to loss/epoch/threshold code.
    hidden_y = graph.y.clone()
    hidden_y[split['test']] = float('nan')
    graph = replace(graph, y=hidden_y).to(device)
    common.set_seed(args.seed+2000)
    model = make_model(config, device)
    stage_started = time.perf_counter()
    epoch, threshold, history = train_masked(
        model, graph, split['train'], split['validation'], common.ndg_args(args))
    ndg_seconds = time.perf_counter()-stage_started
    if model.local_heads is not None:
        metric_clustering = model.local_heads.fit_metadata
    if metric_clustering is not None:
        (directory/'metric_clustering.json').write_text(json.dumps(metric_clustering, indent=2))
    model.eval()
    with torch.no_grad():
        embeddings, view_info = model.encoder(**model_inputs(graph), return_attention=True)
        probabilities = torch.sigmoid(model.logits(embeddings, graph.metrics_x)).cpu().numpy()
    test = split['test']
    majority = float(np.mean(base.y[split['train']]) >= .5)
    predictions = pd.DataFrame(dict(dataset_name=base.dataset_name, name=np.array(base.names)[test],
                                    source_path=np.array(base.source_paths)[test], label=base.y[test].astype(int),
                                    probability=probabilities[test], prediction=(probabilities[test] >= threshold).astype(int),
                                    decision_threshold=threshold, majority_class_probability=majority,
                                    majority_class_prediction=int(majority)))
    predictions.to_csv(directory/'test_node_predictions.csv', index=False)
    val = split['validation']
    pd.DataFrame(dict(name=np.array(base.names)[val], label=base.y[val].astype(int), probability=probabilities[val])).to_csv(directory/'validation_predictions.csv', index=False)
    np.save(directory/'test_node_embeddings.npy', embeddings[test].cpu().numpy())
    # Aligned, post-projection vectors used by fusion. Missing AST/CFG rows are zero
    # and identified by view_mask; node_names preserve the graph's row order.
    aligned_views = view_info['view_embeddings'].cpu().numpy()
    np.savez_compressed(directory/'file_view_embeddings.npz',
                        node_names=np.asarray(base.names),
                        view_mask=graph.view_mask.cpu().numpy(),
                        ndg=aligned_views[:, 0], metrics=aligned_views[:, 1],
                        ast=aligned_views[:, 2], cfg=aligned_views[:, 3],
                        fusion_weights=view_info['view_weights'].cpu().numpy())
    fusion_result = save_fusion_artifacts(model, graph, base, split, view_info, epoch, directory)
    pd.DataFrame(history).to_csv(directory/'ndg_selection_history.csv', index=False)
    for name, checkpoint, h in [('ast', ast_checkpoint, ah), ('cfg', cfg_checkpoint, ch)]:
        pd.DataFrame(h).to_csv(directory/f'{name}_selection_history.csv', index=False)
        torch.save(checkpoint, directory/f'{name}_encoder.pt')
    torch.save(dict(protocol=PROTOCOL, encoder_config=asdict(config), model_state_dict=model.cpu().state_dict(),
                    selected_epochs=epoch, decision_threshold=threshold, preprocessing=preprocessing,
                    ndg_node_input='dependencies', view_count=4,
                    ndg_node_feature_names=args.ndg_node_feature_names,
                    fusion=fusion_result, metric_clustering=metric_clustering,
                    node_names=base.names, split={k: v.tolist() for k,v in split.items()},
                    model_inputs={k: v.detach().cpu() for k,v in model_inputs(graph).items()},
                    refit_after_selection=False), directory/'ndg_encoder.pt')
    metrics = binary_metrics(base.y[test], probabilities[test], threshold)
    majority_scores = binary_metrics(base.y[test], np.full(len(test), majority))
    return dict(project=base.dataset_name, train_nodes=len(split['train']), validation_nodes=len(val), test_nodes=len(test),
                ndg_node_input='dependencies', view_count=4,
                fusion=args.fusion, cluster_method=args.cluster_method,
                ast_selected_epochs=ast_checkpoint['selected_epochs'], cfg_selected_epochs=cfg_checkpoint['selected_epochs'],
                ndg_selected_epochs=epoch, decision_threshold=threshold,
                ast_epochs_run=len(ah), cfg_epochs_run=len(ch), ndg_epochs_run=len(history),
                ast_seconds=ast_seconds, cfg_seconds=cfg_seconds,
                ndg_seconds=ndg_seconds,
                elapsed_seconds=time.perf_counter()-started,
                **{f'model_{k}': v for k,v in metrics.items()},
                **{f'majority_class_{k}': v for k,v in majority_scores.items()}), predictions


def save_fusion_artifacts(model, graph, base, split, info, epoch, directory):
    """Save routing behavior without using defect labels to rank clusters."""
    router = model.encoder.late_fusion.cluster_router
    if router is None:
        return None
    q = info['cluster_membership'].cpu().numpy()
    routes = info['fusion_routes'].cpu().numpy()
    experts = info['expert_view_weights'].cpu().numpy()
    weights = info['view_weights'].cpu().numpy()
    views = info['view_embeddings']
    with torch.no_grad():
        ordinary_logits = model.encoder.late_fusion.gate(views).squeeze(-1)
        ordinary_logits = ordinary_logits.masked_fill(~graph.view_mask, torch.finfo(views.dtype).min)
        ordinary = torch.softmax(ordinary_logits, dim=1).cpu().numpy()
    roles = np.empty(len(base.names), dtype=object)
    for role, indices in split.items():
        roles[indices] = role
    assignments = pd.DataFrame(dict(name=base.names, source_path=base.source_paths, split=roles,
                                    cluster=q.argmax(1), routing_confidence=q.max(1),
                                    routing_entropy=-(q * np.log(np.maximum(q, 1e-8))).sum(1)))
    for view, column in zip(['ndg', 'metrics', 'ast', 'cfg'], weights.T, strict=True):
        assignments[f'weight_{view}'] = column
    assignments.to_csv(directory/'fusion_assignments.csv', index=False)
    profiles = []
    for role, indices in split.items():
        for cluster in range(router.clusters):
            members = indices[q[indices].argmax(1) == cluster]
            row = dict(split=role, cluster=cluster, hard_classes=len(members),
                       mean_soft_membership=float(q[indices, cluster].mean()),
                       mean_effective_route=float(routes[indices, cluster].mean()))
            for j, view in enumerate(['ndg', 'metrics', 'ast', 'cfg']):
                row[f'expert_weight_{view}'] = float(experts[indices, cluster, j].mean())
                row[f'member_weight_{view}'] = float(weights[members, j].mean()) if len(members) else None
            profiles.append(row)
    pd.DataFrame(profiles).to_csv(directory/'fusion_profiles.csv', index=False)
    np.savez_compressed(directory/'fusion_routing.npz', node_names=np.asarray(base.names),
                        memberships=q, effective_routes=routes, expert_view_weights=experts,
                        fusion_weights=weights, view_mask=graph.view_mask.cpu().numpy())
    train = split['train']
    summary = dict(router.fit_metadata, routing=router.routing, selected_epoch=epoch,
                   extra_parameters=sum(p.numel() for p in router.parameters()),
                   selected_training_hard_counts=np.bincount(q[train].argmax(1), minlength=router.clusters).tolist(),
                   selected_training_soft_mass=q[train].mean(0).tolist(),
                   selected_training_mean_entropy=float(-(q[train] * np.log(np.maximum(q[train], 1e-8))).sum(1).mean()),
                   mean_absolute_attention_change_from_shared_gate=float(np.abs(weights-ordinary).mean()))
    (directory/'fusion_summary.json').write_text(json.dumps(summary, indent=2))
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
    config = NDGEncoderConfig(metrics_dim=len(metric_names), ast_dim=args.embedding_dim, cfg_dim=args.embedding_dim,
                              num_edge_types=2*len(ndg_vocab), ndg_node_dim=len(args.ndg_node_feature_names),
                              hidden_dim=args.hidden_dim,
                              output_dim=args.embedding_dim, num_layers=args.ndg_layers, heads=args.heads,
                              dropout=args.dropout, attention_dropout=args.attention_dropout,
                              fusion_method=args.fusion, fusion_clusters=args.fusion_clusters,
                              fusion_temperature=args.fusion_temperature,
                              fusion_momentum=args.fusion_momentum, fusion_routing=args.fusion_routing,
                              fusion_expert_init=args.fusion_expert_init,
                              fusion_routing_input=args.fusion_routing_input,
                              cluster_method=args.cluster_method, metric_clusters=args.metric_clusters)
    eligibility, splits = preflight(projects, selected, ast, cfg, args)
    print(eligibility[['project', 'clean_nodes', 'defective_nodes', 'status', 'reason']].to_string(index=False), flush=True)
    paths = [args.ast_index, args.ast_node_vocab, args.cfg_index, args.cfg_node_vocab,
             args.cfg_stmt_vocab, args.cfg_invoke_vocab, args.cfg_edge_vocab,
             args.cfg_feature_names, args.ndg_index, args.ndg_edge_vocab, args.ndg_feature_names]
    print('Recording environment, source and extracted-input fingerprints...', flush=True)
    input_hashes = audit.fingerprint_inputs(paths, selected, common.resolve_path)
    common.prepare_output_dir(output)
    eligibility.to_csv(output/'project_eligibility.csv', index=False)
    manifest = dict(protocol=PROTOCOL, started_at=started_at, environment=audit.environment(device),
                    stage_seeds=dict(split=args.seed, ast=args.seed, cfg=args.seed+1000, ndg=args.seed+2000),
                    arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                    source_sha256=audit.fingerprint_source(common.REPO_ROOT),
                    input_sha256=input_hashes)
    (output/'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    skipped = eligibility.loc[eligibility.status.eq('ineligible'), ['project', 'reason']].to_dict('records')
    if args.require_all_projects and skipped:
        raise ValueError('Some projects cannot support this protocol. See project_eligibility.csv; no models were trained.')
    if args.preflight_only:
        print(f'preflight=finished eligible={len(splits)} ineligible={len(skipped)} report={output / "project_eligibility.csv"}', flush=True)
        return
    rows, frames = [], []
    for name in selected:
        if name not in splits:
            print(f'project={name} status=ineligible; see project_eligibility.csv', flush=True)
            continue
        print(f'project={name} protocol={PROTOCOL} status=started', flush=True)
        base = projects[name]
        row, predictions = run_project(base, splits[name], ast, ast_vocab, cfg, (nv,sv,iv,ev), cfg_features,
                                       config, args, device, output/'projects'/name)
        rows.append(row); frames.append(predictions)
        pd.DataFrame(rows).to_csv(output/'project_metrics.csv', index=False)
        print(f'project={name} status=finished f1={row["model_f1"]:.4f} seconds={row["elapsed_seconds"]:.1f}', flush=True)
    summary = dict(protocol=PROTOCOL, requested_projects=selected, completed_projects=len(rows), skipped_projects=skipped,
                    ndg_node_input='dependencies', view_count=4,
                    fusion=args.fusion,
                    split_fractions=dict(train=1-args.validation_fraction-args.test_fraction, validation=args.validation_fraction, test=args.test_fraction),
                    transductive=True, test_labels_used_for_training=False, refit_after_selection=False,
                    started_at=started_at, finished_at=datetime.now(timezone.utc).isoformat(),
                    elapsed_seconds=time.perf_counter()-started)
    if frames:
        predictions = pd.concat(frames, ignore_index=True)
        predictions.to_csv(output/'all_test_node_predictions.csv', index=False)
        summary.update(nodes_evaluated=len(predictions),
                       model_macro_project_metrics=common.aggregate_fold_metrics(pd.DataFrame(rows),'model'),
                       majority_class_macro_project_metrics=common.aggregate_fold_metrics(
                           pd.DataFrame(rows), 'majority_class'))
    (output/'within_project_summary.json').write_text(json.dumps(summary, indent=2))
    print(f'completed={len(rows)} skipped={len(skipped)} summary={output / "within_project_summary.json"}', flush=True)


def common_scenario(args):
    if args.fusion == "gated":
        return "baseline"
    return "cluster" if args.fusion_routing == "cluster" else "cluster_uniform"


if __name__ == '__main__':
    main()
