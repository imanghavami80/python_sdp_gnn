"""Grouped within-project splits and transductive, label-masked GNN training."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .ndg import model_inputs, select_f1_threshold


class InsufficientClassSupport(ValueError):
    """A project cannot support three disjoint binary evaluation partitions."""


def split_files(names, source_paths, labels, seed, validation_fraction=.2, test_fraction=.2):
    """Stratify source-file groups, allocating at least one per class per split.

    Mixed-label files are stratified by whether any of their rows are defective.
    Realized node fractions can differ from requested group fractions.
    """
    if not 0 < validation_fraction < 1 or not 0 < test_fraction < 1 or validation_fraction + test_fraction >= 1:
        raise ValueError('Validation/test fractions must be positive and sum to less than one')
    y = np.asarray(labels)
    if len(names) != len(y) or len(source_paths) != len(y) or len(set(names)) != len(names):
        raise ValueError('Node identifiers must be unique and arrays must align')
    if not np.isin(y, [0, 1]).all():
        raise ValueError('Binary labels required')
    groups = {}
    for i, path in enumerate(source_paths):
        if not str(path).strip():
            raise ValueError('Missing source file identity')
        groups.setdefault(str(Path(path).resolve()), []).append(i)
    strata = [[g for g in sorted(groups) if int(y[groups[g]].max()) == c] for c in [0, 1]]
    if min(map(len, strata)) < 3:
        raise InsufficientClassSupport(f'Need >=3 source-file groups per class; found {[len(s) for s in strata]}')
    result = {k: [] for k in ['train', 'validation', 'test']}
    rng = np.random.default_rng(seed)
    for stratum in strata:
        order = rng.permutation(len(stratum))
        n_test = max(1, int(round(len(stratum)*test_fraction)))
        n_val = max(1, int(round(len(stratum)*validation_fraction)))
        while n_test+n_val >= len(stratum):
            if n_test >= n_val and n_test > 1:
                n_test -= 1
            elif n_val > 1:
                n_val -= 1
            else:
                raise InsufficientClassSupport('Insufficient training groups')
        parts = {'test': order[:n_test], 'validation': order[n_test:n_test+n_val], 'train': order[n_test+n_val:]}
        for split, positions in parts.items():
            for i in positions:
                result[split].extend(groups[stratum[i]])
    for split, rows in result.items():
        result[split] = np.array(sorted(rows), dtype=np.int64)
        if len(np.unique(y[rows])) != 2:
            raise InsufficientClassSupport(f'{split} does not contain both classes')
    return result


def scale_from_training(graph, indices):
    """Persist source-only preprocessing parameters for exact checkpoint reuse."""
    x = graph.metrics_x
    train = x[indices]
    medians = torch.nanmedian(train, dim=0).values
    medians = torch.nan_to_num(medians, nan=0.)
    missing = torch.isnan(train).all(dim=0)
    imputed = torch.where(torch.isnan(x), medians, x)
    mean = imputed[indices].mean(dim=0)
    std = imputed[indices].std(dim=0, unbiased=False)
    std = torch.where(std > 1e-6, std, torch.ones_like(std))
    metrics = (imputed-mean)/std
    metrics[:, missing] = 0  # No training evidence for this coordinate.
    ndg_node = graph.ndg_node_x
    params = dict(metric_medians=medians.tolist(), metric_mean=mean.tolist(), metric_std=std.tolist(),
                  all_missing_metric_columns=torch.where(missing)[0].tolist())
    if ndg_node is not None and ndg_node.shape[1]:
        nm = ndg_node[indices].mean(dim=0)
        ns = ndg_node[indices].std(dim=0, unbiased=False)
        ns = torch.where(ns > 1e-6, ns, torch.ones_like(ns))
        ndg_node = (ndg_node - nm) / ns
        params.update(ndg_node_mean=nm.tolist(), ndg_node_std=ns.tolist())
    if (not torch.isfinite(metrics).all()
            or (ndg_node is not None and not torch.isfinite(ndg_node).all())):
        raise ValueError('Non-finite preprocessed features')
    return replace(graph, metrics_x=metrics,
                   ndg_node_x=ndg_node), params


def apply_training_scaling(graph, params):
    """Scale another graph (for example the full graph of an inductive run) with saved training parameters."""
    x = graph.metrics_x
    medians = torch.as_tensor(params['metric_medians'], dtype=x.dtype)
    mean = torch.as_tensor(params['metric_mean'], dtype=x.dtype)
    std = torch.as_tensor(params['metric_std'], dtype=x.dtype)
    metrics = (torch.where(torch.isnan(x), medians, x) - mean) / std
    metrics[:, params['all_missing_metric_columns']] = 0
    ndg_node = graph.ndg_node_x
    if ndg_node is not None and ndg_node.shape[1]:
        ndg_node = ((ndg_node - torch.as_tensor(params['ndg_node_mean'], dtype=ndg_node.dtype))
                    / torch.as_tensor(params['ndg_node_std'], dtype=ndg_node.dtype))
    if not torch.isfinite(metrics).all() or (ndg_node is not None and not torch.isfinite(ndg_node).all()):
        raise ValueError('Non-finite preprocessed features')
    return replace(graph, metrics_x=metrics, ndg_node_x=ndg_node)


def induced_subgraph(graph, keep, num_forward_relations):
    """Graph restricted to ``keep`` (sorted node ids): only edges between kept nodes, and NDG
    node inputs recomputed from those edges, so removed nodes leave no trace."""
    from thesis_project.features.ndg_node_inputs import dependency_node_inputs

    keep = np.asarray(sorted(keep))
    position = np.full(graph.num_nodes, -1)
    position[keep] = np.arange(len(keep))
    edges = graph.edge_index.cpu().numpy()
    kept = (position[edges[0]] >= 0) & (position[edges[1]] >= 0)
    edge_index = position[edges[:, kept]]
    edge_type = graph.edge_type.cpu().numpy()[kept]
    ndg_node_x = dependency_node_inputs(len(keep), edge_index, edge_type, num_forward_relations)
    index = torch.as_tensor(keep)
    return replace(graph, names=[graph.names[i] for i in keep],
                   source_paths=[graph.source_paths[i] for i in keep],
                   metrics_x=graph.metrics_x[index], ast_x=graph.ast_x[index], cfg_x=graph.cfg_x[index],
                   view_mask=graph.view_mask[index], y=graph.y[index],
                   edge_index=torch.as_tensor(edge_index, dtype=graph.edge_index.dtype),
                   edge_type=torch.as_tensor(edge_type, dtype=graph.edge_type.dtype),
                   ndg_node_x=torch.as_tensor(ndg_node_x, dtype=graph.metrics_x.dtype)), position


SELECTION_WINDOW = 3  # epochs averaged by the 'smoothed' rule
EMA_DECAY = 0.9  # per optimizer step; fixed before evaluation, not tuned


def train_masked(model, graph, train_indices, validation_indices, args):
    """Full graph forward passes; training and validation labels selected explicitly.

    Checkpoint selection (``args.selection``):
      - ``loss``: the epoch with the lowest validation loss (original rule);
      - ``smoothed``: the epoch whose trailing mean validation loss over
        ``SELECTION_WINDOW`` epochs is lowest;
      - ``ema``: an exponential moving average of the weights is evaluated and
        selected by its validation loss.
      - ``final``: no early stopping; train ``args.epochs`` epochs and keep the
        exponential moving average of the weights after the last epoch.
        Validation loss is still recorded but chooses nothing.
    No checkpoint before ``args.min_epochs`` is eligible, and patience counts
    only eligible epochs. ``args.threshold`` is ``val_f1`` (maximize validation
    F1) or ``fixed`` (0.5, matching the class-balanced loss).
    """
    selection = getattr(args, 'selection', 'loss')
    min_epochs = getattr(args, 'min_epochs', 1)
    threshold_rule = getattr(args, 'threshold', 'val_f1')
    if selection not in {'loss', 'smoothed', 'ema', 'final'} or threshold_rule not in {'val_f1', 'fixed'}:
        raise ValueError('Unknown checkpoint selection or threshold rule')
    if not 1 <= min_epochs <= args.epochs:
        raise ValueError('min_epochs must be between 1 and the number of epochs')
    train = torch.as_tensor(train_indices, device=graph.y.device, dtype=torch.long)
    val = torch.as_tensor(validation_indices, device=graph.y.device, dtype=torch.long)
    if not len(train) or not len(val) or set(train.tolist()) & set(val.tolist()):
        raise ValueError('Nonempty disjoint train/validation indices required')
    y = graph.y[train]
    if not torch.isfinite(y).all() or not torch.isfinite(graph.y[val]).all():
        raise ValueError('Training and validation labels must be finite')
    pos_weight = (1-y).sum()/y.sum().clamp_min(1)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_state, best_loss, best_epoch, stale = None, float('inf'), 0, 0
    inputs = model_inputs(graph)
    router = model.encoder.late_fusion.cluster_router
    routing_weights = None
    if router is not None:
        routing_weights = initialize_fusion(model, graph, train, args.seed)
    ema = None
    history, val_losses = [], []
    for epoch in range(1, args.epochs+1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(**inputs)
        loss = criterion(logits[train], graph.y[train])
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        model.eval()
        with torch.no_grad():
            if router is not None:
                views = model.encoder(**inputs, return_fusion_inputs=True)
                router.update_centroids(views[train], graph.view_mask[train], routing_weights)
            val_loss = float(criterion(model(**inputs)[val], graph.y[val]))
        if not np.isfinite(val_loss):
            raise ValueError('Non-finite validation loss')
        val_losses.append(val_loss)
        row = dict(epoch=epoch, train_loss=float(loss.detach()), validation_loss=val_loss)
        if router is not None:
            with torch.no_grad():
                q = router.memberships(router.normalized(views[train], graph.view_mask[train]), graph.view_mask[train])
                mass = (q * routing_weights[:, None]).sum(0) / routing_weights.sum()
                row.update(routing_entropy=float(-(q * q.clamp_min(1e-8).log()).sum(1).mean()),
                           active_hard_clusters=int(q.argmax(1).unique().numel()))
                row.update({f'cluster_{i}_soft_mass': float(value) for i, value in enumerate(mass)})
        candidate = None
        if selection == 'final':
            ema = update_ema(ema, model)
            history.append(row)
            print(f'ndg_epoch={epoch:03d} train_loss={float(loss.detach()):.4f} val_loss={val_loss:.4f}', flush=True)
            continue
        if selection == 'loss':
            score = val_loss
        elif selection == 'smoothed':
            score = float(np.mean(val_losses[-SELECTION_WINDOW:]))
        else:
            ema = update_ema(ema, model)
            score, candidate = evaluate_ema(model, ema, inputs, criterion, val, graph.y)
        if selection != 'loss':
            row['selection_score'] = score
        history.append(row)
        print(f'ndg_epoch={epoch:03d} train_loss={float(loss.detach()):.4f} val_loss={val_loss:.4f}', flush=True)
        if epoch < min_epochs:
            continue
        if score < best_loss-args.min_delta:
            best_state = candidate or {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_loss, best_epoch, stale = score, epoch, 0
        else:
            stale += 1
        if stale >= args.patience:
            break
    if selection == 'final':
        _, best_state = evaluate_ema(model, ema, inputs, criterion, val, graph.y)
        best_epoch = args.epochs
    if best_state is None:
        raise ValueError('No model selected')
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probabilities = torch.sigmoid(model(**inputs)[val]).cpu().numpy()
    if threshold_rule == 'fixed':
        threshold = 0.5
    else:
        threshold = select_f1_threshold(graph.y[val].cpu().numpy(), probabilities)
    return best_epoch, threshold, history


def update_ema(ema, model, decay=EMA_DECAY):
    """Average parameters over optimizer steps, starting from the first trained weights."""
    with torch.no_grad():
        current = {name: p.detach().clone() for name, p in model.named_parameters()}
        if ema is None:
            return current
        return {name: decay * ema[name] + (1 - decay) * value for name, value in current.items()}


def evaluate_ema(model, ema, inputs, criterion, val, y):
    """Validation loss and full state of the averaged weights; live weights are restored."""
    params = dict(model.named_parameters())
    live = {name: p.detach().clone() for name, p in params.items()}
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(ema[name])
        model.eval()
        loss = float(criterion(model(**inputs)[val], y[val]))
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        for name, p in params.items():
            p.copy_(live[name])
    if not np.isfinite(loss):
        raise ValueError('Non-finite validation loss')
    return loss, state


def initialize_fusion(model, graph, train_indices, seed):
    """Fit only on training embeddings; source files have equal total weight.

    Held-out graph features remain visible through the base transductive GNN,
    but no validation/test row is a direct centroid fitting observation.
    """
    router = model.encoder.late_fusion.cluster_router
    train = torch.as_tensor(train_indices, dtype=torch.long, device=graph.y.device)
    if router is None:
        raise ValueError('Cluster fusion is not enabled')
    if not len(train) or train.unique().numel() != len(train):
        raise ValueError('Unique nonempty training indices required')
    paths = [str(Path(graph.source_paths[int(i)]).resolve()) for i in train.cpu()]
    _, inverse, counts = np.unique(paths, return_inverse=True, return_counts=True)
    weights = torch.as_tensor(1 / counts[inverse], device=graph.y.device, dtype=graph.metrics_x.dtype)
    model.eval()
    with torch.no_grad():
        views = model.encoder(**model_inputs(graph), return_fusion_inputs=True)
        router.fit_metadata = router.initialize(views[train], graph.view_mask[train], weights, seed)
    return weights
