import torch
import torch.nn.functional as F


__all__ = [
    'loss_with_sample_weights',
    'loss_with_target_histogram',
    'boundary_geometry_loss']


def loss_with_sample_weights(criterion, pred, y, weights):
    assert weights.dim() == 1
    assert pred.shape[0] == y.shape[0] == weights.shape[0]

    reduction_backup = criterion.reduction
    criterion.reduction = 'none'

    weights = weights.float() / weights.sum()

    loss = criterion(pred, y)
    loss = loss.sum(dim=1) if loss.dim() > 1 else loss
    loss = (loss * weights).sum()

    criterion.reduction = reduction_backup

    return loss


def loss_with_target_histogram(criterion, pred, y_hist):
    assert pred.dim() == 2
    assert y_hist.dim() == 2
    assert pred.shape[0] == y_hist.shape[0]

    y_mask = y_hist != 0
    logits_flat = pred.repeat_interleave(y_mask.sum(dim=1), dim=0)
    y_flat = torch.where(y_mask)[1]
    weights = y_hist[y_mask]

    loss = loss_with_sample_weights(
        criterion, logits_flat, y_flat, weights)

    return loss


def boundary_geometry_loss(
        embedding,
        data,
        geometry_keys=None,
        normal_key='normal',
        boundary_threshold=0.15,
        boundary_quantile=None,
        boundary_temperature=0.05,
        embedding_margin=0.75,
        max_edges=200000):
    """Penalize over-smooth embeddings across geometric boundaries.

    The boundary score is computed from traditional point-cloud geometry
    descriptors already stored on neighboring superpoints: curvature,
    linearity, planarity, scattering, elevation, and normal-angle jumps.
    """
    if geometry_keys is None:
        geometry_keys = ['curvature', 'linearity', 'planarity', 'scattering']

    if isinstance(embedding, (tuple, list)):
        embedding = embedding[0]

    edge_index = getattr(data, 'edge_index', None)
    if edge_index is None or edge_index.numel() == 0:
        return embedding.new_zeros(())

    source, target = edge_index
    valid = source != target
    source = source[valid]
    target = target[valid]
    if source.numel() == 0:
        return embedding.new_zeros(())

    if max_edges is not None and max_edges > 0 and source.numel() > max_edges:
        step = max(1, source.numel() // max_edges)
        source = source[::step][:max_edges]
        target = target[::step][:max_edges]

    signals = []
    for key in geometry_keys:
        values = getattr(data, key, None)
        if values is None:
            continue
        values = values.float()
        if values.dim() == 1:
            values = values.view(-1, 1)
        diff = (values[source] - values[target]).abs().mean(dim=1)
        scale = diff.detach().mean().clamp_min(1e-6)
        signals.append(diff / scale)

    normal = getattr(data, normal_key, None)
    if normal is not None:
        normal = F.normalize(normal.float(), dim=1, eps=1e-6)
        angle_jump = 1 - (normal[source] * normal[target]).sum(dim=1).abs()
        signals.append(angle_jump.clamp_min(0))

    if len(signals) == 0:
        return embedding.new_zeros(())

    boundary_signal = torch.stack(signals, dim=0).mean(dim=0)
    if boundary_quantile is not None:
        q = float(boundary_quantile)
        if 0 < q < 1 and boundary_signal.numel() > 1:
            boundary_threshold = torch.quantile(boundary_signal.detach(), q)

    boundary_weight = torch.sigmoid(
        (boundary_signal - boundary_threshold) / max(boundary_temperature, 1e-6))

    embedding = F.normalize(embedding.float(), dim=1, eps=1e-6)
    embedding_distance = (embedding[source] - embedding[target]).norm(dim=1)

    repulsive_penalty = F.relu(embedding_margin - embedding_distance).pow(2)
    repulsive_denom = boundary_weight.detach().sum().clamp_min(1)
    loss = (boundary_weight * repulsive_penalty).sum() / repulsive_denom

    return loss
