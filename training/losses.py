import torch
from torch.nn import functional as F


def heads(pred):
    if isinstance(pred, (list, tuple)):
        if not pred:
            raise ValueError('Segmentation output list must not be empty')
        return pred
    return (pred,)


def _target_at_prediction_size(gt, pred):
    if gt.ndim == 4 and gt.shape[1] == 1:
        gt = gt.squeeze(1)
    if pred.shape[-2:] != gt.shape[-2:]:
        gt = F.interpolate(gt.unsqueeze(1).float(), size=pred.shape[-2:], mode='nearest-exact').squeeze(1).to(dtype=gt.dtype)
    return gt


def _segmentation_loss(pred, gt):
    losses = []
    for logits in heads(pred):
        if logits.ndim != 4 or logits.shape[1] not in (1, 2):
            raise ValueError('Expected segmentation logits shaped [B,1,H,W] or [B,2,H,W]')
        target = _target_at_prediction_size(gt, logits)
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        weight = logits.new_tensor([0.9, 1.1])
        if logits.shape[1] == 1:
            pixel_weight = weight[target.long()]
            bce = F.binary_cross_entropy_with_logits(logits[:, 0], target.to(dtype=logits.dtype), reduction='none')
            losses.append((bce * pixel_weight).sum() / pixel_weight.sum())
        else:
            losses.append(F.cross_entropy(logits, target, weight=weight))
    return torch.stack(losses).mean()


def _dice_loss(pred, gt):
    losses = []
    for logits in heads(pred):
        if logits.ndim != 4 or logits.shape[1] not in (1, 2):
            raise ValueError('Expected segmentation logits shaped [B,1,H,W] or [B,2,H,W]')
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        target = _target_at_prediction_size(gt, logits).to(dtype=logits.dtype)
        probability = logits[:, 0].sigmoid() if logits.shape[1] == 1 else logits.softmax(dim=1)[:, 1]
        intersection = (probability * target).sum(dim=(-2, -1))
        denominator = probability.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1))
        losses.append((1 - (2 * intersection + 1e-06) / (denominator + 1e-06)).mean())
    return torch.stack(losses).mean()


def _low_resolution_loss(low_pred, target):
    with torch.autocast(device_type=low_pred.device.type, enabled=False):
        probability = low_pred.float().squeeze(1)
        target_float = target.float()
        bce = F.binary_cross_entropy(probability, target_float)
        low_loss = 0.9 * bce
        positives = target_float.sum()
        if positives > 0:
            recall = (probability * target_float).sum() / positives
            low_loss = low_loss + 0.1 * (1.0 - recall)
    return low_loss


def primary_output(output):
    """Unwrap an output with separately supervised low-resolution probabilities."""
    return output["logits"] if isinstance(output, dict) else output


def segmentation_loss(output, target):
    """Apply the original training objective for the supplied output contract."""
    prediction = primary_output(output)
    loss = _segmentation_loss(prediction, target)
    if isinstance(output, dict):
        auxiliary = output["auxiliary_probability"]
        if auxiliary is not None:
            loss = loss + 0.1 * _low_resolution_loss(auxiliary, target)
        return loss
    return loss + _dice_loss(prediction, target)
