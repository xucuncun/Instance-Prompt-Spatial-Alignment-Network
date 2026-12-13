import torch
from torch.nn import functional as F


def heads(output):
    return output if isinstance(output, (tuple, list)) else [output]



def segmentation_loss(output, target):
    losses = []
    for logits in heads(output):
        labels = F.interpolate(target[:, None].float(), size=logits.shape[-2:],
                               mode="nearest-exact")[:, 0].long()
        logits = logits.float()
        weights = logits.new_tensor([0.9, 1.1])
        if logits.shape[1] == 1:
            pixel_weights = weights[labels]
            loss = F.binary_cross_entropy_with_logits(
                logits[:, 0], labels.float(), reduction="none")
            losses.append((loss * pixel_weights).sum() / pixel_weights.sum())
        else:
            losses.append(F.cross_entropy(logits, labels, weight=weights))
    return torch.stack(losses).mean()
