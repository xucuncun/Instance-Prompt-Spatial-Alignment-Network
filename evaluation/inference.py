import csv

import torch
from torch.nn import functional as F

from evaluation.masks import encode_mask
from evaluation.metrics import summarize
from training.losses import heads, primary_output


@torch.inference_mode()
def evaluate(model, loader, device, csv_path=None):
    model.eval()
    rows = []
    for ids, images, texts, labels, coverage in loader:
        logits = heads(primary_output(model(images.to(device), texts)))[0]
        logits = F.interpolate(logits.float(), size=labels.shape[-2:],
                               mode="bilinear", align_corners=False)
        predictions = ((logits[:, 0] > 0) if logits.shape[1] == 1
                       else logits.argmax(dim=1).bool()).cpu()
        for sample_id, prediction, label, fraction in zip(ids, predictions, labels, coverage):
            target = label.bool()
            intersection = int((prediction & target).sum())
            union = int((prediction | target).sum())
            row = dict(sample_id=sample_id, intersection=intersection, union=union,
                       iou=intersection / union if union else 0.0, coverage=float(fraction))
            if csv_path is not None:
                row["rle"] = encode_mask(prediction)
            rows.append(row)
    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return summarize(rows)
