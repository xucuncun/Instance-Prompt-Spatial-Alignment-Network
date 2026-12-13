"""Training, inference and evaluation for referring image segmentation."""

import argparse
import csv
import importlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import numpy as np


class Samples(Dataset):
    def __init__(self, manifest, size):
        self.manifest = Path(manifest)
        self.records = [json.loads(line) for line in self.manifest.read_text().splitlines()
                        if line.strip()]
        self.size = (size, size)
        ids = [record["id"] for record in self.records]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError(f"Expected nonempty, unique sample IDs in {manifest}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(self.manifest.parent / record["image"]) as source:
            image = np.array(source.convert("RGB").resize(self.size, Image.Resampling.BILINEAR))
        with Image.open(self.manifest.parent / record["mask"]) as source:
            coverage = float(np.count_nonzero(np.array(source.convert("L"))) /
                             (source.width * source.height))
            mask = np.array(source.convert("L").resize(self.size, Image.Resampling.NEAREST))
        return (record["id"], torch.from_numpy(image).permute(2, 0, 1).float() / 255,
                record["text"], torch.from_numpy(mask > 0).long(), coverage)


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


def encode_mask(mask):
    pixels = mask.numpy().ravel(order="F")
    switches = np.flatnonzero(pixels[1:] != pixels[:-1]) + 1
    counts = np.diff(np.r_[0, switches, pixels.size]).tolist()
    if pixels[0]:
        counts.insert(0, 0)
    return json.dumps({"size": list(mask.shape), "counts": counts}, separators=(",", ":"))


def summarize(rows):
    def mean(items):
        return 100 * sum(r["iou"] for r in items) / len(items) if items else None

    total_union = sum(r["union"] for r in rows)
    small = mean([r for r in rows if r["coverage"] <= 0.01])
    large = mean([r for r in rows if r["coverage"] > 0.01])
    result = {f"Pr@0.{t}": 100 * sum(r["iou"] >= t / 10 for r in rows) / len(rows)
              for t in range(5, 10)}
    result.update(oIoU=100 * sum(r["intersection"] for r in rows) / max(total_union, 1),
                  mIoU=mean(rows), small_mIoU=small, higher_coverage_mIoU=large,
                  gap_pp=abs(large - small) if small is not None and large is not None else None)
    return result


@torch.inference_mode()
def evaluate(model, loader, device, csv_path=None):
    model.eval()
    rows = []
    for ids, images, texts, labels, coverage in loader:
        logits = heads(model(images.to(device), texts))[0]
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


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def run(args):
    module, factory = args.factory.rsplit(":", 1)
    model = getattr(importlib.import_module(module), factory)().to(args.device)
    checkpoint = None
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])

    def loader(manifest, shuffle=False):
        return DataLoader(Samples(manifest, args.size), batch_size=args.batch_size,
                          shuffle=shuffle, num_workers=args.workers)

    val, test = loader(args.val), loader(args.test)

    def export():
        for split, data in (("val", val), ("test", test)):
            print(split, json.dumps(evaluate(model, data, args.device,
                                             args.output / f"{split}.csv")), flush=True)

    if args.mode == "evaluate":
        export()
        return

    train = loader(args.train, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    steps = args.epochs * len(train)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: max(0, 1 - step / steps) ** 0.9)
    start, best_val, best_test = 0, -1, -1
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start = checkpoint["epoch"] + 1
        best_val, best_test = checkpoint["best_val"], checkpoint["best_test"]
    args.output.mkdir(parents=True, exist_ok=True)
    for epoch in range(start, args.epochs):
        model.train()
        for _, images, texts, labels, _ in train:
            optimizer.zero_grad(set_to_none=True)
            loss = segmentation_loss(model(images.to(args.device), texts), labels.to(args.device))
            loss.backward()
            optimizer.step()
            scheduler.step()

        val_scores = evaluate(model, val, args.device)
        print(epoch, "val", json.dumps(val_scores), flush=True)
        val_score = val_scores["mIoU"] + val_scores["oIoU"]
        improved = False
        if val_score > best_val:
            best_val = val_score
            test_scores = evaluate(model, test, args.device)
            print(epoch, "test", json.dumps(test_scores), flush=True)
            score = test_scores["mIoU"] + test_scores["oIoU"]
            if score > best_test:
                best_test, improved = score, True
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), epoch=epoch,
                     best_val=best_val, best_test=best_test)
        if improved:
            save_checkpoint(args.output / "best.pth", state)
        save_checkpoint(args.output / "last.pth", state)

    best = args.output / "best.pth"
    if best.is_file():
        state = torch.load(best, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        export()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("--factory", required=True, help="Module and callable as module:factory")
    parser.add_argument("--train")
    parser.add_argument("--val", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=480)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.mode == "train" and not args.train:
        parser.error("train requires --train")
    if args.mode == "evaluate" and not args.checkpoint:
        parser.error("evaluate requires --checkpoint")
    run(args)


if __name__ == "__main__":
    main()
