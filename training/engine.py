import importlib
import json

import torch
from torch.utils.data import DataLoader

from datasets.manifest import Samples
from evaluation.inference import evaluate
from training.checkpoints import save_checkpoint
from training.losses import segmentation_loss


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
    start, best_val, best_val_epoch = 0, -1, None
    args.output.mkdir(parents=True, exist_ok=True)
    best = args.output / "best.pth"
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start = checkpoint["epoch"] + 1
        saved_best = (torch.load(best, map_location="cpu", weights_only=True)
                      if best.is_file() and "best_val_epoch" in checkpoint else None)
        if (saved_best is not None
                and saved_best.get("best_val_epoch") == checkpoint["best_val_epoch"]
                and saved_best["epoch"] == checkpoint["best_val_epoch"]
                and saved_best["best_val"] == checkpoint["best_val"]):
            best_val = checkpoint["best_val"]
            best_val_epoch = checkpoint["best_val_epoch"]
        else:
            scores = evaluate(model, val, args.device)
            best_val = scores["mIoU"] + scores["oIoU"]
            best_val_epoch = checkpoint["epoch"]
            save_checkpoint(best, dict(checkpoint, best_val=best_val,
                                       best_val_epoch=best_val_epoch))
        del saved_best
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
        improved = val_score > best_val
        if improved:
            best_val = val_score
            best_val_epoch = epoch
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), epoch=epoch,
                     best_val=best_val, best_val_epoch=best_val_epoch)
        if improved:
            save_checkpoint(best, state)
        save_checkpoint(args.output / "last.pth", state)

    if best_val_epoch is not None:
        state = torch.load(best, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        print(f'Exporting val and test from best validation epoch {state["epoch"]}', flush=True)
        export()
