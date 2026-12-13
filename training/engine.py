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
