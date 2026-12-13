# Instance-Prompt Spatial Alignment Network

The training, inference, and evaluation code is available in this repository. The full model implementation will be released upon acceptance of the paper.

## Data and interface

Supply one JSONL manifest per split. Each record contains a unique `id`, an `image` path, a binary `mask` path, and referring `text`. Paths are relative to the manifest. Mask background pixels are zero and foreground pixels are nonzero.

Pass a local model factory with `--factory module:factory`. The factory returns a PyTorch module that accepts a batch of RGB images in `[0, 1]` and the corresponding text strings. The module returns binary segmentation logits or a sequence of logits with the primary prediction first.

## Training and evaluation

```sh
python run.py train --factory local_model:build --train train.jsonl --val val.jsonl --test test.jsonl --output runs/example
python run.py evaluate --factory local_model:build --checkpoint runs/example/best.pth --val val.jsonl --test test.jsonl --output runs/eval
```

Training saves the latest and best checkpoints. Evaluation exports per-sample IoU, intersection, union, original ground-truth coverage, and uncompressed COCO-style RLE predictions. It reports precision at IoU thresholds 0.5 through 0.9, overall IoU, mean IoU, small-target mean IoU, and the absolute mean-IoU gap between the coverage groups (coverage ≤ 1% and coverage > 1%).
