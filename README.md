# Instance-Prompt Spatial Alignment Network

The training, inference, and evaluation code is available in this repository. The full model implementation will be released upon acceptance of the paper.

## Repository layout

| Path | Contents |
| --- | --- |
| `run.py` | Command-line entry point |
| `datasets/` | JSONL split loading, image and mask preprocessing, and ground-truth coverage |
| `training/` | Training loop, segmentation losses, and checkpoint saving |
| `evaluation/` | Inference, metric aggregation, and mask encoding |
| `model/` | Reserved for the model implementation after paper acceptance |

## Data and interface

Supply one JSONL manifest per split. Each record contains a unique `id`, an `image` path, a binary `mask` path, and referring `text`. Paths are relative to the manifest. Mask background pixels are zero and foreground pixels are nonzero. For example, a line in `train.jsonl` can be:

```json
{"id":"sample-001","image":"images/tile-001.png","mask":"masks/target-001.png","text":"the small building beside the road"}
```

Use the same record format for validation and test manifests. Multiple expressions can refer to the same image, each with its own sample ID and target mask.

Pass a local model factory with `--factory module:factory`. The factory returns a PyTorch module that accepts a batch of RGB images in `[0, 1]` and the corresponding text strings. The module returns binary segmentation logits or a sequence of logits with the primary prediction first.

For logits or a sequence of logits, training averages weighted cross-entropy (or equivalent binary cross-entropy) and foreground soft Dice across the prediction heads. Both terms have coefficient 1. Class weights are 0.9 for background and 1.1 for foreground.

For the alternative training objective with independent auxiliary supervision, return a dictionary containing `logits` and `auxiliary_probability`. The main loss uses weighted cross-entropy without Dice. An auxiliary probability tensor of shape `[B, 1, H, W]` at the target resolution adds 0.1 times its auxiliary loss, which combines 0.9 times binary cross-entropy and 0.1 times the soft recall penalty. The recall term is skipped for batches without foreground. Set `auxiliary_probability` to `None` for main-only supervision with this objective.

## Training and evaluation

```sh
python run.py train --factory local_model:build --train train.jsonl --val val.jsonl --test test.jsonl --output runs/example
python run.py evaluate --factory local_model:build --checkpoint runs/example/best.pth --val val.jsonl --test test.jsonl --output runs/eval
```

Training saves the latest checkpoint as `last.pth` and selects `best.pth` by the highest validation mIoU + oIoU, keeping the earlier checkpoint on ties. At the end of training it evaluates that checkpoint on validation and test and saves `val.csv` and `test.csv`. When resuming without the previously selected validation checkpoint, selection starts from the supplied checkpoint and the subsequent epochs. Evaluation exports per-sample IoU, intersection, union, original ground-truth coverage, and uncompressed COCO-style RLE predictions. It reports precision at IoU thresholds 0.5 through 0.9, overall IoU, mean IoU, small-target mean IoU, and the absolute mean-IoU gap between the coverage groups (coverage ≤ 1% and coverage > 1%).
