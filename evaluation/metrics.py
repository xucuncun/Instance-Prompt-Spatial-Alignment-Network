"""Aggregate referring segmentation metrics."""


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
