import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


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
