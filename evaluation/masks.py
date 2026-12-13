import json

import numpy as np


def encode_mask(mask):
    pixels = mask.numpy().ravel(order="F")
    switches = np.flatnonzero(pixels[1:] != pixels[:-1]) + 1
    counts = np.diff(np.r_[0, switches, pixels.size]).tolist()
    if pixels[0]:
        counts.insert(0, 0)
    return json.dumps({"size": list(mask.shape), "counts": counts}, separators=(",", ":"))
