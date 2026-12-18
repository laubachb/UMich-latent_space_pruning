#!/usr/bin/env python3
"""Characteristic frame-distance scale of each latent space, used to put frame fill distances on one scale.

scale(element, space) = mean distance between distinct pairs of training frames in the z-scored frame
descriptors (same distances as frame_fill.frame_dist; frames with an undefined descriptor are excluded).

    python frame_scales.py <out csv>
"""
import sys

import numpy as np
import pandas as pd

from frame_fill import ELEMENTS, SPACES, frame_dist

rows = []
for el in ELEMENTS:
    for s in SPACES:
        D, ok = frame_dist(el, s)
        d = D[np.ix_(ok, ok)]
        n = ok.sum()
        rows.append(dict(element=el, space=f"ffill_{s}", n_frames=n, mean_pair_dist=d.sum() / (n * (n - 1)),
                         median_pair_dist=np.median(d[np.triu_indices(n, 1)])))
pd.DataFrame(rows).to_csv(sys.argv[1], index=False)
print(pd.DataFrame(rows).to_string(index=False))
