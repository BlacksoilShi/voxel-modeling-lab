"""Measure silhouette coverage against the matched mesh over five orbit poses."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image

root = Path(sys.argv[1])
def alpha(mode):
    images = [Image.open(root / f'hat-{mode}-{frame}.png') for frame in range(5)]
    return np.stack([np.asarray(im.getchannel('A'), dtype='f4') / 255 for im in images])

reference = alpha('mesh')
assert np.all(np.abs(np.diff(reference, axis=0)).sum(axis=(1,2)) > 0)
scores = []
for mode in ['raw', 'aa']:
    error = alpha(mode) - reference
    spatial = np.abs(error).sum(axis=(1,2)).mean()
    temporal = np.abs(np.diff(error, axis=0)).sum(axis=(1,2)).mean()
    scores.append((spatial, temporal))
    print(f'{mode}: average coverage error {spatial:.2f}, orbit delta residual {temporal:.2f} pixels')
assert np.all(np.array(scores[1]) < scores[0])
print('Reduction:', np.round((1 - np.divide(scores[1], scores[0])) * 100, 2))
