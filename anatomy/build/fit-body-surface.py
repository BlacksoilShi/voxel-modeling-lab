"""Fit assembled internal surfaces to the static atlas skin. Distances are in mm."""
import argparse
import gzip
import json
import struct
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import ROOT, parts, plane

STEP = 2
ORIGIN = np.array([-380, -310, -130])
SHAPE = (910, 210, 381)  # z, y, x
SKIN = next(i for i, p in enumerate(parts) if p['id'] == 'FJ2810')


def envelope():
    mask = np.zeros(SHAPE, bool)
    scale = parts[SKIN]['scale']
    for z, section in enumerate(mask):
        rows = np.frombuffer(plane(SKIN, ORIGIN[2] + z*STEP), '<i2').reshape(-1, 4).astype('i4')
        x, n, y, _ = rows.T
        iy = np.rint((y/scale - ORIGIN[1])/STEP).astype(int)
        lo = np.rint((x/scale - ORIGIN[0])/STEP).astype(int)
        hi = np.rint(((x+n-1)/scale - ORIGIN[0])/STEP).astype(int)
        diff = np.zeros_like(section, dtype='i4')
        np.add.at(diff, (iy, lo), 1)
        np.add.at(diff, (iy, hi+1), -1)
        section[:] = diff.cumsum(axis=1) > 0
    # Seal sub-grid gaps. Fill slices independently so disconnected limbs
    # stay disconnected and openings in one orientation can close in another.
    for axis in (0, 1, 2):
        for section in np.moveaxis(mask, axis, 0):
            section |= ndi.binary_fill_holes(ndi.binary_closing(section))
    field = np.empty(SHAPE, 'f4')
    for start in range(0, SHAPE[0], 40):
        end = min(SHAPE[0], start+40)
        lo, hi = max(0, start-40), min(SHAPE[0], end+40)
        block = mask[lo:hi]
        signed = ndi.distance_transform_edt(block) - ndi.distance_transform_edt(~block)
        field[start:end] = STEP*signed[start-lo:end-lo]
    return ndi.gaussian_filter(field, .85)


@lru_cache(maxsize=2)
def shard(group, number):
    return gzip.decompress((ROOT/'data'/f'mesh-{group}-{number}.gz').read_bytes())


def vertices_of(p):
    number, offset, _ = p['mesh']
    raw = np.frombuffer(shard(p['group'], number), '<u2', p['vertices']*3, offset)
    return raw.reshape(-1, 3)/32 + p['bounds'][0]


def foot_translation(field, side):
    # Use the plantar branches in the forefoot to register the donor foot's
    # height to the recipient sole. Apply one shift to the entire nerve tree.
    heights = []
    for branch in ('medial-plantar', 'lateral-plantar'):
        p = next(p for p in parts if p['id'] == f'za-{side}-leg-{branch}')
        v = vertices_of(p)
        v = v[v[:, 1] < -140]
        x, y = np.rint(((v-ORIGIN)/STEP)[:, :2]).astype(int).T
        columns = field[:100, y, x]
        valid = columns.max(axis=0) > 5
        sole = np.argmax(columns[:, valid] > 0, axis=0)*STEP + ORIGIN[2]
        heights.extend(sole + 7 - v[valid, 2])
    return np.median(heights)


def fit(vertices, field, foot_shift):
    def sample(v):
        return ndi.map_coordinates(field, ((v-ORIGIN)/STEP).T[::-1], order=1, mode='nearest')
    registered = vertices.copy()
    if foot_shift:
        t = np.clip((360-vertices[:, 2])/320, 0, 1)
        registered[:, 2] += foot_shift*t*t*(3-2*t)
    depth = sample(registered)
    # Fit below the mandible. Preserve actual facial openings and exposed tissues.
    chosen = np.flatnonzero(((depth < 10) | (registered[:, 2] != vertices[:, 2])) & (vertices[:, 2] < 1445))
    if not len(chosen):
        return chosen, np.empty((0, 3), '<i2')
    original = vertices[chosen]
    moved = registered[chosen].copy()
    weight = np.clip((1445-original[:, 2])/15, 0, 1)
    for step in range(6):
        d = sample(moved)
        # The smooth falloff carries surrounding vertices with a protrusion.
        shift = (np.logaddexp(0, (3.5-d)/1.6)*1.6 if step == 0 else np.maximum(3.5-d, 0))*weight
        if shift.max() < .02:
            break
        gradient = np.stack([sample(moved+axis)-sample(moved-axis) for axis in np.eye(3)*STEP], axis=1)
        gradient /= np.maximum(np.linalg.norm(gradient, axis=1, keepdims=True), .001)
        moved += gradient*np.minimum(shift, 12)[:, None]
    offsets = np.rint((moved-original)*32).astype('<i2')
    keep = np.any(offsets != 0, axis=1)
    return chosen[keep], offsets[keep]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, help='optional local cache for the signed skin distance grid')
    args = parser.parse_args()
    if args.cache and args.cache.exists():
        field = np.load(args.cache, mmap_mode='r')
    else:
        field = envelope()
        if args.cache:
            np.save(args.cache, field)
    shifts = {f'za-{side}-leg-': foot_translation(field, side) for side in ('left', 'right')}
    data = bytearray()
    count = 0
    for i, p in enumerate(parts):
        # Facial additions already share one registered surface and solid grid.
        if p['id'].startswith('face-') or p['group'] in ('hair', 'skin') or p['bounds'][0][2] >= 1445:
            continue
        shift = next((dz for prefix, dz in shifts.items() if p['id'].startswith(prefix)), 0)
        indices, offsets = fit(vertices_of(p), field, shift)
        if not len(indices):
            continue
        record = np.empty(len(indices), [('index', '<u4'), ('delta', '<i2', 3)])
        record['index'], record['delta'] = indices, offsets
        data.extend(struct.pack('<II', i, len(indices)))
        data.extend(record.tobytes())
        count += 1
    (ROOT/'data'/'body-surface-fit.gz').write_bytes(gzip.compress(bytes(data), mtime=0))
    print(f'{count} fitted surfaces, {len(data):,} bytes before compression', flush=True)


if __name__ == '__main__':
    main()
