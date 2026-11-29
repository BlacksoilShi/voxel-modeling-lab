"""Bake local tangent planes from the distributed reference mesh for voxel display."""
import gzip
import json
from pathlib import Path

import igl
import numpy as np

data = Path(__file__).resolve().parents[1] / 'data'
model = json.loads((data / 'model.json').read_text())
mesh = gzip.decompress((data / 'mesh.gz').read_bytes())
cells = np.dtype([('position', '<i2', 3), ('appearance', 'u1', 6)])


def packed_planes(centers, pitch, vertices, faces, tree, normals):
    _, triangles, nearest = tree.squared_distance(vertices, faces, np.ascontiguousarray(centers))
    n = normals[triangles]
    offset = np.sum((nearest - centers) * n, axis=1) / pitch
    # Octahedral normal encoding, plus signed distance from the centre in cell widths.
    octa = n / np.maximum(np.abs(n).sum(axis=1, keepdims=True), 1e-12)
    xy = octa[:, :2].copy()
    lower = octa[:, 2] < 0
    xy[lower] = (1 - np.abs(xy[lower, ::-1])) * np.where(xy[lower] < 0, -1, 1)
    encoded = np.rint(np.column_stack((xy, np.clip(offset, -1, 1))) * 127).astype('i1')
    # The coarse LOD can contain a conservative cell just outside the source.
    # Keep the whole box if a local plane cannot represent its contents.
    encoded[(np.abs(offset) > .867) | (np.linalg.norm(n, axis=1) < .9), 2] = -128
    return encoded


for group, fine_pitch in model['pitch'].items():
    parts = [p for p in model['parts'] if p['group'] == group]
    if not parts or any('meshOffset' not in p for p in parts):
        continue
    for suffix, pitch, start, count in [('', fine_pitch, 'offset', 'count'),
                                        ('-lod', model['lodPitch'], 'lodOffset', 'lodCount')]:
        source = np.frombuffer(gzip.decompress((data / f'{group}{suffix}.gz').read_bytes()), cells)
        with gzip.GzipFile(str(data / f'{group}{suffix}-planes.gz'), 'wb', compresslevel=5, mtime=0) as dst:
            total = 0
            for part in parts:
                assert total == part[start]
                n, pos = part['vertices'], part['meshOffset']
                vertices = np.frombuffer(mesh, '<i2', 3*n, pos).reshape(-1,3).astype('f8') / 10
                faces = np.frombuffer(mesh, '<u4', part['triangles']*3, pos+9*n).reshape(-1,3).astype('i8')
                tri = vertices[faces]
                normal = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
                lengths = np.linalg.norm(normal,axis=1)
                valid = lengths > 1e-8
                faces = np.ascontiguousarray(faces[valid])
                normals = normal[valid] / lengths[valid,None]
                tree = igl.AABB()
                if len(faces): tree.init(vertices, faces)
                positions = source['position'][total:total+part[count]]
                for i in range(0, len(positions), 65536):
                    centers = (positions[i:i+65536].astype('f8') + .5) * pitch
                    if len(faces):
                        encoded = packed_planes(centers, pitch, vertices, faces, tree, normals)
                    else:
                        encoded = np.zeros((len(centers),3),'i1')
                        encoded[:,2] = -128
                    dst.write(encoded.tobytes())
                total += len(positions)
            assert total == len(source)
    print(group, flush=True)
