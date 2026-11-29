"""Bake bounded surface samples only for fine mechanical voxels with ambiguous corners."""
import gzip
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

root = Path(__file__).resolve().parents[1]
data = root / 'data'
model = json.loads((data / 'model.json').read_text())
mesh = gzip.decompress((data / 'mesh.gz').read_bytes())
cells = np.frombuffer(gzip.decompress((data / 'mechanical.gz').read_bytes()),
                      dtype=[('xyz','<i2',3),('appearance','u1',6)])
field = np.frombuffer(gzip.decompress((data / 'mechanical-field.gz').read_bytes()), 'i1').reshape(-1,32)
pitch = model['pitch']['mechanical']
with tempfile.TemporaryDirectory() as temp:
    exe = Path(temp) / 'clip-cell'
    subprocess.run(['c++','-std=c++17','-O3',str(root/'build/clip-cell.cpp'),'-o',exe], check=True)
    with tempfile.TemporaryFile() as src, tempfile.TemporaryFile() as dst:
        for part in model['parts']:
            if part['group'] != 'mechanical':
                continue
            start = part['offset']
            owners = start + np.flatnonzero(field[start:start+part['count'],0] == -128)
            n, off = part['vertices'], part['meshOffset']
            v = np.frombuffer(mesh,'<i2',3*n,off).reshape(-1,3).astype(float)/10
            rgb = np.frombuffer(mesh,'u1',3*n,off+6*n).reshape(-1,3)
            f = np.frombuffer(mesh,'<u4',3*part['triangles'],off+9*n).reshape(-1,3)
            area = np.cross(v[f[:,1]]-v[f[:,0]], v[f[:,2]]-v[f[:,0]])
            normal = np.zeros_like(v)
            for j in range(3):
                np.add.at(normal,f[:,j],area)
            normal /= np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)
            src.write(struct.pack('<II',len(owners),len(f)))
            src.write(np.column_stack((cells['xyz'][owners],owners)).astype('<i4').tobytes())
            src.write(np.column_stack((v/pitch, normal, rgb))[f].astype('<f4').tobytes())
        src.seek(0)
        subprocess.run([exe],stdin=src,stdout=dst,check=True)
        print('Packed bytes',dst.tell())
        dst.seek(0)
        with gzip.GzipFile(str(data/'mechanical-edges.gz'),'wb',mtime=0,compresslevel=6) as out:
            while chunk := dst.read(1<<20):
                out.write(chunk)
