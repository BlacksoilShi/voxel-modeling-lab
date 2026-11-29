// Each record belongs to an occupied parent voxel. All vertex offsets are in [0,1]
// within that cell. Polygons are stored in part order for independent isolation.
import * as T from 'three';
import { lighting } from './voxel-surface.js';

export function mechanicalEdges(buffer, cells, parts, pitch, camRot) {
  const bytes = new Uint8Array(buffer), data = new DataView(buffer);
  let vertexCount = 0, indexCount = 0;
  for (let offset = 0; offset < bytes.length;) {
    const count = bytes[offset + 4];
    if (!(count >= 3 && count <= 9) || offset + 5 + count * 9 > bytes.length)
      throw Error('机械棱边记录损坏');
    vertexCount += count;
    indexCount += (count - 2) * 3;
    offset += 5 + count * 9;
  }
  const xyz = new Float32Array(vertexCount * 3), normals = new Int8Array(xyz.length);
  const colors = new Uint8Array(xyz.length), indices = new Uint32Array(indexCount);
  const ranges = Object.fromEntries(parts.map(p => [p.id, [0, 0]]));
  let part = 0, index = 0, vertex = 0;
  for (let offset = 0; offset < bytes.length;) {
    const cell = data.getUint32(offset, true), count = bytes[offset + 4];
    while (part < parts.length && cell >= parts[part].offset + parts[part].count) part++;
    if (part === parts.length || cell < parts[part].offset) throw Error('机械棱边归属错误');
    const range = ranges[parts[part].id];
    if (range[1] === 0) range[0] = index;
    range[1] += (count - 2) * 3;
    for (let j = 2; j < count; j++) {
      indices[index++] = vertex;
      indices[index++] = vertex + j - 1;
      indices[index++] = vertex + j;
    }
    offset += 5;
    for (let j = 0; j < count; j++, vertex++, offset += 9) {
      for (let k = 0; k < 3; k++) {
        xyz[vertex*3+k] = (cells[cell*3+k] + bytes[offset+k]/255) * pitch;
        normals[vertex*3+k] = bytes[offset+3+k];
        colors[vertex*3+k] = bytes[offset+6+k];
      }
    }
  }
  const geo = new T.BufferGeometry();
  geo.setAttribute('position', new T.BufferAttribute(xyz, 3));
  geo.setAttribute('normal', new T.BufferAttribute(normals, 3, true));
  geo.setAttribute('color', new T.BufferAttribute(colors, 3, true));
  geo.setIndex(new T.BufferAttribute(indices, 1));
  const material = new T.ShaderMaterial({
    side: T.DoubleSide, vertexColors: true, uniforms: { camRot: {value: camRot}, gloss: {value: .21} },
    vertexShader: 'varying vec3 rgb, norm; void main(){rgb=color; norm=normal; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
    fragmentShader: `uniform mat3 camRot;uniform float gloss;varying vec3 rgb,norm;void main(){vec3 albedo=rgb,n=normalize(norm);${lighting}}`
  });
  const mesh = new T.Mesh(geo, material);
  mesh.userData.ranges = ranges;
  return mesh;
}
