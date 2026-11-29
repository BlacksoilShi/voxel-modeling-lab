// Point sprites have a device-dependent maximum width and clip by their centres.
// At close range, draw camera-facing quads for just the grid cells inside the view.
import * as T from 'three';
const batch = 256;

function bounds(positions) {
  const boxes = new Float32Array(Math.ceil(positions.length / (3 * batch)) * 6);
  for (let i = 0; i < positions.length / 3; i += batch) {
    const k = i / batch * 6;
    boxes.fill(Infinity, k, k + 3);
    boxes.fill(-Infinity, k + 3, k + 6);
    for (let j = i; j < Math.min(i + batch, positions.length / 3); j++) {
      for (let axis = 0; axis < 3; axis++) {
        const p = positions[3*j+axis];
        boxes[k+axis] = Math.min(boxes[k+axis], p);
        boxes[k+3+axis] = Math.max(boxes[k+3+axis], p);
      }
    }
  }
  return boxes;
}

function createCloseView(points) {
  const geometry = new T.InstancedBufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute([
    -1,-1,0, 1,-1,0, -1,1,0, -1,1,0, 1,-1,0, 1,1,0
  ], 3));
  const material = points.material.clone();
  material.visible = true;
  material.uniforms = points.material.uniforms;
  material.defines = {...points.material.defines, CELL_QUAD: 1};
  const mesh = new T.Mesh(geometry, material);
  mesh.frustumCulled = false;
  points.add(mesh);
  return {mesh, boxes: bounds(points.geometry.attributes.position.array)};
}

export function updateCloseView(points, camera, viewport, maxPointSize) {
  const uniforms = points.material.uniforms, pitch = uniforms.pitch.value;
  const diameter = 1.733 * pitch * camera.projectionMatrix.elements[5] * viewport.y * .5 + 2;
  let state = points.userData.closeView;
  const useQuads = diameter > Math.min(48, maxPointSize - 1);
  points.material.visible = !useQuads;
  if (!useQuads) { if (state) state.mesh.visible = false; return; }
  if (!state) state = points.userData.closeView = createCloseView(points);
  state.mesh.visible = true;
  const range = points.geometry.drawRange;
  const key = [camera.zoom, camera.right, camera.top, ...camera.matrixWorldInverse.elements, range.start, range.count].join(',');
  if (key === state.key) return;
  state.key = key;
  const source = points.geometry.attributes, pos = source.position.array, boxes = state.boxes;
  const m = camera.matrixWorldInverse.elements;
  const width = camera.right / (camera.zoom * pitch), height = camera.top / (camera.zoom * pitch);
  const x0 = m[12]/pitch + .5*(m[0]+m[4]+m[8]), y0 = m[13]/pitch + .5*(m[1]+m[5]+m[9]);
  const hits = [];
  const end = Math.min(source.position.count, range.start + range.count);
  for (let first = Math.floor(range.start/batch)*batch; first < end; first += batch) {
    const b = first/batch*6;
    const x=(boxes[b]+boxes[b+3])*.5, y=(boxes[b+1]+boxes[b+4])*.5, z=(boxes[b+2]+boxes[b+5])*.5;
    const dx=(boxes[b+3]-boxes[b])*.5, dy=(boxes[b+4]-boxes[b+1])*.5, dz=(boxes[b+5]-boxes[b+2])*.5;
    if (Math.abs(m[0]*x+m[4]*y+m[8]*z+x0) > width+1+Math.abs(m[0])*dx+Math.abs(m[4])*dy+Math.abs(m[8])*dz ||
        Math.abs(m[1]*x+m[5]*y+m[9]*z+y0) > height+1+Math.abs(m[1])*dx+Math.abs(m[5])*dy+Math.abs(m[9])*dz) continue;
    for (let i = Math.max(range.start, first); i < Math.min(first+batch, end); i++) {
      const x=pos[3*i], y=pos[3*i+1], z=pos[3*i+2];
      if (Math.abs(m[0]*x+m[4]*y+m[8]*z+x0)<=width+1 &&
          Math.abs(m[1]*x+m[5]*y+m[9]*z+y0)<=height+1) hits.push(i);
    }
  }
  const geo = state.mesh.geometry;
  if (hits.length > (state.capacity || 0)) {
    // Dispose the previous GPU buffers before resizing all instance attributes.
    geo.dispose();
    state.capacity = 2 ** Math.ceil(Math.log2(hits.length));
    for (const [name, attr] of Object.entries(source)) {
      const array = attr.isInterleavedBufferAttribute ? attr.data.array : attr.array;
      const values = new array.constructor(state.capacity * attr.itemSize);
      geo.setAttribute(name === 'position' ? 'cellCoord' : name,
        new T.InstancedBufferAttribute(values, attr.itemSize, attr.normalized).setUsage(T.DynamicDrawUsage));
    }
  }
  if (hits.length) for (const [name, attr] of Object.entries(source)) {
    const target = geo.getAttribute(name === 'position' ? 'cellCoord' : name);
    const array = attr.isInterleavedBufferAttribute ? attr.data.array : attr.array;
    const stride = attr.isInterleavedBufferAttribute ? attr.data.stride : attr.itemSize;
    const offset = attr.isInterleavedBufferAttribute ? attr.offset : 0;
    let out = 0;
    for (const i of hits) {
      const src = i*stride+offset;
      for (let k=0; k<attr.itemSize; k++) target.array[out++] = array[src+k];
    }
    target.clearUpdateRanges();
    target.addUpdateRange(0, out);
    target.needsUpdate = true;
  }
  geo.instanceCount = hits.length;
  state.mesh.visible = hits.length > 0;
}
