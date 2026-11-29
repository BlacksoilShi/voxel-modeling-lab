"""blender -b --disable-autoexec einar_release_v1.blend -P extract.py -- WORK"""
import json
import sys
from pathlib import Path
import bpy
import numpy as np

work = Path(sys.argv[-1])
dst = work / 'meshes'
dst.mkdir(parents=True, exist_ok=True)
original = list(bpy.context.scene.objects)
rig = bpy.data.objects['META-einar']
bones = {b.name: [list(rig.matrix_world @ p) for p in (b.head_local, b.tail_local)] for b in rig.data.bones}
(work / 'landmarks.json').write_text(json.dumps(bones))
def group(o):
    name=o.name
    collections={c.name for c in o.users_collection}
    if not name.startswith('GEO-'): return
    for key in ('jacket','pants','boots','sweater'):
        if key in collections: return key
    if 'human_hand' in collections: return 'glove' if 'glove' in name else 'skin'
    if collections.intersection(('einar.geometry.arm','bolts','hydraulics','hand','arm_guard')): return 'mechanical'
    if 'einar.geometry.satchel' in collections or 'einar.geometry.satchel.wrench' in collections: return 'satchel'
    if 'new_inner_mouth' in collections: return 'skin'
    if name=='GEO-einar_hat': return 'hat'
    if name in ('GEO-einar_head','GEO-eye.L','GEO-eye.R') or 'plica_semilunaris' in name: return 'skin'
    if 'einar.geometry.preview' in collections and 'preview' in name: return 'hairbase'

def arr(coll, attr, stride, typ):
    a=np.empty(len(coll)*stride,typ)
    coll.foreach_get(attr,a)
    return a.reshape(-1,stride)

def world(o,xyz):
    m=np.asarray(o.matrix_world)
    result=((np.einsum('ij,nj->ni',m[:3,:3],xyz)+m[:3,3])*1000).astype('f4')
    if not np.isfinite(result).all():raise ValueError(o.name+' has invalid coordinates')
    return result

# The release hides many detailed objects with rig drivers. Evaluating their
# cached matrix_world while hidden returns identity for clothes and hose fittings.
def enable(layer):
    layer.exclude=False
    layer.hide_viewport=False
    layer.collection.hide_viewport=False
    for child in layer.children:enable(child)

bpy.context.scene.render.use_simplify=False
enable(bpy.context.view_layer.layer_collection)
for o in original:
    if o.animation_data:
        for driver in o.animation_data.drivers:
            if 'hide_' in driver.data_path or driver.data_path.startswith('modifiers['):driver.mute=True
    o.hide_viewport=False
    o.hide_set(False)
    if o.type=='ARMATURE':o.data.pose_position='REST'
    for m in o.modifiers:
        if m.type=='SUBSURF':
            m.show_viewport=True
            m.levels=3 if o.name=='GEO-einar_head' else 2 if o.name in ('GEO-einar_jacket_main','GEO-einar_pants_main','GEO-einar_hat') else 1
        elif m.type=='NODES' and m.name=='RIG-Displacement':
            m.show_viewport=True
        elif m.type in ('ARMATURE','LATTICE','NODES','CORRECTIVE_SMOOTH','SURFACE_DEFORM','MULTIRES'):
            m.show_viewport=False
    o.update_tag()
bpy.context.scene.frame_set(1)
bpy.context.view_layer.update()
selected=[(o,o,group(o)) for o in original if group(o) and o.type=='MESH']
dg=bpy.context.evaluated_depsgraph_get()
index=[]
relief={}
for src,o,g in selected:
    obj=o.evaluated_get(dg);m=obj.to_mesh();m.calc_loop_triangles()
    f=arr(m.loop_triangles,'vertices',3,'i4')
    if not len(f):continue
    v=world(o,arr(m.vertices,'co',3,'f4'))
    mats=[a for a in src.data.materials]
    colors=np.array([np.clip(np.asarray(a.diffuse_color[:3]) if a else [.3]*3,0,1) for a in mats] or [[.3]*3])
    colors=np.where(colors<=.0031308,12.92*colors,1.055*colors**(1/2.4)-.055)
    names=[a.name if a else '' for a in mats]
    indices=arr(m.loop_triangles,'material_index',1,'i4').ravel()
    uv=np.zeros((0,3,2),'f4')
    if src.name in ('GEO-einar_head','GEO-einar_jacket_main','GEO-einar_pants_main','GEO-einar_sweater','GEO-einar_glove','GEO-einar_hat'):
        layer=m.uv_layers.get('UVMap')
        uv=arr(layer.data,'uv',2,'f4')[arr(m.loop_triangles,'loops',3,'i4')]
    # Aggregate forearm and hand influences for the one-joint elbow test.
    groups={i for i,x in enumerate(src.vertex_groups) if x.name.endswith('.R') and any(w in x.name.lower() for w in ('forearm','wrist','hand','finger','thumb','index','palm','middle','pinky','ring'))}
    w=np.array([min(1,sum(k.weight for k in p.groups if k.group in groups)) for p in m.vertices],dtype='f4') if g in ('jacket','glove','skin') else np.empty(0,'f4')
    rig=bpy.data.objects['RIG-einar'];valid={vg.index:vg.name for vg in src.vertex_groups if vg.name in rig.data.bones and rig.data.bones[vg.name].use_deform}
    names_b=list(valid.values()); lookup={k:j for j,k in enumerate(valid)}
    influence=np.zeros((len(v),4),'u2');strength=np.zeros((len(v),4),'f4')
    if valid:
        for j,vert in enumerate(m.vertices):
            top=sorted(((s.weight,lookup[s.group]) for s in vert.groups if s.group in valid and s.weight>.0001),reverse=True)[:4]
            for k,(sw,si) in enumerate(top):influence[j,k]=si;strength[j,k]=sw
    target=src
    while target and not any(c.type=='ARMATURE' for c in target.constraints):target=target.parent
    rigid=[t.subtarget for c in (target.constraints if target else []) if c.type=='ARMATURE' for t in c.targets if t.subtarget]
    np.savez(dst/(src.name+'.npz'),influence=influence,strength=strength,bones=names_b,rigid=rigid,v=v,f=f,mat=indices,colors=(colors*255).round().astype('u1'),uv=uv,w=w)
    index.append(dict(name=src.name,group=g,materials=names,triangles=len(f)))
    obj.to_mesh_clear()
    displacement=src.modifiers.get('RIG-Displacement')
    if displacement and displacement.type=='NODES':
        displacement.show_viewport=False
        bpy.context.view_layer.update()
        neutral=src.evaluated_get(dg);base=neutral.to_mesh()
        neutral_v=world(src,arr(base.vertices,'co',3,'f4'))
        delta=np.linalg.norm(v-neutral_v,axis=1)
        relief[src.name]={'vertices':len(v),'p95Mm':float(np.percentile(delta,95)),'maxMm':float(delta.max())}
        neutral.to_mesh_clear()
        displacement.show_viewport=True
        bpy.context.view_layer.update()
for src in original:
    if src.type!='CURVES' or 'GEO-einar_' not in src.name: continue
    d=src.data
    x=arr(d.position_data,'vector',3,'f4')
    pos=world(src,x)
    offset=arr(d.curve_offset_data,'value',1,'i4').ravel()
    np.savez(dst/(src.name+'.npz'),v=pos,offset=offset)
    index.append(dict(name=src.name,group='strands',curves=len(offset)-1))
(work/'relief.json').write_text(json.dumps(relief))
(work/'objects.json').write_text(json.dumps(index))
print('Extracted',len(index),'parts')
