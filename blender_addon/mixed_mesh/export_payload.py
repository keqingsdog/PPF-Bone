"""Write a native session from an explicitly partitioned conforming tet mesh."""
from pathlib import Path
from shutil import copytree
import re
import numpy as np

def export_payload(template, dest, topology, vertices, young=3200.0, initial_velocity=None, driven_pins=(),
                   solid_density=None, shell_young=None, shell_density=1.0, shell_bend=.05, soft_ids=(), soft_pull=0.0, rod_edges=(), rigid_faces=(), rigid_density=500., rod_young=0.0, rod_density=0.0, element_params=None):
    template, dest = Path(template), Path(dest)
    if dest.exists():
        raise ValueError("Choose a fresh output directory")
    from .rigid_export import weld_plan, write_rigid
    plan=weld_plan(vertices,topology,rigid_faces,rod_edges,rigid_density)
    if not np.isfinite(young) or young<=0:
        raise ValueError("Solid stiffness must be positive")
    shell_young=1000. if shell_young is None else shell_young
    for name,value in (("Solid density",solid_density),("Shell density",shell_density),("Shell stiffness",shell_young),("Shell bending",shell_bend),("Rod Young",rod_young),("Rod density",rod_density)):
        if value is not None and (not np.isfinite(value) or value<0 or (name not in ("Shell bending","Rod Young","Rod density") and value==0)):
            raise ValueError(f"{name} is invalid")
    pinned=np.asarray(topology.static_vertices,dtype=np.int64)
    from .static_anchors import prepare, StaticTrack, write_transform_pin
    x=np.asarray(vertices,dtype=np.float64)
    original_pinned=pinned
    carrier,pinned,driven_pins=prepare(x,plan,pinned,driven_pins,soft_ids if soft_pull else ())
    if not (len(topology.elastic_tets) or len(topology.shell_faces) or len(rod_edges) or carrier):
        raise ValueError("至少需要一个可变形的 Solid、Shell、Rod 单元或带 Static 锚点的刚体")
    used=set()
    blocks=[]
    transforms=[]
    for spec in driven_pins:
        if isinstance(spec, StaticTrack):
            ids = spec.ids
            if (not len(ids) or not np.isin(ids, pinned).all() or len(np.unique(ids)) != len(ids)
                    or any(int(i) in used for i in ids)):
                raise ValueError("Static 动画占用了未固定或已绑定的顶点")
            used.update(map(int, ids))
            transforms.append(spec)
            continue
        ids,timing,targets=spec[:3]
        transition=spec[3] if len(spec)==4 else "smooth"
        if transition not in ("smooth","linear"):
            raise ValueError("invalid pin interpolation")
        ids=np.asarray(ids);timing=np.asarray(timing);targets=np.asarray(targets)
        if (ids.ndim!=1 or len(ids)==0 or ids.dtype.kind not in "iu" or len(np.unique(ids))!=len(ids)
            or not np.isin(ids,pinned).all() or any(int(i) in used for i in ids)
            or timing.ndim!=2 or timing.shape[1]!=2 or not len(timing) or timing.dtype.kind not in "iuf"
            or not np.isfinite(timing).all() or np.any(timing[:,0]<0)
            or np.any(timing[:,1]<=timing[:,0]) or np.any(timing[1:,0]<timing[:-1,1])
            or targets.shape!=(len(timing),len(ids),3) or not np.isfinite(targets).all()):
            raise ValueError("invalid, overlapping, or unpinned animation pin block")
        used.update(map(int,ids))
        blocks.append((ids,timing,targets,transition))
    held=np.setdiff1d(pinned,np.asarray(sorted(used),dtype=np.int64))
    if len(held):
        blocks.insert(0,(held,[],[],"linear"))
    soft_ids=np.asarray(soft_ids,dtype=np.int64)
    if not np.isfinite(soft_pull) or soft_pull<0 or not np.isin(soft_ids,original_pinned).all():
        raise ValueError("无效的 Static 碰撞面软约束")
    typed=[]
    for ids,timing,targets,transition in blocks:
        sel=np.isin(ids,soft_ids) if soft_pull else np.zeros(len(ids),dtype=bool)
        for mask,pull in ((~sel,0.0),(sel,soft_pull)):
            if not mask.any():
                continue
            typed.append((ids[mask],timing,targets[:,mask,:] if len(timing) else [],transition,pull))
    blocks=typed
    copytree(template, dest, ignore=lambda p,n:[x for x in n if x not in ('bin','param','param.toml','info.toml') and not x.endswith('.bin')])
    b=dest/'bin'
    for p in b.glob('pdrd*'):p.unlink()
    for p in b.glob('pin-*'):p.unlink()
    # Shell prefix, external Solid / Static skin, exposed PDRD skin.
    # The order maps every welded node into a single solver row.
    sr=topology.shell_surface_rows
    face=np.r_[plan.surface,plan.rigid_skin]
    sh=np.unique(topology.shell_faces)
    srvert=np.unique(face)
    rod=np.asarray(rod_edges,dtype=np.int64).reshape(-1,2)
    rod_only=np.setdiff1d(np.unique(rod),srvert)
    order=np.r_[rod_only,sh,np.setdiff1d(srvert,sh),np.setdiff1d(np.arange(len(vertices)),np.union1d(srvert,rod_only))]

    rev=np.argsort(order)
    n=len(vertices)
    for name,arr,dt in [
        ('vert',np.asarray(vertices)[order],'<f8'),('tri',rev[face],'<u8'),
        ('tet',rev[topology.elastic_tets],'<u8'),('vel',(np.zeros((n,3)) if initial_velocity is None else np.asarray(initial_velocity)[order]),'<f4'),
        ('color',np.zeros((n,3)),'<f4'),('object_vert',np.zeros(n),'<u4'),('vert_dmap',np.zeros(n),'<u4')]:
        np.asarray(arr,dtype=dt).tofile(b/(name+'.bin'))
    write_rigid(b,plan,rev)
    if len(rod):
        np.asarray(rev[rod],'<u8').tofile(b/'rod.bin')
    else:
        (b/'rod.bin').unlink(missing_ok=True)
    for i,(ids,timing,targets,transition,pull) in enumerate(blocks):
        np.asarray(rev[ids],'<u8').tofile(b/f'pin-ind-{i}.bin')
        for j,d in enumerate(targets): np.asarray(d,'<f8').tofile(b/f'pin-{i}-op-{j}.bin')
    per_element = dict(element_params or {})
    for p in (b/'param').glob('*.bin'):
        prefix=p.name.split('-')[0]
        if prefix not in ('tri','tet','rod'):continue
        dt='u1' if p.stem.endswith('-model') else '<f4'
        if prefix=='rod' and not len(rod):
            p.unlink()
            continue
        base=np.fromfile(p,dt)[0]
        a=np.full({'tri':len(face),'tet':len(topology.elastic_tets),'rod':len(rod)}[prefix],base,dtype=dt)
        if p.stem=='rod-young-mod' and rod_young>0: a[:]=rod_young
        if p.stem=='rod-density' and rod_density>0: a[:]=rod_density
        # Explicit PDRD model on the exposed rigid skin. Leave legacy
        # disjoint payloads byte-identical. The native builder adds each
        # incident Shell, Solid and Rod mass once, then PDRD row[15] once.
        if p.stem=='tri-model' and (len(plan.shared) or carrier):
            a[len(plan.surface):]=4
        if p.stem=='tet-young-mod': a[:]=young
        if p.stem=='tet-density' and solid_density is not None: a[:]=solid_density
        if p.stem in ('tri-young-mod','tri-density','tri-bend'):
            a[:len(sr)]={'tri-young-mod':shell_young,'tri-density':shell_density,'tri-bend':shell_bend}[p.stem]
        # The shell prefix follows topology.shell_faces verbatim, unlike
        # the remainder of the collision skin. Never overwrite rigid rows.
        if p.stem in per_element:
            values = np.asarray(per_element.pop(p.stem), dtype=np.float32)
            size = len(sr) if prefix == "tri" else len(a)
            if (values.shape != (size,) or not np.isfinite(values).all() or
                    np.any(values < 0) or
                    (p.stem in {"tet-young-mod", "tri-density", "tri-young-mod"} and np.any(values == 0))):
                raise ValueError(f"材质参数 {p.stem} 数值或单元数量无效")
            if p.stem in {"tet-density", "rod-young-mod", "rod-density"}:
                values = np.where(values == 0, base, values)
            a[:size] = values
        a.tofile(p)
    if per_element:
        raise ValueError("模板缺少物理材质参数：" + ", ".join(sorted(per_element)))
    if len(sr):
        # The native reader expects one 2D UV per corner for every explicit Shell row.
        uv=[]
        v=np.asarray(vertices)
        for a,c,d in face[:len(sr)]:
            u,w=v[c]-v[a],v[d]-v[a]; l=np.linalg.norm(u)
            uv.append([[0,0],[l,0],[np.dot(w,u)/l,np.linalg.norm(np.cross(u,w))/l]])
        np.asarray(uv,'<f4').tofile(b/'uv.bin')
    # Preserve the original separator before an optional pin section.
    info=(template/'info.toml').read_text().split('[pin-')[0].rstrip('\n')+'\n\n'
    nblocks=len(blocks)
    extra=""
    if carrier:
        info=info.replace('[count]',f'[count]\nmixed_static_anchor_count = {len(carrier.ids)}')
        extra=carrier.write(b,x,rev,nblocks)
        nblocks+=int(bool(extra))
    for t in transforms:
        soft = np.isin(t.ids, soft_ids) if soft_pull else np.zeros(len(t.ids), dtype=bool)
        for mask, pull in ((~soft, 0.0), (soft, soft_pull)):
            if mask.any():
                extra += write_transform_pin(b, x, rev, nblocks, t.ids[mask], t, np.eye(3), pull)
                nblocks += 1
    for k,val in {'vert':n,'tri':len(face),'tet':len(topology.elastic_tets),'pin_block':nblocks,'rod':len(rod),'rod_count':len(rod),'rod_vert_end':len(rod_only),'shell_vert_start':len(rod_only),'shell_vert_end':len(rod_only)+len(sh),'shell_count':len(sr)}.items():
        info=re.sub(rf'(?m)^{k} = .*',f'{k} = {val}',info)
    for i,(ids,timing,targets,transition,pull) in enumerate(blocks):
        info+=f'\n[pin-{i}]\npin = {len(ids)}\noperation_count = {len(timing)}\npull = {float(pull)}\n'
        for j,(a,c) in enumerate(timing):
            info+=f'\n[pin-{i}-op-{j}]\ntype = "move_to"\nt_start = {float(a):.12f}\nt_end = {float(c):.12f}\ntransition = "{transition}"\n'
    (dest/'info.toml').write_text(info+extra)
    return order

def apply_scene_timing(dest, fps, frames, gravity):
    p=Path(dest)/'param.toml'
    if not np.isfinite(fps) or fps<=0 or frames<1 or frames>=400:
        raise ValueError("帧率必须为正，预览范围须为 2 至 400 帧")
    s=p.read_text()
    for k,v in {"fps":str(int(round(fps))),"frames":str(int(frames)),"gravity":str([float(x) for x in gravity])}.items():
        s=re.sub(rf"(?m)^{k} = .*", f"{k} = {v}",s)
    p.write_text(s)
