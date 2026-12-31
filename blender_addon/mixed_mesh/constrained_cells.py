"""Boundary-preserving tetrahedralization of explicitly authored regions."""
from collections import Counter, defaultdict
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import numpy as np
from .convex_cells import CellMesh


def _tet_boundary(tets):
    c=Counter(tuple(sorted(t[i] for i in ids))
             for t in tets for ids in ((0,1,2),(0,1,3),(0,2,3),(1,2,3)))
    if any(n>2 for n in c.values()):
        raise ValueError("生成的体网格包含非流形接口")
    return {key for key,n in c.items() if n==1}


def _orient(v,f,o,regions):
    orient={}
    volumes={}
    origin=v.mean(axis=0)
    for r in regions:
        rows=np.flatnonzero((o==r).any(1))
        edges=defaultdict(list)
        for j in rows:
            a,b,c=map(int,f[j])
            for x,y in [(a,b),(b,c),(c,a)]:
                edges[tuple(sorted((x,y)))].append((j,1 if x<y else -1))
        if any(len(a)!=2 for a in edges.values()):
            raise ValueError("每个实体区域必须有闭合的边界")
        adj=defaultdict(list)
        for (a,x),(b,y) in edges.values():
            adj[a].append((b,-x*y)); adj[b].append((a,-x*y))
        signs={rows[0]:1}
        stack=[rows[0]]
        while stack:
            a=stack.pop()
            for b,s in adj[a]:
                s*=signs[a]
                if b in signs:
                    if signs[b]!=s:raise ValueError("实体区域的边界不能统一定向")
                else:
                    signs[b]=s; stack.append(b)
        if len(signs)!=len(rows):
            raise ValueError("一个编号只支持一个连通闭壳；空腔或多岛需分区")
        vol=np.linalg.det(v[f[rows]]-origin)
        value=sum(float(q)*signs[j] for q,j in zip(vol,rows))/6
        if abs(value)<1e-12*float(np.ptp(v,axis=0).max())**3:
            raise ValueError("区域没有有效体积")
        for j in rows:
            s=signs[j]*(1 if value>0 else -1)*(1 if o[j,0]==r else -1)
            if j in orient and orient[j]!=s:
                raise ValueError("共享接口两侧不是相反方向")
            orient[j]=s
        volumes[r]=abs(value)
    f=f.copy()
    for j,s in orient.items():
        if s<0:f[j]=f[j,::-1]
    return f,volumes


def _read_mesh(path):
    output=path.read_text(encoding='utf-8',errors='replace').splitlines()
    n=output.index('$Nodes')
    nodes={}
    for row in output[n+2:n+2+int(output[n+1])]:
        i,x,y,z=row.split()
        nodes[int(i)]=(float(x),float(y),float(z))
    n=output.index('$Elements')
    cells=defaultdict(list)
    for row in output[n+2:n+2+int(output[n+1])]:
        values=list(map(int,row.split()))
        if values[1]==4:
            cells[values[4]].append(values[3+values[2]:])
    return nodes,cells


def mesh_constrained_cells(vertices,faces,owners,library=""):
    v=np.asarray(vertices,dtype=float)
    f=np.asarray(faces)
    o=np.asarray(owners)
    if (v.ndim!=2 or v.shape[1]!=3 or not len(v) or not np.isfinite(v).all() or
        f.ndim!=2 or f.shape[1]!=3 or not len(f) or f.dtype.kind not in "iu" or
        f.min()<0 or f.max()>=len(v) or o.shape!=(len(f),2) or o.dtype.kind not in "iu"):
        raise ValueError("无效的网格、面或区域编号")
    if (len(np.unique(np.sort(f,axis=1),axis=0))!=len(f) or len(np.unique(v,axis=0))!=len(v) or
        np.any((o[:,0]==o[:,1])&(o[:,0]!=0))):
        raise ValueError("共享接口不能复制，顶点必须焊接")
    regions=sorted(set(o.ravel())-{0})
    if len(f)>20000 or len(regions)>64 or not regions:
        raise ValueError("凹区预览支持至多 20000 面、64 区，且至少一个体区")
    oriented,volume=_orient(v,f,o,regions)
    with tempfile.TemporaryDirectory(prefix='ppf_constrained_') as scratch:
        folder=Path(scratch)
        data,out=folder/'input.npz',folder/'mesh.msh'
        # Pure Shell or collision vertices are not part of Gmsh geometry.
        # Only send volume boundary points, with compact deterministic IDs.
        active=np.unique(oriented[(o!=0).any(1)])
        mask=(o!=0).any(1)
        np.savez(data,v=v[active],f=np.searchsorted(active,oriented[mask]),o=o[mask])
        # Blender ships a Python executable below its version directory; plain
        # Python uses sys.executable. Do not load native libraries inside Blender.
        executable=Path(sys.executable)
        if executable.stem.lower().startswith('blender'):
            import bpy
            bindir=Path(bpy.utils.resource_path('LOCAL'))/'python/bin'
            executable=next((p for p in sorted(bindir.glob('python*'))
                             if p.name in (f'python{sys.version_info.major}.{sys.version_info.minor}', 'python.exe')),None)
            if executable is None:
                # System-packaged Blender may use the system interpreter.
                import shutil
                executable=shutil.which(f'python{sys.version_info.major}.{sys.version_info.minor}')
        if not executable:
            raise ValueError("找不到可运行网格工具的 Python")
        args=[str(executable),str(Path(__file__).with_name('gmsh_worker.py')),str(data),str(out)]
        if library:args.append(str(library))
        try:
            env=os.environ.copy()
            env['PYTHONPATH']=str(Path(np.__file__).resolve().parent.parent)
            r=subprocess.run(
                args,capture_output=True,text=True,
                encoding='utf-8',errors='replace',
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
                timeout=120,env=env,
            )
            if r.returncode or not out.is_file():
                msg=(r.stderr or r.stdout).strip().splitlines()
                raise ValueError("凹区网格生成失败："+(msg[-1][:300] if msg else "Gmsh 无输出"))
            nodes,cells=_read_mesh(out)
        except (IndexError,KeyError) as e:
            raise ValueError("Gmsh 输出格式不完整") from e
        except subprocess.TimeoutExpired as e:
            raise ValueError("凹区生成超过 120 秒，未修改原网格") from e
    if set(cells)!=set(range(1,len(regions)+1)):
        raise ValueError("Gmsh 输出缺少区域或分区编号不一致")
    all_tets=[]; static=[]; owner_ids=[]; points=v.tolist()
    node_map={i+1:int(k) for i,k in enumerate(active)}
    for j,tets in cells.items():
        for node in set(np.asarray(tets).ravel()):
            if node in node_map:
                if node<=len(active) and (node not in nodes or not np.allclose(nodes[node],v[node_map[node]],atol=1e-10,rtol=0)):
                    raise ValueError("Gmsh 改动了原表面点，拒绝输出")
            else:
                node_map[node]=len(points)
                points.append(nodes[node])
        a=np.array([[node_map[k] for k in t] for t in tets])
        region=regions[j-1]
        input_boundary={tuple(sorted(t)) for t in f[(o==region).any(1)]}
        if _tet_boundary(a)!=input_boundary:
            raise ValueError("Gmsh 改动了外表面或共用接缝，拒绝输出")
        p=np.asarray(points)[a]
        det=np.abs(np.linalg.det(p[:,1:]-p[:,:1]))
        if not np.isfinite(det).all() or not np.isclose(det.sum()/6,volume[region],rtol=1e-7,atol=0):
            raise ValueError("体网格与指定区域的体积不符")
        all_tets.extend(a)
        static.extend([region<0]*len(a))
        owner_ids.extend([region]*len(a))
    return CellMesh(np.asarray(points),np.asarray(all_tets),np.asarray(static),f[(o!=0).sum(1)!=2],np.asarray(owner_ids,dtype=np.int32))
