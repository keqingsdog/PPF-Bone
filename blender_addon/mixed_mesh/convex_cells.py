"""Conforming meshing of explicitly drawn, convex material cells.

An interface triangle belongs to both neighboring cells, with opposite
orientations. All boundary vertices are retained. No inferred interface.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class CellMesh:
    vertices: np.ndarray
    tetrahedra: np.ndarray
    static_cell_mask: np.ndarray
    visible_faces: np.ndarray
    region_ids: np.ndarray = None


def _closed_convex(points, faces, tol):
    edges = np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1)
    unique, counts = np.unique(edges,axis=0,return_counts=True)
    if np.any(counts!=2):
        raise ValueError("每个区域必须由闭合面围成，接口也必须封闭")
    pos=points[faces]
    norm=np.cross(pos[:,1]-pos[:,0],pos[:,2]-pos[:,0])
    lens=np.linalg.norm(norm,axis=1)
    if np.any(lens<=tol**2):
        raise ValueError("分区边界有退化三角形")
    if np.any(np.linalg.norm(points[unique[:,1]]-points[unique[:,0]],axis=1)<=tol):
        raise ValueError("分区边界包含过短或重叠的边")
    norm/=lens[:,None]
    ids=np.unique(faces)
    v=points[ids]
    center=v.mean(axis=0)
    signed=np.einsum("ij,ij->i",center-pos[:,0],norm)
    if np.min(np.abs(signed))<=tol:
        raise ValueError("分区没有有效体积，或中心落在边界上")
    reverse=signed>0
    norm[reverse]*=-1
    if np.any(norm@v.T-(norm*pos[:,0]).sum(axis=1)[:,None]>tol):
        raise ValueError("该区域不是凸体。先用共用接口把它分成若干凸区")
    directed=faces.copy()
    directed[reverse,1:3]=directed[reverse,1:3][:,::-1]
    oe=np.concatenate([directed[:,[0,1]],directed[:,[1,2]],directed[:,[2,0]]])
    if len(np.unique(oe,axis=0))!=len(oe):
        raise ValueError("分区边界的相邻三角形方向无法一致")
    edge_vectors=points[unique[:,1]]-points[unique[:,0]]
    edge_vectors/=np.linalg.norm(edge_vectors,axis=1)[:,None]
    return directed,center,v,norm,edge_vectors


def _separated(a,b,tol):
    _,_,va,na,ea=a
    _,_,vb,nb,eb=b
    def interval(axes):
        aa=va@axes.T; bb=vb@axes.T
        return np.any((aa.max(axis=0)<=bb.min(axis=0)+tol)|(bb.max(axis=0)<=aa.min(axis=0)+tol))
    if interval(np.r_[na,nb]):
        return True
    # A convex-polytope separating axis is a face normal or edge cross.
    # Stream tested axes so the temporary arrays don't grow quadratically.
    for e in ea:
        axes=np.cross(e,eb)
        lens=np.linalg.norm(axes,axis=1)
        ok=lens>1e-10
        if np.any(ok) and interval(axes[ok]/lens[ok,None]):
            return True
    return False


def mesh_convex_cells(vertices, faces, owners):
    x=np.asarray(vertices,dtype=float)
    f=np.asarray(faces)
    o=np.asarray(owners)
    if (x.ndim!=2 or x.shape[1]!=3 or not len(x) or not np.isfinite(x).all()
        or f.ndim!=2 or f.shape[1]!=3 or f.dtype.kind not in "iu" or not len(f)
        or f.min()<0 or f.max()>=len(x) or o.shape!=(len(f),2)
        or o.dtype.kind not in "iu"):
        raise ValueError("分区面或区域编号无效")
    if np.any((o[:,0]==o[:,1])&(o[:,0]!=0)):
        raise ValueError("接口两侧不能是同一个区域")
    if len(np.unique(np.sort(f,axis=1),axis=0))!=len(f):
        raise ValueError("共用接口只画一层三角面，不要重叠画两层")
    used=o!=0
    boundary=used.sum(axis=1)!=2
    regions=np.unique(o[used])
    if len(regions)>64:
        raise ValueError("最多支持 64 个凸分区")
    tol=max(float(np.ptp(x,axis=0).max())*1e-9,1e-13)
    if len(np.unique(x,axis=0))!=len(x):
        raise ValueError("接口必须焊接共用顶点，不能保留重合的分裂顶点")
    if not len(regions):
        return CellMesh(x, np.empty((0,4),dtype=np.int64), np.empty(0,dtype=bool), f)
    # Check every shared triangle once, with opposite sides after orientation.
    # This rejects a triangle designated as an interface but sewn to two cells
    # on the same side.
    shared={}
    boxes={}
    t=[]; labels=[]; owner_ids=[]; v=list(x)
    for r in regions:
        faces_r=f[(o==r).any(axis=1)]
        if len(faces_r)>2048:
            raise ValueError("单个凸区不能超过 2048 个三角面")
        item=_closed_convex(x,faces_r,tol)
        for prior in boxes.values():
            if not _separated(prior,item,tol):
                raise ValueError("两个分区的体积重叠；检查接口和编号")
        boxes[r]=item
        face,center,*_=item
        for ix in face:
            key=tuple(sorted(ix))
            n=np.cross(x[ix[1]]-x[ix[0]],x[ix[2]]-x[ix[0]])
            if key in shared and np.dot(shared[key],n)>=0:
                raise ValueError("共用接口两侧必须分别属于不同方向的实体")
            shared[key]=n
        t.extend(np.column_stack((np.full(len(face),len(v),dtype=np.int64),face)))
        labels.extend([r<0]*len(face))
        owner_ids.extend([r]*len(face))
        v.append(center)
    # Unassigned faces are left visible; mark them Shell in the caller.
    return CellMesh(np.array(v),np.array(t),np.array(labels),f[boundary],np.asarray(owner_ids,dtype=np.int32))
