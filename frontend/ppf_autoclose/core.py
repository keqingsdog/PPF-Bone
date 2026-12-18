"""CPU-only deterministic preprocessing; independent of Blender and PPF internals."""
from dataclasses import dataclass,asdict,field
from collections import defaultdict
from itertools import permutations
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import Delaunay, QhullError
from collections import deque
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Polygon
import trimesh
from .geometry import (GeometryError,EPS,area2,audit_surface,manifold,projection,orient_tets,det_tets,validate_tets)

@dataclass(frozen=True)
class Config:
    mode:str='auto' # auto / cap / thickness / flat_bottom / voxel
    thickness:float|None=None # world-space units, None = 8% per component span
    voxel_resolution:int=24
    voxel_radius_cells:int=2
    voxel_fill:bool=True
    min_quality:float=1e-4
    max_cells:int=180_000
    max_tets:int=650_000
    max_samples:int=2_000_000
    max_audit_pairs:int=3_000_000
    component_policy:str='separate' # separate / union (explicitly allow merging)
    allow_proxy:bool=True
    allow_invalid_collision_source:bool=False # diagnostic build only; never marks it ready
    max_source_faces:int=100_000
    collision_repair:str="auto"
    repair_max_area_loss:float=0.10
    repair_max_passes:int=3
    direction_policy:str="auto" # auto / normal / geometry
    parent_policy:str="auto" # auto / require / ignore
    max_parent_work:int=30_000_000
    native_rest_translation:tuple|None=None
    require_native_rest:bool=False
    native_rest_scaling:float=1.
    def check(self):
        if self.direction_policy not in ("auto","normal","geometry") or self.parent_policy not in ("auto","require","ignore") or self.max_parent_work<=0:raise ValueError("invalid direction/parent settings")
        if self.collision_repair not in ('auto','strict','wrap') or not 0<=self.repair_max_area_loss<1 or not 0<=self.repair_max_passes<=20:raise ValueError('invalid collision repair settings')
        if self.mode not in ('auto','cap','thickness','flat_bottom','voxel'):raise ValueError('invalid mode')
        if self.component_policy not in ('separate','union'):raise ValueError('invalid component policy')
        if self.thickness is not None and (not np.isfinite(self.thickness) or self.thickness<=0):raise ValueError('thickness must be positive')
        if not 8<=self.voxel_resolution<=100 or not 1<=self.voxel_radius_cells<=8:raise ValueError('voxel settings outside supported bounds')
        if not 0<self.min_quality<=1 or min(self.max_cells,self.max_tets,self.max_samples,self.max_audit_pairs,self.max_source_faces)<=0:raise ValueError('invalid limits')

class BuildError(RuntimeError):
    def __init__(self,message,trace=None):super().__init__(message);self.trace=trace or []

@dataclass
class Result:
    vertices:np.ndarray
    tets:np.ndarray
    boundary_faces:np.ndarray
    boundary_is_original:np.ndarray
    boundary_source_face_index:np.ndarray # -1 = generated, else index into source_faces
    boundary_collision_enabled:np.ndarray
    source_vertices:np.ndarray
    source_faces:np.ndarray
    source_collision_enabled:np.ndarray
    source_collision_requested:np.ndarray
    map_indices:np.ndarray
    map_weights:np.ndarray
    source_vertex_ids:np.ndarray
    source_face_ids:np.ndarray
    metadata:dict=field(default_factory=dict)
    collision_vertices:np.ndarray|None=None
    collision_faces:np.ndarray|None=None
    collision_enabled:np.ndarray|None=None
    collision_source_vertex_index:np.ndarray|None=None
    collision_source_face_index:np.ndarray|None=None
    collision_map_indices:np.ndarray|None=None
    collision_map_weights:np.ndarray|None=None
    def collision_matrix(self):
        from .collision import matrix
        if self.collision_map_indices is None:raise ValueError('missing v2 collision data; rebuild')
        return matrix(self.collision_map_indices,self.collision_map_weights,len(self.vertices))
    def collision_gather(self,x):
        x=np.asarray(x,float)
        if x.shape!=self.vertices.shape or not np.isfinite(x).all():raise ValueError('invalid solver coordinates')
        return self.collision_matrix()@x
    def collision_scatter(self,f):
        f=np.asarray(f,float)
        if f.shape!=self.collision_vertices.shape or not np.isfinite(f).all():raise ValueError('invalid collision forces')
        return self.collision_matrix().T@f
    def collision_jacobian(self):
        from scipy.sparse import kron,eye
        return kron(self.collision_matrix(),eye(3),format='csr')
    def collision_hessian(self,h):
        from scipy.sparse import csr_matrix
        p=self.collision_jacobian();h=csr_matrix(h)
        if h.shape!=(p.shape[0],p.shape[0]) or not np.isfinite(h.data).all():raise ValueError('invalid contact Hessian')
        return (p.T@h@p).tocsr()
    def check_endpoint(self,x,min_j=1e-6,max_pairs=3_000_000):
        """Optional endpoint audit, NOT continuous collision detection."""
        local=self.deformation_check(x,min_j)
        if not local['accepted_local']:return dict(local,accepted=False,endpoint_only=True,error='local inversion')
        scale=self.metadata['normalization_scale'];x=np.asarray(x,float);y=self.collision_gather(x)
        try:
            audit_surface((x-x.min(0))/scale,self.boundary_faces,True,max_pairs=max_pairs)
            if len(y):audit_surface((y-y.min(0))/scale,self.collision_faces,False,max_pairs=max_pairs)
        except GeometryError as exc:return dict(local,accepted=False,endpoint_only=True,error=str(exc))
        return dict(local,accepted=True,endpoint_only=True,boundary_and_collision_endpoint_checked=True)
    def check_linear_step(self,x0,x1,min_j=1e-6,max_depth=12):
        """Conservative float64 Bernstein certificate for positive J along a linear step.
        Local inversion guard, not CCD or global injectivity.
        """
        from .collision import linear_j_certificate
        return linear_j_certificate(self.vertices,self.tets,x0,x1,min_j,max_depth)
    def gather(self,x):
        x=np.asarray(x,dtype=float)
        if x.shape!=self.vertices.shape or not np.isfinite(x).all():raise ValueError('invalid solver coordinates')
        return np.einsum('ij,ijk->ik',self.map_weights,x[self.map_indices])
    def scatter_forces(self,f):
        f=np.asarray(f,dtype=float)
        if f.shape!=self.source_vertices.shape or not np.isfinite(f).all():raise ValueError('invalid source forces')
        out=np.zeros_like(self.vertices);np.add.at(out,self.map_indices.ravel(),(self.map_weights[:,:,None]*f[:,None,:]).reshape(-1,3));return out
    def feature_masks(self, surface="source"):
        """Active vertices/edges are the union of enabled incident faces.
        Keeps real seam features active when a generated neighboring face is disabled.
        Full pair exclusions (self/external/material policy) remain solver-side.
        """
        if surface=="source":f,mask,n=self.source_faces,self.source_collision_enabled,len(self.source_vertices)
        elif surface=="boundary":f,mask,n=self.boundary_faces,self.boundary_collision_enabled,len(self.vertices)
        elif surface=="collision":
            from .collision import features
            return features(self.collision_faces,self.collision_enabled,len(self.collision_vertices))
        else:raise ValueError("surface must be source, boundary or collision")
        e=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1);edges,inv=np.unique(e,axis=0,return_inverse=True);em=np.zeros(len(edges),bool);np.logical_or.at(em,inv.ravel(),np.tile(mask,3));vm=np.zeros(n,bool);vm[f[mask].ravel()]=True
        return {"edges":edges,"edge_enabled":em,"vertex_enabled":vm,"face_enabled":mask.copy()}
    def embedding_matrix(self):
        n=len(self.source_vertices);return coo_matrix((self.map_weights.ravel(),(np.repeat(np.arange(n),4),self.map_indices.ravel())),shape=(n,len(self.vertices))).tocsr()
    def deformation_check(self,x,min_j=1e-6):
        x=np.asarray(x,dtype=float)
        if x.shape!=self.vertices.shape or not np.isfinite(x).all():raise ValueError('invalid solver coordinates')
        # Per-component normalization is used at construction; ratios are dimensionless.
        rest=self.vertices[self.tets];now=x[self.tets];dr=rest[:,1:]-rest[:,:1];dn=now[:,1:]-now[:,:1];scale=np.max(abs(dr),axis=(1,2))
        dr/=scale[:,None,None];dn/=scale[:,None,None];j=np.einsum('ij,ij->i',dn[:,0],np.cross(dn[:,1],dn[:,2]))/np.einsum('ij,ij->i',dr[:,0],np.cross(dr[:,1],dr[:,2]))
        return {'accepted_local':bool(np.all(np.isfinite(j)) and np.all(j>min_j)), 'min_J':float(np.min(j)), 'inverted_or_degenerate':int(np.sum(~np.isfinite(j)|(j<=0))), 'below_threshold':int(np.sum(~np.isfinite(j)|(j<=min_j))), 'global_injectivity_checked':False}
    def save(self,path):
        import json
        np.savez_compressed(path,**{k:v for k,v in vars(self).items() if k!='metadata' and v is not None},metadata_json=np.asarray(json.dumps(self.metadata,ensure_ascii=False,allow_nan=False)))
    @classmethod
    def load(cls,path):
        import json
        with np.load(path,allow_pickle=False) as d:return cls(**{k:d[k] for k in d.files if k!='metadata_json'},metadata=json.loads(str(d['metadata_json'])))

# All generators return normalized positions, positive tets, original->tet interpolation.
def direct_map(n):
    return np.repeat(np.arange(n)[:,None],4,axis=1),np.tile([1.,0,0,0],(n,1))

def oriented(v,f):
    m=trimesh.Trimesh(vertices=v.copy(),faces=f.copy(),process=False);trimesh.repair.fix_winding(m)
    if not m.is_winding_consistent:raise GeometryError('surface cannot be consistently oriented')
    return np.asarray(m.faces).copy()

def boundary_loops(f):
    rim=manifold(f,False);adj=defaultdict(list)
    for a,b in rim:adj[int(a)].append(int(b));adj[int(b)].append(int(a))
    if any(len(x)!=2 for x in adj.values()):raise GeometryError('branched open rim')
    todo=set(adj);out=[]
    while todo:
        s=min(todo);cur=s;prev=-1;l=[]
        while True:
            l.append(cur);nxt=next(x for x in sorted(adj[cur]) if x!=prev)
            if nxt==s:break
            if nxt in l:raise GeometryError('non-simple rim')
            prev,cur=cur,nxt
        todo.difference_update(l);out.append(l)
    return out

def earclip(p):
    def cross(a,b):return float(a[0]*b[1]-a[1]*b[0])
    poly=Polygon(p)
    if not poly.is_valid or poly.area<1e-13:raise GeometryError('rim projection not simple')
    ids=list(range(len(p)));s=np.sign(sum(cross(p[i],p[(i+1)%len(p)]) for i in ids));out=[]
    while len(ids)>3:
        for k,b in enumerate(ids):
            a,c=ids[k-1],ids[(k+1)%len(ids)];x,y,z=p[[a,b,c]]
            if s*cross(y-x,z-y)<=1e-14:continue
            if any(min(s*cross(y-x,p[j]-x),s*cross(z-y,p[j]-y),s*cross(x-z,p[j]-z))>=-1e-13 for j in ids if j not in (a,b,c)):continue
            out.append((a,b,c));ids.pop(k);break
        else:raise GeometryError('ear triangulation failed')
    out.append(tuple(ids));return np.asarray(out,dtype=int)

def _cap_reuses_original(source,cap):
    source_keys={tuple(row) for row in np.sort(source,axis=1)}
    if any(tuple(row) in source_keys for row in np.sort(cap,axis=1)):
        return True
    counts=defaultdict(int)
    for f in source:
        for a,b in zip(f,np.roll(f,-1)):
            counts[tuple(sorted((a,b)))]+=1
    return any(counts[tuple(sorted((a,b)))]>1 for f in cap for a,b in zip(f,np.roll(f,-1)))


def _constrained_cap_ears(uv, ids, source_faces, fp):
    """Triangulate one simple projected rim without reusing original internal edges.

    The original greedy earclip can pick a valid projected ear whose triangle
    is *already part of the source*. Even a different triangle using an
    original non-rim edge makes incidence > 2. Reuse immutable rim vertices;
    a full certified closed boundary and positive cells are still required
    downstream. Limit DP work to unambiguous, compact rings.
    """
    from shapely.geometry import LineString
    m=len(ids)
    if m>192:
        raise GeometryError('safe alternate cap exceeds 192 rim vertices')
    poly=Polygon(uv)
    if not poly.is_valid or poly.area<1e-13:
        raise GeometryError('rim projection not simple')
    source={tuple(sorted(map(int,f))) for f in source_faces}
    original_edges={tuple(sorted((int(f[0]),int(f[1])))) for f in source_faces}
    original_edges.update(tuple(sorted((int(f[1]),int(f[2])))) for f in source_faces)
    original_edges.update(tuple(sorted((int(f[2]),int(f[0])))) for f in source_faces)
    allowed=np.zeros((m,m),dtype=bool)
    length=np.linalg.norm(fp[:,None,:]-fp[None,:,:],axis=2)
    for i in range(m):
        for j in range(i+1,m):
            if j==i+1 or (i==0 and j==m-1):
                allowed[i,j]=True
                continue
            if tuple(sorted((int(ids[i]),int(ids[j])))) in original_edges:
                continue
            seg=uv[j]-uv[i]; delta=uv-uv[i]; L=np.linalg.norm(seg)
            if L<=1e-11:
                continue
            param=delta@seg/(L*L)
            on_line=np.abs(seg[0]*delta[:,1]-seg[1]*delta[:,0])<=1e-11*L
            if np.any(on_line&(param>1e-10)&(param<1.-1e-10)):
                continue
            if poly.covers(LineString(uv[[i,j]])):
                allowed[i,j]=True
    sign=1 if poly.exterior.is_ccw else -1
    best=np.full((m,m),np.inf);split=np.full((m,m),-1,dtype=np.int32)
    best[np.arange(m-1),np.arange(1,m)]=0.
    for width in range(2,m):
        for i in range(m-width):
            j=i+width
            if not allowed[i,j]:
                continue
            for k in range(i+1,j):
                if not np.isfinite(best[i,k]+best[k,j]):
                    continue
                a,b=uv[k]-uv[i],uv[j]-uv[i]
                area=sign*(a[0]*b[1]-a[1]*b[0])
                if area<=1e-13 or tuple(sorted((int(ids[i]),int(ids[k]),int(ids[j])))) in source:
                    continue
                # Prefer short 3D diagonals and avoid extreme projected slivers.
                # Valid diagonals and consistently oriented triangles partition
                # the simple polygon; final 3D surface audit is independent.
                v=best[i,k]+best[k,j]+(length[i,k]+length[k,j]+length[i,j])**2/(area+1e-9)
                if v<best[i,j]:
                    best[i,j],split[i,j]=v,k
    out=[];todo=[(0,m-1)]
    while todo:
        i,j=todo.pop()
        if j==i+1:
            continue
        k=int(split[i,j])
        if k<0:
            raise GeometryError('cannot cap rim without reusing original internal edges')
        out.append([i,k,j]);todo.extend([(k,j),(i,k)])
    return np.asarray(out,dtype=int)


def cap_surface(v,f,curved,avoid_source=False):
    f=oriented(v,f);loops=boundary_loops(f)
    if not loops:raise GeometryError('no open rim')
    ff=f.tolist()
    for loop in loops:
        ids=np.asarray(loop);p=v[ids];q=p-p.mean(0);_,_,vh=np.linalg.svd(q,full_matrices=False);uv=q@vh[:2].T
        if not curved and np.max(abs(q@vh[-1]))>0.015*max(np.ptp(p,axis=0)):raise GeometryError('nonplanar rim')
        tri=_constrained_cap_ears(uv,ids,f,p) if avoid_source else earclip(uv)
        ff.extend(ids[tri].tolist())
    return v.copy(),oriented(v,np.asarray(ff,dtype=int))



def star(v,f,cfg):
    # A valid embedded, closed, consistently oriented surface plus strict kernel
    # permits a non-overlapping radial tetrahedral fan.
    audit_surface(v,f,True,max_pairs=cfg.max_audit_pairs)
    f=oriented(v,f);x=v[f];s=np.einsum('ij,ij->i',x[:,0],np.cross(x[:,1],x[:,2])).sum()/6
    if abs(s)<1e-12:raise GeometryError('near-zero enclosed volume')
    if s<0:f=f[:,::-1];x=v[f]
    n=np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]);n/=np.linalg.norm(n,axis=1)[:,None];rhs=np.einsum('ij,ij->i',n,x[:,0]);center=v.mean(0)
    if np.min(rhs-n@center)<=1e-6:
        opt=linprog([0,0,0,-1],A_ub=np.column_stack((n,np.ones(len(n)))),b_ub=rhs,bounds=[(None,None)]*3+[(0,None)],method='highs')
        if not opt.success or opt.x[3]<=1e-7:raise GeometryError('no strict star kernel; use volumetric fallback')
        center=opt.x[:3]
    vv=np.vstack([v,center]);tt=orient_tets(vv,np.column_stack([np.full(len(f),len(v)),f]));return vv,tt

def delaunay_exact_boundary(v,f,cfg):
    """Unconstrained Delaunay accepted only when it actually contains EVERY
    original boundary triangle and parity-selected tetrahedra recover exactly
    that boundary. No approximate remesh is passed off as exact-boundary FEM.
    """
    audit_surface(v,f,True,max_pairs=cfg.max_audit_pairs)
    try:d=Delaunay(v,qhull_options='Qbb Qc Qz Q12')
    except QhullError as exc:raise GeometryError('Delaunay failed or degenerate') from exc
    if len(d.simplices)>cfg.max_tets:raise GeometryError('Delaunay tet budget exceeded')
    t=np.asarray(d.simplices,dtype=np.int64);keys={tuple(q) for q in np.sort(f,axis=1)}
    face_idx=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])
    ft=np.sort(t[:,face_idx],axis=2);marked=np.zeros((len(t),4),bool);found=set()
    for i in range(len(t)):
        for j in range(4):
            k=tuple(ft[i,j]);marked[i,j]=k in keys
            if marked[i,j]:found.add(k)
    if found!=keys:raise GeometryError('Delaunay does not preserve every boundary face')
    # Treat infinity as parity 0. Crossing a marked boundary toggles parity.
    parity=np.full(len(t),-1,np.int8);queue=deque()
    for i,j in zip(*np.nonzero(d.neighbors<0)):
        val=int(marked[i,j]);old=parity[i]
        if old>=0 and old!=val:raise GeometryError('inconsistent hull boundary parity')
        if old<0:parity[i]=val;queue.append(int(i))
    while queue:
        i=queue.popleft()
        for j,k in enumerate(d.neighbors[i]):
            if k<0:continue
            val=int(parity[i])^int(marked[i,j])
            if parity[k]>=0:
                if parity[k]!=val:raise GeometryError('inconsistent Delaunay boundary parity')
            else:parity[k]=val;queue.append(int(k))
    if np.any(parity<0):raise GeometryError('unclassified Delaunay tetrahedra')
    tt=orient_tets(v,t[parity==1]);b,_=validate_tets(v,tt,cfg.min_quality)
    if {tuple(q) for q in np.sort(b,axis=1)}!=keys:raise GeometryError('Delaunay boundary not identical to source')
    return v.copy(),tt

# Same f32 edge matrix and native rest-shape gate as PPF builder. LAPACK
# sees the f32-rounded entries as f64; 2% candidate margin covers small
# differences in SVD implementations, not a change to the solver threshold.
NATIVE_REST_FLOOR=float(np.sqrt(np.finfo(np.float32).eps))
CANDIDATE_REST_FLOOR=1.02*NATIVE_REST_FLOOR


def native_rest_ratios(vertices,tets,translation=None,*,scaling=1.,shrink=1.):
    x=np.asarray(vertices,dtype=np.float64)
    if translation is not None:x=x+np.asarray(translation,dtype=np.float64)
    # The driver multiplies the serialized f64 point by its f32 setting
    # (promoted to f64) before loading into a f32 rest vertex buffer.
    scale=float(np.float32(scaling))
    if not np.isfinite(scale) or scale<=0:
        raise GeometryError('native rest world scaling must be finite and positive')
    x=np.asarray(x*scale,dtype=np.float32)
    shrink32=np.asarray(shrink,dtype=np.float32)
    if shrink32.ndim==1 and shrink32.shape!=(len(tets),):
        raise GeometryError('native rest shrink count does not match tetrahedra')
    if shrink32.ndim not in (0,1) or not np.isfinite(shrink32).all() or np.any(shrink32<=0):
        raise GeometryError('native rest shrink must be finite and positive')
    out=np.zeros(len(tets),dtype=np.float64)
    # Bound temporary materialization for large original selections.
    for start in range(0,len(tets),8192):
        q=x[tets[start:start+8192]]
        sr=shrink32 if shrink32.ndim==0 else shrink32[start:start+len(q),None,None]
        e=sr*(q[:,1:]-q[:,:1])
        finite=np.isfinite(e).all(axis=(1,2))
        if not finite.any():continue
        vals=np.linalg.svd(e[finite].astype(np.float64),compute_uv=False)
        valid=(vals[:,0]>0)&np.isfinite(vals).all(axis=1)
        out[start:start+len(q)][finite]=np.divide(vals[:,2],vals[:,0],out=np.zeros(len(vals)),where=valid)
    return out


def check_native_rest(vertices,tets,translation=None,*,margin=True,scaling=1.,shrink=1.):
    ratios=native_rest_ratios(vertices,tets,translation,scaling=scaling,shrink=shrink)
    minimum=CANDIDATE_REST_FLOOR if margin else NATIVE_REST_FLOOR
    bad=np.flatnonzero(ratios<minimum)
    if len(bad):
        i=int(bad[np.argmin(ratios[bad])])
        raise GeometryError(f'native rest conditioning: {len(bad)} tetrahedra below {minimum:.8g}; '
            f'worst element {i} ratio {ratios[i]:.8g}, vertices {list(map(int,tets[i]))}')
    return float(ratios.min())


def repair_native_interior(vertices,tets,n_fixed,*,margin=False):
    # Only inside vertices. Keep every incident determinant positive: the
    # opposite triangles are fixed, determinants are affine in the moved
    # point, so each accepted step stays in the same oriented local star.
    q=native_rest_ratios(vertices,tets)
    floor=CANDIDATE_REST_FLOOR if margin else NATIVE_REST_FLOOR
    failures=np.flatnonzero(q<floor)
    if not len(failures) or len(failures)>48:return vertices
    affected=np.unique(tets[failures])
    candidates=affected[affected>=n_fixed]
    if not len(candidates) or len(candidates)>32:return vertices
    v=vertices.copy()
    for _ in range(3):
        changed=False
        for j in candidates:
            local=np.flatnonzero(np.any(tets==j,axis=1))
            t=tets[local]; x=v[j].copy()
            active=q[local]<floor
            if not np.any(active):continue
            other=t[np.where(t!=j)].reshape(-1,3)
            trip=v[other];cross=np.cross(trip[:,1]-trip[:,0],trip[:,2]-trip[:,0])
            normals=cross/np.linalg.norm(cross,axis=1)[:,None]
            height=np.einsum('ij,ij->i',normals,x-trip[:,0])
            inward=normals*np.sign(height)[:,None]
            steps=np.linalg.norm(trip-x,axis=2)
            limit=min(float(np.quantile(steps,.5))*.05,float(steps.min())*.2)
            if not np.isfinite(limit) or limit<=1e-12:continue
            # Maximin linear clearance warm start. It may not improve the
            # actual SVD; therefore every proposed point is rechecked below.
            scale=np.linalg.norm(trip[:,1]-trip[:,0],axis=1)+np.linalg.norm(trip[:,2]-trip[:,0],axis=1)
            near=abs(height)/scale
            opt=linprog([0,0,0,-1],A_ub=np.c_[-inward/scale[:,None],np.ones(len(scale))],
                        b_ub=near,bounds=[(-limit,limit)]*3+[(0.,None)],method='highs')
            goal=np.unique(t[t!=j]);avg=np.mean(v[goal],axis=0)-x
            dirs=[*inward[active],avg]
            if opt.success:dirs.append(opt.x[:3])
            moving=q[local].copy()
            score=lambda a:(-int(np.count_nonzero(a<floor)),float(a.min()),float(np.sum(np.minimum(a,floor))))
            best=score(moving); best_x=x
            for u in dirs:
                mag=np.linalg.norm(u)
                if mag<=1e-12:continue
                trials=(np.array([.001,.003,.01,.03,.10,.30,1.0])*limit)[:,None]*(u/mag)
                for step in trials:
                    v[j]=x+step
                    if np.any(det_tets(v,t)<=1e-15):continue
                    measured=native_rest_ratios(v,t)
                    # Never turn a previous passing cell into a new sliver.
                    if np.any((q[local]>=floor)&(measured<floor)):continue
                    s=score(measured)
                    if s>best:best=s;best_x=v[j].copy();moving=measured
            v[j]=best_x;q[local]=moving
            changed|=bool(np.any(best_x!=x))
        if not changed or q.min()>=floor:break
    return v


def tetgen_exact_boundary(v,f,cfg,constrained_mesher,*,require_rest=False):
    """An injected constrained PLC mesher; no boundary triangle split or move."""
    audit_surface(v,f,True,max_pairs=cfg.max_audit_pairs)
    ff=oriented(v,f)
    x=v[ff]
    expected=abs(float(np.einsum('ij,ij->i',x[:,0],np.cross(x[:,1],x[:,2])).sum()/6.))
    if expected<=1e-12:raise GeometryError('near-zero enclosed volume')
    try:vv,tt=constrained_mesher(v,ff)
    except (ImportError, OSError) as exc:
        raise GeometryError('paired TetGen unavailable: '+str(exc)) from exc
    if (len(vv)<len(v) or vv.shape[1:]!=(3,) or not np.array_equal(vv[:len(v)],v)
        or not np.isfinite(vv).all()):
        raise GeometryError('TetGen changes boundary vertices')
    if (not len(tt) or tt.ndim!=2 or tt.shape[1]!=4 or len(tt)>cfg.max_tets
        or np.any(tt<0) or np.any(tt>=len(vv))):
        raise GeometryError('TetGen invalid or exceeds tet budget')
    tt=orient_tets(vv,tt)
    # Preserve every supplied boundary position and face during repair.
    vv=repair_native_interior(vv,tt,len(v),margin=require_rest)
    boundary,stats=validate_tets(vv,tt,cfg.min_quality)
    if require_rest:check_native_rest(vv,tt)
    if len(boundary)!=len(ff) or {tuple(q) for q in np.sort(boundary,axis=1)}!={tuple(q) for q in np.sort(ff,axis=1)}:
        raise GeometryError('TetGen changes original or cap boundary triangles')
    if not np.isclose(stats['volume_normalized'],expected,rtol=2e-8,atol=0.):
        raise GeometryError('TetGen volume differs from certified capped shell')
    return vv,tt,*direct_map(len(v)),{'cap_mesher':'paired_tetgen_no_boundary_split'}


def height_frame(v,f):
    # Axis-aligned candidates first (Z, X, Y), then PCA normal; choose by
    # projected area distribution; try others if projection certificate fails.
    _,_,vh=np.linalg.svd(v-v.mean(0),full_matrices=False)
    candidates=[np.array([0.,0,1]),np.array([1.,0,0]),np.array([0.,1,0]),vh[-1]]
    tri=v[f];norm=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);norm/=np.linalg.norm(norm,axis=1)[:,None]
    candidates.sort(key=lambda z:-float(np.quantile(abs(norm@z),.1)))
    for z in candidates:
        z=z/np.linalg.norm(z)
        if z[np.argmax(abs(z))]<0:z=-z
        a=np.eye(3)[np.argmin(abs(z))];x=np.cross(a,z);x/=np.linalg.norm(x);y=np.cross(z,x);frame=np.column_stack((x,y,z))
        try:projection(v,f,frame);return frame
        except GeometryError:pass
    raise GeometryError('not an embedded single-valued heightfield in tested directions')

def prism(v,f,frame,thickness,flat):
    p=v@frame;bottom=p.copy();bottom[:,2]=p[:,2].min()-thickness if flat else p[:,2]-thickness
    n=len(v);vv=np.vstack((v,bottom@frame.T));a,b,c=np.sort(f,axis=1).T;A,B,C=a+n,b+n,c+n
    # Consistent diagonal on each shared vertical quad, keyed by original vertex IDs.
    t=np.concatenate([np.column_stack((A,B,C,c)),np.column_stack((A,B,b,c)),np.column_stack((A,a,b,c))]);return vv,orient_tets(vv,t)

def normal_prism(v,f,thick,cfg):
    x=v[f];norm=np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]);vn=np.zeros_like(v)
    for k in range(3):np.add.at(vn,f[:,k],norm)
    l=np.linalg.norm(vn,axis=1)
    if np.any(l<EPS):raise GeometryError('ambiguous vertex normal')
    vn/=l[:,None];n=len(v);vv=np.vstack((v,v-thick*vn));a,b,c=np.sort(f,axis=1).T;A,B,C=a+n,b+n,c+n
    t=np.concatenate([np.column_stack((A,B,C,c)),np.column_stack((A,B,b,c)),np.column_stack((A,a,b,c))])
    sf=np.sort(f,axis=1);z=v[sf];nn=norm/np.linalg.norm(norm,axis=1)[:,None];bot=z-thick*nn[:,None,:]
    ref=np.concatenate([np.stack((bot[:,0],bot[:,1],bot[:,2],z[:,2]),1),np.stack((bot[:,0],bot[:,1],z[:,1],z[:,2]),1),np.stack((bot[:,0],z[:,0],z[:,1],z[:,2]),1)])
    d=np.einsum('ij,ij->i',ref[:,1]-ref[:,0],np.cross(ref[:,2]-ref[:,0],ref[:,3]-ref[:,0]));actual=det_tets(vv,t)
    if np.any(actual*np.sign(d)<=1e-15):raise GeometryError('normal prism folded or degenerate')
    tt=orient_tets(vv,t);bb,_=validate_tets(vv,tt,cfg.min_quality);audit_surface(vv,bb,True,max_pairs=cfg.max_audit_pairs)
    return vv,tt,*direct_map(n),{'normal_prism_thickness_normalized':thick}

PERMS=np.array(list(permutations(range(3))),dtype=int)
OFFSETS=np.array([[0,0,0],[0,0,1],[0,1,0],[0,1,1],[1,0,0],[1,0,1],[1,1,0],[1,1,1]],dtype=int)
BITS=np.array([4,2,1]);PATHS=np.array([[0,BITS[p[0]],BITS[p[0]]+BITS[p[1]],7] for p in PERMS])

def voxel(v,f,cfg,thick):
    h=1./cfg.voxel_resolution;r=max(cfg.voxel_radius_cells,int(np.ceil(thick/(2*h)))) if cfg.thickness is not None else cfg.voxel_radius_cells
    if r>8:raise GeometryError('thickness exceeds voxel radius budget')
    pad=r+5;lo=v.min(0)-h*(pad+.314159);shape=np.ceil((v.max(0)-lo)/h).astype(int)+pad+2
    if int(np.prod(shape))>cfg.max_cells:raise GeometryError('voxel cell budget exceeded')
    seeds=np.zeros(shape,dtype=bool);count=0
    # Conservative sampling: max lattice spacing <= h/2 on each triangle;
    # one-cell Chebyshev dilation covers the entire source triangle, not just vertices.
    for tri in v[f]:
        k=max(1,int(np.ceil(2*max(np.linalg.norm(tri-np.roll(tri,1,axis=0),axis=1))/h)));count+=(k+1)*(k+2)//2
        if count>cfg.max_samples:raise GeometryError('triangle sample budget exceeded')
        i,j=np.triu_indices(k+1);p=tri[0]+(i/k)[:,None]*(tri[1]-tri[0])+((j-i)/k)[:,None]*(tri[2]-tri[0]);idx=np.floor((p-lo)/h).astype(int);seeds[tuple(idx.T)]=True
    cover=ndi.binary_dilation(seeds,structure=np.ones((3,3,3),bool));dist=ndi.distance_transform_edt(~cover)
    errors=[]
    for rr in range(r,min(r+3,10)):
        occ=dist<=max(0,rr-1)
        # Closing/filling intentionally adds volume; default fill may close small gaps.
        if cfg.voxel_fill:
            occ=ndi.binary_closing(occ,structure=np.ones((3,3,3),bool))|cover;occ=ndi.binary_fill_holes(occ)
        if np.any(occ[0]) or np.any(occ[-1]) or np.any(occ[:,0]) or np.any(occ[:,-1]) or np.any(occ[:,:,0]) or np.any(occ[:,:,-1]):errors.append('padding touched');continue
        cells=np.argwhere(occ)
        if len(cells)*6>cfg.max_tets:raise GeometryError('tet budget exceeded')
        corners=cells[:,None,:]+OFFSETS;points,inv=np.unique(corners.reshape(-1,3),axis=0,return_inverse=True);cube=inv.reshape(-1,8);vv=lo+h*points;tt=orient_tets(vv,cube[:,PATHS].reshape(-1,4))
        try:validate_tets(vv,tt,cfg.min_quality)
        except GeometryError as exc:errors.append(str(exc));continue
        table=np.full(shape,-1,dtype=np.int64);table[tuple(cells.T)]=np.arange(len(cells));uv=(v-lo)/h;base=np.floor(uv).astype(int);frac=uv-base;idx=table[tuple(base.T)]
        if np.any(idx<0):raise GeometryError('source point not covered')
        order=np.argsort(-frac,axis=1,kind='stable');a=np.take_along_axis(frac,order,axis=1);p0=BITS[order[:,0]];p1=p0+BITS[order[:,1]];mi=cube[idx[:,None],np.column_stack((np.zeros(len(v),int),p0,p1,np.full(len(v),7,int)))];mw=np.column_stack((1-a[:,0],a[:,0]-a[:,1],a[:,1]-a[:,2],a[:,2]));return vv,tt,mi,mw,{'voxel_size_normalized':h,'voxel_radius_cells_used':rr,'occupied_cells':len(cells),'sample_count':count,'interior_fill':cfg.voxel_fill,'voxel_prior_errors':errors}
    raise GeometryError('voxel manifold repair failed: '+'; '.join(errors))

def components(f):
    # Connectivity by shared vertex, not physical proximity; never auto-weld seams.
    n=int(f.max())+1;rows=f[:,[0,1,2]].ravel();cols=f[:,[1,2,0]].ravel();g=coo_matrix((np.ones(len(rows),dtype=np.int8),(rows,cols)),shape=(n,n)).tocsr();_,labels=connected_components(g,directed=False);lab=labels[f[:,0]]
    return [np.flatnonzero(lab==i) for i in np.unique(lab)]

def _one(v,f,cfg,parent=None,preferred=None,constrained_mesher=None):
    trace=[];span=float(np.ptp(v,axis=0).max());center=v.min(0)+(v.max(0)-v.min(0))/2
    if not np.isfinite(span) or not 1e-90<=span<=1e90:raise BuildError('component extent out of supported numeric range [1e-90,1e90]')
    u=(v-center)/span;thick=cfg.thickness/span if cfg.thickness is not None else .08
    if not np.isfinite(thick) or thick>10:raise BuildError('thickness too large relative to component')
    # Audit original independently of generated solid. Invalid collision source is
    # never silently repaired or advertised as safe.
    source_ok=True;source_audit={};frame=None
    try:
        manifold(f,False)
        if np.any(area2(u,f)<=EPS*EPS) or len(np.unique(np.sort(f,axis=1),axis=0))!=len(f):raise GeometryError('degenerate or duplicate source face')
        try:frame=height_frame(u,f);source_audit={'predicate':'embedded planar projection certificate'}
        except GeometryError:source_audit=audit_surface(u,f,False,max_pairs=cfg.max_audit_pairs)
    except GeometryError as exc:
        source_ok=False;source_audit={'error':str(exc)}
        if not cfg.allow_invalid_collision_source and cfg.collision_repair=='strict':raise BuildError('invalid original collision surface: '+str(exc)) from exc
    from .domain import trusted_winding,side_check
    closed=source_ok and len(manifold(f,False))==0
    hint=preferred if preferred is not None else f
    trust=source_ok and not closed and (parent is not None or (cfg.direction_policy!='geometry' and trusted_winding(u,hint)))
    if cfg.direction_policy=='normal' and not closed and not trust:raise BuildError('normal direction required but source winding is not trustworthy')
    routes=[]
    if cfg.mode in ('auto','cap') and source_ok:
        routes += [('closed_star',lambda:star(u,f,cfg))]
        if len(manifold(f,False))==0:routes += [('closed_delaunay',lambda:delaunay_exact_boundary(u,f,cfg))]
        else:
            legacy_caps={};alternate_caps={}
            def candidate_cap(curved, alternate=False):
                if curved not in legacy_caps:
                    legacy_caps[curved]=cap_surface(u,f,curved)
                if not alternate:return legacy_caps[curved]
                if curved not in alternate_caps:
                    _,surface=legacy_caps[curved]
                    # A legal original ear clip may fail solely because the
                    # volume is not star-shaped. Whether the earliest ear
                    # happens to duplicate a source face must not pick thin
                    # inflation on one numbering and direct volume on another.
                    # Admit this additional case only without a heightfield
                    # certificate and with the exact post-audit kernel failure.
                    topological_conflict=_cap_reuses_original(f,surface[len(f):])
                    tag="nonplanar_cap_star" if curved else "planar_cap_star"
                    genuine_nonstar=frame is None and any(
                        row["route"]==tag and row.get("reason")=="no strict star kernel; use volumetric fallback"
                        for row in trace)
                    if not (topological_conflict or genuine_nonstar):
                        raise GeometryError('original cap has no alternate topology conflict or proven non-star case')
                    alternate_caps[curved]=cap_surface(u,f,curved,True)
                return alternate_caps[curved]
            routes += [('planar_cap_star',lambda:star(*candidate_cap(False),cfg)),
                       ('nonplanar_cap_star',lambda:star(*candidate_cap(True),cfg))]
            extra_delaunay=frame is None or cfg.mode=='cap'
            if extra_delaunay:
                routes += [('planar_cap_delaunay',lambda:delaunay_exact_boundary(*candidate_cap(False),cfg)),
                           ('nonplanar_cap_delaunay',lambda:delaunay_exact_boundary(*candidate_cap(True),cfg))]
            # Retry only a known topology conflict or audited non-star cap, after every existing
            # direct-cap route but before thickening. The normal path for
            # smooth heightfields and already valid caps is unchanged.
            routes += [('planar_cap_alternate_star',lambda:star(*candidate_cap(False,True),cfg)),
                       ('nonplanar_cap_alternate_star',lambda:star(*candidate_cap(True,True),cfg))]
            if extra_delaunay:
                routes += [('planar_cap_alternate_delaunay',lambda:delaunay_exact_boundary(*candidate_cap(False,True),cfg)),
                           ('nonplanar_cap_alternate_delaunay',lambda:delaunay_exact_boundary(*candidate_cap(True,True),cfg))]
            if constrained_mesher is not None:
                # candidate_cap still requires the narrow certified
                # fallback condition. This same cap is tried only once earlier routes fail.
                routes += [('planar_cap_alternate_tetgen',lambda:tetgen_exact_boundary(*candidate_cap(False,True),cfg,constrained_mesher)),
                           ('nonplanar_cap_alternate_tetgen',lambda:tetgen_exact_boundary(*candidate_cap(True,True),cfg,constrained_mesher))]
    if cfg.mode in ('auto','thickness','flat_bottom') and source_ok and frame is not None:
        if trust:
            x=u[hint];normal=np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]);sign=float(np.sum(normal@frame[:,2]))
            if sign<0:frame=frame@np.diag([1.,-1.,-1.])
        if cfg.mode=='flat_bottom':routes += [('heightfield_flat_bottom',lambda:prism(u,f,frame,thick,True))]
        else:
            for factor in ([1.,.5,.25,.125] if parent is not None and cfg.thickness is None else [1.]):
                routes.append(('heightfield_thickness',lambda factor=factor:(*prism(u,f,frame,thick*factor,False),*direct_map(len(u)),{'thickness_normalized_used':thick*factor})))
    if cfg.mode in ('auto','thickness') and trust and (frame is None or parent is not None):
        for factor in ([1.,.5,.25,.125] if cfg.thickness is None else [1.]):
            routes.append(('normal_prism',lambda factor=factor:normal_prism(u,hint,thick*factor,cfg)))
    if cfg.mode in ('auto','voxel') and cfg.allow_proxy and (cfg.direction_policy!='normal' or closed):routes += [('voxel_embedded',lambda:voxel(u,f,cfg,thick))]
    for name,fn in routes:
        try:
            out=fn();vv,tt=out[:2];mi,mw=out[2:4] if len(out)>2 else direct_map(len(u));extra=out[4] if len(out)>4 else {}
            if len(tt)>cfg.max_tets:raise GeometryError('tet budget exceeded')
            b,stats=validate_tets(vv,tt,cfg.min_quality)
            if np.any(mw< -EPS) or not np.allclose(mw.sum(1),1.,atol=EPS,rtol=0):raise GeometryError('invalid embedding weights')
            reconstructed=np.einsum('ij,ijk->ik',mw,vv[mi]);err=float(np.max(np.linalg.norm(reconstructed-u,axis=1)))
            if err>1e-8:raise GeometryError('embedding reconstruction error')
            native=name!='voxel_embedded';src_keys={tuple(x):i for i,x in enumerate(np.sort(f,axis=1))};b_src=np.array([src_keys.get(tuple(x),-1) if native else -1 for x in np.sort(b,axis=1)],dtype=int)
            if native and np.sum(b_src>=0)!=len(f):raise GeometryError('original source faces not preserved on boundary')
            if native and trust:side_check(b,hint)
            world=vv*span+center
            if native:world[:len(v)]=v # exact bitwise source coordinate preservation
            local_world=(world-center)/span
            if not np.isfinite(world).all() or np.max(abs(local_world-vv))>1e-8:raise GeometryError('world coordinate quantization too large; move object origin closer or rescale')
            # Revalidate coordinates after returning to original scale, not only normalized data.
            _,world_stats=validate_tets(local_world,tt,cfg.min_quality);stats.update(world_stats)
            if cfg.require_native_rest:stats['native_rest_condition']=check_native_rest(world,tt,cfg.native_rest_translation,margin=False,scaling=cfg.native_rest_scaling)
            err=float(np.max(np.linalg.norm(np.einsum('ij,ijk->ik',mw,local_world[mi])-u,axis=1)))
            if err>1e-8:raise GeometryError('world-space embedding error')
            if parent is not None:stats['parent_containment']=parent.check(world,tt)
            else:stats['parent_containment']={'status':'not_available'}
            stats['direction_basis']='closed_geometry' if closed else ('mother_exterior' if parent is not None else (('mother_winding_hint' if preferred is not None else 'consistent_source_winding') if trust else 'geometry_axis_or_unsigned'))
            stats['source_side_preserved']=bool(native and (trust or closed))
            if not native and trust:stats['direction_warning']='Embedded fallback does not preserve a one-sided exterior; inspect proxy.'
            trace.append({'route':name,'status':'accepted'});stats.update(extra);stats.update({'route':name,'volume':stats['volume_normalized']*span**3,'min_tet_volume':stats['min_tet_volume_normalized']*span**3,'embedding_error_world':err*span,'source_audit':source_audit,'source_collision_valid':source_ok,'native_surface':native,'span':span,'trace':trace})
            return world,tt,b,b_src,mi,mw,stats
        except (GeometryError,ValueError,np.linalg.LinAlgError) as exc:trace.append({'route':name,'status':'rejected','reason':str(exc)})
    raise BuildError('no valid route for requested geometry/mode',trace)

def _build_volume(vertices,faces,config=None,*,collision_enabled=None,source_vertex_ids=None,source_face_ids=None,parent=None,preferred=None,constrained_mesher=None):
    cfg=config or Config();cfg.check();v=np.asarray(vertices,dtype=np.float64);raw=np.asarray(faces)
    if v.ndim!=2 or v.shape[1]!=3 or not len(v) or not np.isfinite(v).all():raise BuildError('vertices must be finite Nx3')
    if raw.ndim!=2 or raw.shape[1]!=3 or not len(raw) or not np.issubdtype(raw.dtype,np.integer):raise BuildError('faces must be integer Mx3')
    f=raw.astype(np.int64)
    if f.min()<0 or f.max()>=len(v) or np.any(np.diff(np.sort(f,axis=1),axis=1)==0):raise BuildError('invalid face indices')
    if len(f)>cfg.max_source_faces:raise BuildError('source face budget exceeded')
    if len(np.unique(f))!=len(v):raise BuildError('unused vertices: compact selected region first; keep external IDs')
    mask=np.ones(len(f),bool) if collision_enabled is None else np.asarray(collision_enabled,dtype=bool)
    vid=np.arange(len(v),dtype=np.int64) if source_vertex_ids is None else np.asarray(source_vertex_ids)
    fid=np.arange(len(f),dtype=np.int64) if source_face_ids is None else np.asarray(source_face_ids)
    if mask.shape!=(len(f),) or vid.shape!=(len(v),) or fid.shape!=(len(f),) or not np.issubdtype(vid.dtype,np.integer) or not np.issubdtype(fid.dtype,np.integer) or len(np.unique(vid))!=len(vid) or len(np.unique(fid))!=len(fid):raise BuildError('invalid mask or original IDs')
    parts=components(f) if cfg.component_policy=='separate' else [np.arange(len(f))]
    if cfg.component_policy=='union' and len(components(f))>1 and cfg.mode!='voxel':raise BuildError('explicit union of disconnected parts requires mode=voxel')
    verts=[];tets=[];bounds=[];orig=[];bindex=[];bc=[];effective=mask.copy();mi=np.empty((len(v),4),int);mw=np.empty((len(v),4));stats=[];offset=0;boxes=[]
    for ix in parts:
        ids,local=np.unique(f[ix],return_inverse=True);local=local.reshape(-1,3)
        hint=None
        if preferred is not None:hint=np.searchsorted(ids,preferred[ix])
        try:vv,tt,b,b_src,ii,ww,st=_one(v[ids],local,cfg,parent,hint,constrained_mesher)
        except BuildError as exc:raise BuildError(f'component {len(stats)}: {exc}',exc.trace) from exc
        # Conservative guard: overlapping AABBs are refused, rather than allowing
        # separate volumes potentially to overlap. This may reject disjoint shapes.
        lo,hi=vv.min(0),vv.max(0)
        for plo,phi in boxes:
            if np.all(lo<=phi)&np.all(hi>=plo):raise BuildError('independent component proxy AABBs touch/overlap; split region or explicitly choose voxel union')
        boxes.append((lo,hi));verts.append(vv);tets.append(tt+offset);bounds.append(b+offset);orig.append(b_src>=0);keep=b_src>=0;ids_b=np.full(len(b),-1,int);ids_b[keep]=ix[b_src[keep]];bindex.append(ids_b);enabled=np.zeros(len(b),bool);
        if not st["source_collision_valid"]:effective[ix]=False
        enabled[keep]=effective[ids_b[keep]];bc.append(enabled);mi[ids]=ii+offset;mw[ids]=ww;st["physical_vertex_range"]=[offset,offset+len(vv)];stats.append(st);offset+=len(vv)
        if sum(len(t) for t in tets)>cfg.max_tets:raise BuildError('total tet budget exceeded')
    vv=np.concatenate(verts);tt=np.concatenate(tets);b=np.concatenate(bounds);source_valid=all(s['source_collision_valid'] for s in stats);native=all(s['native_surface'] for s in stats);scale=float(np.ptp(v,axis=0).max())
    meta={'schema_version':1,'config':asdict(cfg),'components':stats,'normalization_scale':scale,'native_surface':native,'source_collision_valid':source_valid,'requires_embedded_contact':not native,'geometry_ready':True,'native_candidate':native and source_valid,'collision_ready_in_reference':source_valid,'ppf_integration_verified':False,'generated_boundary_collision_default':False,'runtime_ai':False,'volume':sum(s['volume'] for s in stats),'warnings':['Volume completion is an assumed physical domain, not a recovery of the unique true shape.','Float64 checks are not exact arithmetic. Runtime global self-intersection prevention remains the solver responsibility.']}
    if not native:meta['warnings'].append('Original collision surface is embedded, NOT the physical tetrahedral boundary. PPF requires P^T force / P^T H P and mapped CCD; do not use as native boundary.')
    if not source_valid:meta['warnings'].append('Original collision geometry failed audit. Never enable legacy source collision on this region; inspect independent collision result.')
    return Result(vv,tt,b,np.concatenate(orig),np.concatenate(bindex),np.concatenate(bc),v.copy(),f.copy(),effective,mask.copy(),mi,mw,vid.astype(np.int64),fid.astype(np.int64),meta)


def build(vertices,faces,config=None,*,collision_enabled=None,source_vertex_ids=None,source_face_ids=None,_parent=None,_preferred=None,_constrained_mesher=None):
    from .collision import prepare
    cfg=config or Config()
    if cfg.parent_policy=='require' and _parent is None:raise BuildError('closed parent required; call build_selected with full mother mesh')
    r=_build_volume(vertices,faces,cfg,collision_enabled=collision_enabled,source_vertex_ids=source_vertex_ids,source_face_ids=source_face_ids,parent=_parent,preferred=_preferred,constrained_mesher=_constrained_mesher)
    try:return prepare(r,cfg)
    except GeometryError as exc:raise BuildError(str(exc)) from exc


def build_selected(vertices,faces,selected,config=None,*,collision_enabled=None,source_vertex_ids=None,source_face_ids=None,_constrained_mesher=None):
    """Extract one selected material region from evaluated mesh. Input arrays stay
    unchanged. Selected is boolean face mask or unique integer face-index vector.
    Call separately for independent material regions; weld/couple shared IDs in host.
    """
    v=np.asarray(vertices);f=np.asarray(faces);sel=np.asarray(selected)
    if f.ndim!=2 or f.shape[1]!=3 or not np.issubdtype(f.dtype,np.integer):raise BuildError('faces must be integer Mx3')
    if sel.dtype==bool:
        if sel.shape!=(len(f),):raise BuildError('invalid selected face mask')
        ix=np.flatnonzero(sel)
    else:
        if sel.ndim!=1 or not np.issubdtype(sel.dtype,np.integer):raise BuildError('invalid face selection')
        ix=sel.astype(np.int64)
        if len(np.unique(ix))!=len(ix):raise BuildError('duplicate selection IDs')
    if not len(ix) or ix.min()<0 or ix.max()>=len(f):raise BuildError('empty or invalid selection')
    ids,local=np.unique(f[ix],return_inverse=True)
    if ids.min()<0 or ids.max()>=len(v):raise BuildError('invalid source index')
    vi=np.arange(len(v)) if source_vertex_ids is None else np.asarray(source_vertex_ids)
    fi=np.arange(len(f)) if source_face_ids is None else np.asarray(source_face_ids)
    if vi.shape!=(len(v),) or fi.shape!=(len(f),):raise BuildError('invalid original IDs')
    mask=None if collision_enabled is None else np.asarray(collision_enabled)
    if mask is not None and mask.shape!=(len(f),):raise BuildError('invalid source collision mask')
    from .domain import ParentDomain
    cfg=config or Config();cfg.check();parent=None;preferred=None;status='ignored' if cfg.parent_policy=='ignore' else 'open_parent'
    if cfg.parent_policy!='ignore':
        if v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or f.min()<0 or f.max()>=len(v):raise BuildError('invalid full mother mesh')
        try:rim=manifold(f,False)
        except GeometryError as exc:
            if cfg.parent_policy=='require':raise BuildError('invalid mother topology: '+str(exc)) from exc
            status='invalid_parent_topology'
        else:
            if len(rim)==0:
                try:parent=ParentDomain(v,f,cfg)
                except GeometryError as exc:raise BuildError('closed mother validation failed: '+str(exc)) from exc
                preferred=np.searchsorted(ids,parent.f[ix]);status='closed_parent'
            elif cfg.parent_policy=='require':raise BuildError('mother mesh is not closed')
        if parent is None and cfg.parent_policy=='require':raise BuildError('closed mother required')
        if parent is None and status=='open_parent' and cfg.direction_policy!='geometry':
            # Open mother has no certified volume. Propagate coherent orientation
            # from each touched component, using an area-weighted input majority.
            # Do not treat it as a proven physical inside.
            from .domain import open_mother_hint
            preferred=open_mother_hint(v,f,ix,ids,cfg)
    r=build(v[ids],local.reshape(-1,3),cfg,collision_enabled=None if mask is None else mask[ix],source_vertex_ids=vi[ids],source_face_ids=fi[ix],_parent=parent,_preferred=preferred,_constrained_mesher=_constrained_mesher)
    r.metadata['mother_context']=status
    if parent is None and cfg.parent_policy!='ignore':r.metadata['warnings'].append('No certified closed mother: normal direction is only a hint; true interior unknown.')
    return r
