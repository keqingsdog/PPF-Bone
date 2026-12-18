"""Closed mother-domain checks. Float64, conservative work limits."""
import numpy as np
from scipy.spatial import cKDTree
from .geometry import GeometryError,audit_surface,manifold

def winding_inside(points,triangles,budget):
    points=np.asarray(points,float);n=len(triangles)
    if len(points)*n>budget:raise GeometryError('parent winding work budget exceeded')
    result=[];batch=max(1,min(128,200000//max(n,1)))
    for start in range(0,len(points),batch):
        p=points[start:start+batch];a,b,c=(triangles[None,:,i,:]-p[:,None,:] for i in range(3))
        la,lb,lc=(np.linalg.norm(q,axis=-1) for q in (a,b,c));dot=lambda x,y:np.einsum('...i,...i->...',x,y)
        num=dot(a,np.cross(b,c));den=la*lb*lc+dot(a,b)*lc+dot(b,c)*la+dot(c,a)*lb
        w=np.arctan2(num,den).sum(axis=1)/(2*np.pi);r=np.rint(w)
        if not np.all(np.isfinite(w)) or np.any(abs(w-r)>1e-6):raise GeometryError('ambiguous parent winding')
        result.extend((np.abs(r).astype(np.int64)%2)==1)
    return np.asarray(result,bool)

def triangle_enters_tet(tri,origin,inverse,tol):
    # Clip against all four interior barycentric halfspaces; permits boundary touch.
    q=(tri-origin)@inverse.T;p=np.column_stack((1-q.sum(1),q))
    if np.any(p.max(0)<tol):return False
    if np.any(np.all(p>tol,axis=1)):return True
    poly=list(p)
    for k in range(4):
        out=[]
        for a,b in zip(poly,poly[1:]+poly[:1]):
            da,db=a[k]-tol,b[k]-tol
            if da>=0:out.append(a)
            if (da>=0)!=(db>=0):out.append(a+da/(da-db)*(b-a))
        if not out:return False
        poly=out
    return True

class ParentDomain:
    def __init__(self,v,f,cfg):
        from .core import oriented,components
        v=np.asarray(v,float);f=np.asarray(f,int);self.scale=float(np.ptp(v,axis=0).max());self.center=v.min(0)+(v.max(0)-v.min(0))/2
        if not np.isfinite(self.scale) or self.scale<=0:raise GeometryError('invalid parent extent')
        self.v=(v-self.center)/self.scale;self.f=f.copy();self.cfg=cfg
        if len(f)>cfg.max_source_faces:raise GeometryError('parent face budget exceeded')
        audit_surface(self.v,f,True,max_pairs=cfg.max_audit_pairs)
        shells=[]
        for ix in components(f):
            ff=oriented(self.v,f[ix]);x=self.v[ff];s=np.einsum('ij,ij->i',x[:,0],np.cross(x[:,1],x[:,2])).sum()/6
            if abs(s)<1e-13:raise GeometryError('zero-volume parent shell')
            if s<0:ff=ff[:,::-1]
            self.f[ix]=ff;shells.append((ix,self.v[ff]))
        # Nested shells alternate material and void (explicit odd-even convention).
        for ix,tri in shells:
            other=np.concatenate([t for j,t in shells if j is not ix],axis=0) if len(shells)>1 else None
            if other is not None and winding_inside(tri[:1].mean(1),other,cfg.max_parent_work)[0]:self.f[ix]=self.f[ix,::-1]
        self.tri=self.v[self.f];self.lo=self.tri.min(1);self.hi=self.tri.max(1);self.mid=(self.lo+self.hi)/2;self.rad=np.linalg.norm(self.hi-self.mid,axis=1);self.tree=cKDTree(self.mid)
    def check(self,v,t):
        x=(np.asarray(v)-self.center)/self.scale;tet=x[t];inside=winding_inside(tet.mean(1),self.tri,self.cfg.max_parent_work)
        if not np.all(inside):raise GeometryError(f'parent containment: {int((~inside).sum())} tet centroids outside mother')
        lo=tet.min(1);hi=tet.max(1);mid=(lo+hi)/2;rad=np.linalg.norm(hi-mid,axis=1)
        pairs=0;max_rad=float(self.rad.max());tol=2e-8
        for i in range(len(tet)):
            j=np.asarray(self.tree.query_ball_point(mid[i],rad[i]+max_rad+tol),int)
            if not len(j):continue
            j=j[np.all(self.lo[j]<=hi[i]+tol,axis=1)&np.all(self.hi[j]>=lo[i]-tol,axis=1)];pairs+=len(j)
            if pairs>self.cfg.max_parent_work:raise GeometryError('parent triangle-tet work budget exceeded')
            if not len(j):continue
            inv=np.linalg.inv((tet[i,1:]-tet[i,0]).T)
            for k in j:
                if triangle_enters_tet(self.tri[k],tet[i,0],inv,tol):raise GeometryError(f'parent containment: mother boundary crosses tet {i}, face {k}')
        return {'status':'checked_inside','tet_centroids_checked':len(tet),'triangle_tet_pairs_checked':pairs,'barycentric_tolerance':tol,'method':'winding parity + triangle/tet clipping (float64)'}

def trusted_winding(v,f):
    import trimesh
    try:manifold(f,False)
    except GeometryError:return False
    return bool(trimesh.Trimesh(vertices=v,faces=f,process=False).is_winding_consistent)

def side_check(b,f):
    table={tuple(sorted(q)):q for q in b}
    for q in f:
        a=table.get(tuple(sorted(q)))
        if a is None:raise GeometryError('normal-directed candidate does not preserve source boundary')
        i=int(np.flatnonzero(a==q[0])[0])
        if a[(i+1)%3]!=q[1]:raise GeometryError('candidate lies on outward side of source normals')

def open_mother_hint(v,f,ix,ids,cfg):
    from .core import oriented,components
    from .geometry import area2
    if len(f)>cfg.max_source_faces:return None
    hints=f.copy();selected=set(map(int,ix))
    span=float(np.ptp(v,axis=0).max())
    if not np.isfinite(span) or span<=0:return None
    u=(v-v.min(0))/span
    for part in components(f):
        if not any(int(k) in selected for k in part):continue
        original=f[part];a=area2(u,original)
        if not np.isfinite(a).all() or np.any(a<=1e-18):return None
        try:q=oriented(u,original)
        except GeometryError:return None
        # Cyclic permutations have same normal; orientation is tested geometrically.
        cross=lambda ff:np.cross(u[ff[:,1]]-u[ff[:,0]],u[ff[:,2]]-u[ff[:,0]])
        match=np.einsum('ij,ij->i',cross(q),cross(original))>0
        agree=float(a[match].sum()/a.sum())
        if agree<.5:q=q[:,::-1];agree=1-agree
        if agree<.95:return None
        hints[part]=q
    return np.searchsorted(ids,hints[ix])
