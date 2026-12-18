"""Deterministic geometry predicates; float64, normalized coordinates.
Not an exact-arithmetic predicate kernel. Ambiguous near contacts are rejected.
"""
from collections import defaultdict
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Polygon, Point, LineString
from shapely.strtree import STRtree
import shapely

EPS=1e-9
class GeometryError(ValueError): pass

def edge_data(f):
    e=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
    return np.unique(np.sort(e,axis=1),axis=0,return_counts=True)

def manifold(f,closed=True):
    """Edge incidence and vertex links. Closed links must be a single cycle."""
    if not len(f): raise GeometryError('empty surface')
    edges,counts=edge_data(f)
    if np.any(counts>2) or (closed and np.any(counts!=2)):
        raise GeometryError('nonmanifold/open edges')
    # Corner adjacency graph: join two incident face corners at each shared edge.
    n=len(f); cs=np.arange(3*n).reshape(n,3)
    ea=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]); ca=np.concatenate([cs[:,[0,1]],cs[:,[1,2]],cs[:,[2,0]]]); flip=ea[:,0]>ea[:,1]; ea[flip]=ea[flip,::-1];ca[flip]=ca[flip,::-1]
    order=np.lexsort((ea[:,1],ea[:,0]));ea=ea[order];ca=ca[order]
    shared=np.flatnonzero(np.all(ea[1:]==ea[:-1],axis=1));a=ca[shared].ravel();b=ca[shared+1].ravel()
    graph=coo_matrix((np.ones(len(a),dtype=np.int8),(a,b)),shape=(3*n,3*n)).tocsr()
    _,labels=connected_components(graph,directed=False)
    pairs=np.unique(np.column_stack([f.ravel(),labels]),axis=0)
    if len(pairs)!=len(np.unique(f)): raise GeometryError('nonmanifold vertex link')
    return edges[counts==1]

def area2(v,f):
    t=v[f];return np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)

def _candidate_pairs(t,tol):
    lo=t.min(1);hi=t.max(1);axis=int(np.argmax(np.ptp(t.reshape(-1,3),axis=0)));order=np.argsort(lo[:,axis],kind='stable');start=lo[order,axis]
    for k,i in enumerate(order):
        j=order[k+1:np.searchsorted(start,hi[i,axis]+tol,side='right')]
        j=j[np.all((lo[j]<=hi[i]+tol)&(hi[j]>=lo[i]-tol),axis=1)]
        for jj in j: yield int(i),int(jj)

def _plane_points(t,d,tol):
    points=[t[i] for i in range(3) if abs(d[i])<=tol]
    for i,j in ((0,1),(1,2),(2,0)):
        if (d[i]>tol and d[j]<-tol) or (d[j]>tol and d[i]<-tol):points.append(t[i]+d[i]/(d[i]-d[j])*(t[j]-t[i]))
    return np.asarray(points)

def _bad_pair(a,b,na,nb,shared,tol):
    da=(a-b[0])@nb;db=(b-a[0])@na
    if da.min()>tol or da.max()<-tol or db.min()>tol or db.max()<-tol:return False
    line=np.cross(na,nb);ll=np.linalg.norm(line)
    if ll<1e-8:
        # Near-coplanarity: conservative planar intersection test.
        if max(np.max(abs(da)),np.max(abs(db)))>tol*8 and (ll<1e-14):return False
        ax=np.delete(np.arange(3),np.argmax(abs(na)));pa=Polygon(a[:,ax]);pb=Polygon(b[:,ax]);inter=pa.intersection(pb)
        if inter.is_empty:return False
        if not len(shared):return True
        allowed=Point(shared[0,ax]) if len(shared)==1 else LineString(shared[:2,ax])
        return inter.area>tol*tol*32 or not allowed.buffer(tol*8).covers(inter)
    if len(shared)==2:return False # noncoplanar planes intersect along common edge
    x=_plane_points(a,da,tol);y=_plane_points(b,db,tol)
    if not len(x) or not len(y):return False
    line/=ll;u=x@line;w=y@line;lo=max(u.min(),w.min());hi=min(u.max(),w.max())
    if hi<lo-tol:return False
    if not len(shared):return True
    p=float(shared[0]@line);return lo<p-tol*8 or hi>p+tol*8

def audit_surface(v,f,closed=False,tol=EPS,max_pairs=3_000_000):
    if np.any(area2(v,f)<=tol*tol):raise GeometryError('zero/near-zero triangle area')
    if len(np.unique(np.sort(f,axis=1),axis=0))!=len(f):raise GeometryError('duplicate triangles')
    rim=manifold(f,closed)
    t=v[f];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n/=np.linalg.norm(n,axis=1)[:,None]
    pairs=0
    for i,j in _candidate_pairs(t,tol):
        pairs+=1
        if pairs>max_pairs:raise GeometryError('triangle-pair audit budget exceeded')
        common=np.intersect1d(f[i],f[j]);shared=v[common]
        if _bad_pair(t[i],t[j],n[i],n[j],shared,tol):raise GeometryError(f'surface intersection faces {i},{j}')
    return {'open_edges':len(rim),'candidate_pairs':pairs,'predicate':'float64 conservative; not exact arithmetic'}

def projection(v,f,axis,tol=EPS):
    """Prove the supplied piecewise-linear projection is an embedded planar complex
    to floating-point tolerance. No overlapping projected faces or unshared touch."""
    u=v@axis[:,:2];t=u[f];p=np.asarray([Polygon(x) for x in t],dtype=object)
    if np.any(shapely.area(p)<=tol*tol) or not np.all(shapely.is_valid(p)):raise GeometryError('degenerate projection')
    q=STRtree(p).query(p,predicate='intersects');i,j=q[:,q[0]<q[1]]
    if len(i):
        inter=shapely.intersection(p[i],p[j]);a=shapely.area(inter)
        if np.any(a>tol*tol*32):raise GeometryError('overlapping projected triangles')
        # STRtree returns only actual contacts; shared feature must cover intersection.
        for k,(x,y) in enumerate(zip(i,j)):
            common=np.intersect1d(f[x],f[y]);s=u[common]
            if not len(s):raise GeometryError('unshared projected contact')
            allowed=Point(s[0]) if len(s)==1 else LineString(s[:2])
            if not allowed.buffer(tol*8).covers(inter[k]):raise GeometryError('projected contact beyond shared feature')
    return u

def orient_tets(v,t):
    t=np.array(t,dtype=np.int64,copy=True);d=det_tets(v,t);neg=d<0;t[neg,2],t[neg,3]=t[neg,3].copy(),t[neg,2].copy();return t

def det_tets(v,t):
    x=v[t];return np.einsum('ij,ij->i',x[:,1]-x[:,0],np.cross(x[:,2]-x[:,0],x[:,3]-x[:,0]))

def boundary(t):
    f=np.concatenate([t[:,[1,2,3]],t[:,[0,3,2]],t[:,[0,1,3]],t[:,[0,2,1]]]);k=np.sort(f,axis=1)
    _,idx,inv,c=np.unique(k,axis=0,return_index=True,return_inverse=True,return_counts=True)
    if np.any(c>2):raise GeometryError('tet nonmanifold face')
    sign=np.where(((f[:,0]>f[:,1]).astype(int)+(f[:,0]>f[:,2])+(f[:,1]>f[:,2]))%2, -1,1)
    if np.any(np.bincount(inv.ravel(),weights=sign)[c==2]!=0):raise GeometryError('inconsistent interior tet orientation')
    return f[idx[c==1]]

def validate_tets(v,t,min_quality=1e-4):
    if not len(t):raise GeometryError('empty tetrahedral mesh')
    d=det_tets(v,t)
    if not np.all(np.isfinite(d)) or np.any(d<=1e-15):raise GeometryError('nonpositive or near-zero rest tetrahedron')
    x=v[t];l2=sum(np.sum((x[:,i]-x[:,j])**2,axis=1) for i in range(4) for j in range(i+1,4));q=12*(d/2)**(2/3)/l2
    if q.min()<min_quality:raise GeometryError(f'tet quality {q.min():.3g} below threshold {min_quality}')
    b=boundary(t);manifold(b,True)
    z=v[b];sv=np.einsum('ij,ij->i',z[:,0],np.cross(z[:,1],z[:,2])).sum()/6
    if not np.isclose(sv,d.sum()/6,rtol=1e-7,atol=1e-12):raise GeometryError('boundary/tet volume disagreement')
    return b,{'tet_count':len(t),'boundary_face_count':len(b),'volume_normalized':float(d.sum()/6),'min_tet_volume_normalized':float(d.min()/6),'min_quality':float(q.min()),'mean_quality':float(q.mean())}
