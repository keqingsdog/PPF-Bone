"""Independent deterministic collision geometry, never edits render topology."""
from collections import defaultdict
import numpy as np
from scipy.sparse import coo_matrix
from .geometry import GeometryError, EPS, area2, audit_surface


def features(f, mask, n):
    e=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
    edges,inv=np.unique(e,axis=0,return_inverse=True)
    em=np.zeros(len(edges),bool);np.logical_or.at(em,inv.ravel(),np.tile(mask,3))
    vm=np.zeros(n,bool);vm[f[mask].ravel()]=True
    return dict(edges=edges,edge_enabled=em,vertex_enabled=vm,face_enabled=mask.copy())


def matrix(indices,weights,n):
    return coo_matrix((weights.ravel(),(np.repeat(np.arange(len(indices)),4),indices.ravel())),shape=(len(indices),n)).tocsr()


def nonmanifold_vertices(f):
    links=defaultdict(list)
    for a,b,c in f:
        links[int(a)].append((int(b),int(c)))
        links[int(b)].append((int(a),int(c)))
        links[int(c)].append((int(a),int(b)))
    bad=[]
    for v,edges in links.items():
        g=defaultdict(list)
        for a,b in edges:g[a].append(b);g[b].append(a)
        deg=[len(a) for a in g.values()]
        if max(deg)>2 or deg.count(1) not in (0,2):bad.append(v);continue
        seen=set();stack=[next(iter(g))]
        while stack:
            a=stack.pop()
            if a in seen:continue
            seen.add(a);stack.extend(g[a])
        if len(seen)!=len(g):bad.append(v)
    return np.array(sorted(bad),dtype=np.int64)


def repair_surface(v,f,mask,cfg):
    """Deduplicate exact indexed faces; trim invalid vertex stars with area budget.
    Never invent active faces or silently hide geometric self-intersections."""
    scale=float(np.ptp(v,axis=0).max());u=(v-v.min(0))/scale
    areas=area2(u,f)/2;groups=defaultdict(list)
    for i,tri in enumerate(f):
        if areas[i]>EPS**2:groups[tuple(sorted(tri))].append(i)
    if not groups:raise GeometryError('no nondegenerate collision triangles')
    ids=np.array([g[0] for g in groups.values()],int)
    if any(np.any(mask[g]!=mask[g[0]]) for g in groups.values()):raise GeometryError('duplicate collision faces have conflicting masks')
    initial=float(areas[ids].sum());unique_count=len(ids);trimmed=[]
    for _ in range(cfg.repair_max_passes+1):
        if not len(ids):raise GeometryError('repair removed all collision triangles')
        lost=max(0.,1-float(areas[ids].sum())/initial)
        if lost>cfg.repair_max_area_loss+1e-12:raise GeometryError(f'collision trim area loss {lost:.3%} exceeds limit')
        ff=f[ids];bad=nonmanifold_vertices(ff)
        if not len(bad):
            used,idx=np.unique(ff,return_inverse=True);ff=idx.reshape(-1,3)
            audit=audit_surface(u[used],ff,False,max_pairs=cfg.max_audit_pairs)
            return used,ids,ff,dict(route='local_repair',audit=audit,removed_duplicate_or_degenerate=int(len(f)-unique_count),trimmed_face_count=int(unique_count-len(ids)),trimmed_source_face_indices=trimmed,area_loss_fraction=lost,artificial_collision_faces=0)
        take=~np.any(np.isin(ff,bad),axis=1);trimmed.extend(ids[~take].tolist());ids=ids[take]
    raise GeometryError('collision repair pass budget exceeded')


def prepare(r,cfg):
    from .core import components
    v,f,mask=r.source_vertices,r.source_faces,r.source_collision_requested
    valid=r.metadata['source_collision_valid']
    parts=components(f) if cfg.component_policy=='separate' else [np.arange(len(f))]
    blocks=[];infos=[];offset=0
    diagnostic=not valid and (cfg.allow_invalid_collision_source or cfg.collision_repair=='strict')
    if not diagnostic:
        for ix,st in zip(parts,r.metadata['components']):
            ids,local=np.unique(f[ix],return_inverse=True);local=local.reshape(-1,3)
            if st['source_collision_valid']:
                vi=ids;fi=ix;cf=local;cm=mask[fi].copy();cv=v[vi].copy();mi=r.map_indices[vi].copy();mw=r.map_weights[vi].copy()
                info=dict(route='original',area_loss_fraction=0.,artificial_collision_faces=0)
            else:
                try:
                    vi0,fi0,cf,info=repair_surface(v[ids],local,mask[ix],cfg);vi=ids[vi0];fi=ix[fi0];cm=mask[fi].copy();cv=v[vi].copy();mi=r.map_indices[vi].copy();mw=r.map_weights[vi].copy()
                    info['trimmed_source_face_indices']=ix[info['trimmed_source_face_indices']].tolist() if info['trimmed_source_face_indices'] else []
                except GeometryError as exc:
                    if cfg.collision_repair!='wrap':raise GeometryError('local collision repair rejected: '+str(exc)+'; explicit wrap may change collision shape') from exc
                    if np.any(mask[ix]) and not np.all(mask[ix]):raise GeometryError('full collision wrap cannot preserve mixed source masks') from exc
                    lo,hi=st['physical_vertex_range'];b=r.boundary_faces;selected=b[np.all((b>=lo)&(b<hi),axis=1)]
                    used,idx=np.unique(selected,return_inverse=True);vi=np.full(len(used),-1,int);cf=idx.reshape(-1,3);cv=r.vertices[used].copy();mi=np.repeat(used[:,None],4,axis=1);mw=np.tile([1.,0,0,0],(len(used),1));fi=np.full(len(cf),-1,int);cm=np.full(len(cf),bool(np.any(mask[ix])))
                    info=dict(route='physical_boundary_wrap',local_repair_error=str(exc),area_loss_fraction=None,artificial_collision_faces=int(cm.sum()),audit='validated conforming physical tetrahedral boundary; not exact source surface')
            blocks.append((cv,cf+offset,cm,vi,fi,mi,mw));offset+=len(cv);infos.append(info)
    if blocks:
        cv,cf,cm,vi,fi,mi,mw=(np.concatenate(a,axis=0) for a in zip(*blocks));err=np.max(np.linalg.norm(np.einsum('ij,ijk->ik',mw,r.vertices[mi])-cv,axis=1))
        if not np.isfinite(err) or err>1e-8*r.metadata['normalization_scale']:raise GeometryError('collision embedding rest error')
        routes={a['route'] for a in infos};route=next(iter(routes)) if len(routes)==1 else 'mixed'
        info=dict(infos[0]) if len(infos)==1 else dict(route=route,components=infos,artificial_collision_faces=sum(a['artificial_collision_faces'] for a in infos))
    else:
        vi=np.empty(0,int);fi=np.empty(0,int);cf=np.empty((0,3),int);cm=np.empty(0,bool);mi=np.empty((0,4),int);mw=np.empty((0,4));cv=np.empty((0,3));info=dict(route='diagnostic_only');route='diagnostic_only';err=0.;routes=set()
    r.collision_vertices=cv;r.collision_faces=cf;r.collision_enabled=cm;r.collision_source_vertex_index=vi;r.collision_source_face_index=fi;r.collision_map_indices=mi;r.collision_map_weights=mw
    r.metadata.update(schema_version=2,collision_proxy_ready=bool(len(cf)),collision_ready_in_reference=bool(len(cf)),collision_route=route,collision_repair_info=info,collision_embedding_error_world=float(err),collision_face_count=len(cf),collision_active_face_count=int(cm.sum()),collision_requires_embedding=bool(len(mi) and np.any(np.count_nonzero(mw,axis=1)>1)),render_requires_embedding=not r.metadata['native_surface'],external_collision_contract='collision arrays ONLY; source/boundary masks are legacy views')
    if 'local_repair' in routes:r.metadata['warnings'].append('Collision mesh repaired independently: removed duplicate/degenerate faces and possibly trimmed invalid vertex stars. Render mesh unchanged; holes may enlarge.')
    if 'physical_boundary_wrap' in routes:r.metadata['warnings'].append('Explicit full physical boundary collision wrap: artificial surfaces may collide; shape and contacts differ from source.')
    return r


def linear_j_certificate(rest,tets,x0,x1,min_j=1e-6,max_depth=12):
    x0=np.asarray(x0,float);x1=np.asarray(x1,float)
    if x0.shape!=rest.shape or x1.shape!=rest.shape or not np.isfinite(x0).all() or not np.isfinite(x1).all():raise ValueError('invalid step coordinates')
    if not np.isfinite(min_j) or min_j<0 or not 0<=max_depth<=20:raise ValueError('invalid certificate settings')
    def edges(x):
        a=x[tets];return a[:,1:]-a[:,:1]
    r=edges(rest);scale=np.max(abs(r),axis=(1,2));r/=scale[:,None,None];a=edges(x0)/scale[:,None,None];b=edges(x1)/scale[:,None,None]-a
    def det(x,y,z):return np.einsum('ij,ij->i',x,np.cross(y,z))
    d=det(r[:,0],r[:,1],r[:,2]);a0,a1,a2=a.transpose(1,0,2);b0,b1,b2=b.transpose(1,0,2)
    c0=det(a0,a1,a2)/d;c1=(det(b0,a1,a2)+det(a0,b1,a2)+det(a0,a1,b2))/d;c2=(det(a0,b1,b2)+det(b0,a1,b2)+det(b0,b1,a2))/d;c3=det(b0,b1,b2)/d
    bern=np.column_stack([c0,c0+c1/3,c0+2*c1/3+c2/3,c0+c1+c2+c3]);uncertain=bern;lower=float('inf');steps=0
    def report(ok,why):return dict(accepted_local=ok,reason=why,subdivision_depth=steps,certified_lower_J=lower if np.isfinite(lower) else None,global_ccd_checked=False)
    # conservative float64 margin; no formal interval arithmetic guarantee
    for depth in range(max_depth+1):
        steps=depth
        if not np.isfinite(uncertain).all():return report(False,'nonfinite coefficient')
        if not len(uncertain):return report(True,'Bernstein coefficient certificate')
        eps=1e-12*np.maximum(1,np.max(abs(uncertain),axis=1));good=uncertain.min(1)>min_j+eps
        if np.any(good):lower=min(lower,float(np.min(uncertain[good])))
        q=uncertain[~good]
        if not len(q):return report(True,'Bernstein coefficient certificate')
        if np.any(q[:,[0,3]]<=min_j):return report(False,'endpoint or subdivided midpoint J below threshold')
        if depth==max_depth or len(q)>1_000_000:return report(False,'certificate subdivision budget exhausted')
        ab=(q[:,:-1]+q[:,1:])/2;abc=(ab[:,:-1]+ab[:,1:])/2;mid=abc.mean(1)
        uncertain=np.concatenate([np.column_stack((q[:,0],ab[:,0],abc[:,0],mid)),np.column_stack((mid,abc[:,1],ab[:,2],q[:,3]))])
    return report(False,'uncertified')
