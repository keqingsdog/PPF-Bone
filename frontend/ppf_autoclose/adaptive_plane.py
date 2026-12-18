"""Allowed-plane design on the certified V3 cap. Test-only, no UI changes."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
from shapely import Polygon, constrained_delaunay_triangles
from shapely.strtree import STRtree
from shapely.errors import ShapelyError
from . import core
from .geometry import GeometryError,audit_surface,det_tets,projection
from .domain import ParentDomain,side_check,trusted_winding
from .._autoclose_bridge_ import _tetgen_preserving_cap
FAIL=GeometryError
@dataclass
class Design:
    xyz: np.ndarray
    tets: np.ndarray
    cap: np.ndarray
    record: dict

def bary(p,T):
    R=(T[1:]-T[0]).T
    v=(np.asarray(p,dtype=float)-T[0])@np.linalg.inv(R).T
    return np.column_stack((1-v.sum(axis=1),v))

def polyfaces(poly):
    if poly.geom_type=='Polygon':
        return [poly]
    if hasattr(poly,'geoms'):
        return [q for k in poly.geoms for q in polyfaces(k)]
    return []

def triangulate_inset(uv,ring,w):
    outer=Polygon(uv[ring])
    scale=max(np.ptp(uv[ring],axis=0))
    if not outer.is_valid or scale<=1e-10 or outer.area<=1e-10*scale**2:raise FAIL('projected rim invalid')
    disk_all=polyfaces(outer.buffer(-w*scale,join_style=2,mitre_limit=2.))
    disks=sorted((g for g in disk_all if g.area>=.005*outer.area),key=lambda g:(g.bounds,g.area))
    if not disks or len(disks)>6:raise FAIL('planar interior disconnected beyond budget')
    from shapely.ops import unary_union
    inner=unary_union(disks)
    fraction=inner.area/outer.area
    if fraction<.74 or not outer.contains(inner) or not np.isfinite(fraction):raise FAIL('planar area below 74 percent')
    strip=polyfaces(outer.difference(inner))
    out_uv=list(uv); ids={tuple(uv[j]):int(j) for j in ring}
    if len(ids)!=len(ring):raise FAIL('nonunique projected rim vertices')
    F=[];seen=set();deck_ct=0
    for role,polys in (('strip',strip),('disk',disks)):
        for p in polys:
            conn=polyfaces(constrained_delaunay_triangles(p))
            if not conn:raise FAIL('constrained two-dimensional triangulation empty')
            for t in conn:
                xyz=np.asarray(t.exterior.coords[:-1],dtype=float)
                if xyz.shape!=(3,2) or t.area<1e-14:raise FAIL('degenerate generated UV triangle')
                if not p.covers(t) and not p.buffer(1e-12).covers(t):raise FAIL('generated triangle leaves intended domain')
                row=[]
                for coord in xyz:
                    k=tuple(coord)
                    if k not in ids:
                        ids[k]=len(out_uv);out_uv.append(coord)
                    row.append(ids[k])
                key=tuple(sorted(row))
                if key in seen:raise FAIL('duplicate generated triangle')
                seen.add(key)
                F.append(row)
                deck_ct+=int(role=='disk')
    out_uv=np.asarray(out_uv,dtype=float);F=np.asarray(F,dtype=int)
    from .geometry import manifold
    outer_edges={tuple(sorted((int(a),int(b)))) for a,b in zip(ring,np.roll(ring,-1))}
    if {tuple(v) for v in manifold(F,False)}!=outer_edges:
        raise FAIL('cap does not match opening exactly')
    if (not np.isclose(sum(p.area for p in polyfaces(constrained_delaunay_triangles(outer))),outer.area,rtol=1e-9)
        or not np.isclose(sum(Polygon(out_uv[t]).area for t in F),outer.area,rtol=1e-9)):
        raise FAIL('two-dimensional cap fails to cover rim interior')
    if len(F)>1600:raise FAIL('planar triangulation budget exceeded')
    return out_uv,F,dict(projected_planar_fraction=float(fraction),planar_disks=len(disks),deck_faces=deck_ct)

def _rest_refit_halfspaces(U,TT,n,uv,feature,axes,ratios):
    """Keep all generated rim/skin points immutable except the hidden plane.
    For a sliver spanning three original points and one plane point, enforce
    extra signed clearance from its fixed face. A new fit is NEVER accepted
    from this proxy: actual audited TetGen and native SVD must pass again.
    """
    out=[]
    bad=np.flatnonzero(ratios<core.CANDIDATE_REST_FLOOR)
    if len(bad)>24:return out
    for i in bad:
        row=TT[i]
        orig=row[row<n];alt=row[(row>=n)&(row<len(uv))]
        if len(orig)!=3 or len(alt)!=1:continue
        j=int(alt[0]);a,b,c=U[orig]
        normal=np.cross(b-a,c-a);mag=np.linalg.norm(normal)
        if mag<1e-12:continue
        normal/=mag
        h=float((U[j]-a)@normal);nz=float(normal@axes[2])
        if abs(h)<1e-12 or abs(nz)<.025:continue
        sign=float(np.sign(h))
        ratio=float(ratios[i])
        # Physically increase perpendicular separation while keeping the same
        # side; cost and strict global volume/obstacle constraints still apply.
        required=abs(h)*float(np.clip(1.35*core.CANDIDATE_REST_FLOOR/max(ratio,1e-10),1.40,6.))
        required=max(required,abs(h)+1e-7)
        zero_point=uv[j]@axes[:2]
        coeff=-sign*nz*np.r_[feature[j],0.]
        rhs=sign*float(normal@(zero_point-a))-required
        out.append((coeff,rhs))
    return out


def plane_mesh(v, f, ref_lid, thickness_rtol=.02, widths=(.015,.0225,.03,.0425,.055), parent=None, rest_translation=None, rest_scaling=1.):
    if v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all():raise FAIL('invalid source positions')
    if int(ref_lid.min())<0 or int(ref_lid.max())>=len(v):raise FAIL('reference is not a direct fixed-rim cover')
    rim=core.boundary_loops(f)
    if len(rim)!=1 or len(rim[0])>192:raise FAIL('one compact opening needed')
    ring=np.asarray(rim[0],int);origin=v[ring].mean(0)
    rng=float(np.ptp(v,axis=0).max())
    if not np.isfinite(rng) or rng<=1e-14:raise FAIL('invalid world span')
    W=(v-origin)/rng
    _,_,axes=np.linalg.svd(W[ring],full_matrices=False)
    uv=(W@axes[:2].T)
    z=(W@axes[2])
    Wt=W[np.vstack((f,ref_lid))]
    audit_surface(W,np.vstack((f,ref_lid)),True)
    closed=core.oriented(W,np.vstack((f,ref_lid)))
    t=W[closed]
    volume=abs(float(np.einsum('ij,ij->i',t[:,0],np.cross(t[:,1],t[:,2])).sum()/6.))
    if volume<1e-12:raise FAIL('reference volume near zero')
    n=len(v);R=uv[ref_lid];sr=uv[f]
    Rpoly=[Polygon(q) for q in R]
    Rtree=STRtree(Rpoly)
    def refz(p):
        idx=Rtree.query(__import__('shapely').Point(p).buffer(1e-10))
        for i in idx:
            b=bary([p],R[i])[0]
            if min(b)>=-1e-7:return float(b@z[ref_lid[i]])
        raise FAIL('reference height unavailable inside projected rim')
    # Height constraints can use only finite and well-conditioned projected
    # skin facets. Vertical ones are still checked by the FINAL strict 3D audit.
    skin_ix=np.array([j for j,u in enumerate(sr) if Polygon(u).area>1e-11])
    SP=[Polygon(sr[j]) for j in skin_ix]
    ST=STRtree(SP)
    errors=[]
    def integ(P, zz):
        return sum(Polygon(P[i]).area*np.mean(zz[i],axis=0) for i in range(len(P)))
    true_ref_integral=integ(R,z[ref_lid])
    for w in widths:
      try:
        UV,F,inf=triangulate_inset(uv,ring,w)
        # Fixed rim and one common plane for every new cut vertex.
        is_new=np.arange(len(UV))>=n
        feature=np.column_stack((UV,np.ones(len(UV))))
        feature[~is_new]=0.
        fixed=np.r_[z,np.zeros(len(UV)-n)]
        val=np.column_stack((feature,np.zeros(len(UV))))
        # Least worst plane departure from the certified reference near
        # the new inner disks plus a hard total-volume preservation bound.
        A=[];b=[]
        for j in np.flatnonzero(is_new):
            target=refz(UV[j])
            for sign in (-1.,1.):
                t=sign*val[j].copy();t[3]=-1.
                A.append(t);b.append(sign*target)
        cap_i=np.zeros(4);cap_u=0.
        for r in F:
            area=Polygon(UV[r]).area
            cap_i+=area*val[r].mean(0);cap_u+=area*fixed[r].mean()
        lim=volume*thickness_rtol
        a0=true_ref_integral-cap_u
        A.extend((cap_i,-cap_i));b.extend((a0+lim,-a0+lim))
        tested=0;omitted=0
        for row in F:
            T=UV[row];poly=Polygon(T)
            for hit in ST.query(poly,predicate='intersects'):
                j=skin_ix[hit]
                reg=poly.intersection(SP[hit])
                for p in polyfaces(reg):
                    if p.area<1e-14:
                        omitted+=1;continue
                    tested+=1
                    if tested>35000:raise FAIL('height constraint pair budget exceeded')
                    pts=np.asarray(p.exterior.coords[:-1],float)
                    bl=bary(pts,T);bs=bary(pts,sr[j])
                    m=np.asarray(p.representative_point().coords[0])
                    zs=float(bary([m],sr[j])[0]@z[f[j]])
                    sgn=np.sign(refz(m)-zs)
                    if sgn==0.:
                        continue # still caught by 3D audit
                    ob=bs@z[f[j]]
                    # All positive-area overlap polygons are affine, so
                    # just their extreme vertices suffice for this pair.
                    A.extend(-sgn*(bl@val[row]))
                    ref_gap=np.array([abs(refz(q)-h) for q,h in zip(pts,ob)])
                    # Hold strictly off skin except where it actually meets the fixed rim.
                    # The old certified cap gives the local clearance scale.
                    gap=np.minimum(5.e-5,.15*ref_gap)
                    b.extend(sgn*(bl@fixed[row]-ob)-gap+np.where(ref_gap<1e-9,2.e-11,0.))
        if not tested:raise FAIL('no independent source clearance constraints')
        F2=np.vstack((f,F))
        A0=list(A); b0=list(b)
        trials=[]; rows_added=0; accepted=False
        for settings in ({},{"min_ratio":1.35},{"min_ratio":1.10}):
          A=list(A0); b=list(b0); added=0
          for retry in range(3):
            try:
                fit=linprog([0.,0.,0.,1.],A_ub=np.asarray(A),b_ub=np.asarray(b),
                    bounds=[(-.38,.38),(-.38,.38),(-.5,.5),(0.,1.)],method='highs',
                    options=dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
                if not fit.success:raise FAIL('no feasible plane preserving collision corridor, volume and rest clearance')
                norm_rc=UV[n:]@axes[:2]+(feature[n:]@fit.x[:3])[:,None]*axes[2]
                V=np.vstack((W,norm_rc))
                projection(V,F,axes.T)
                mesher=lambda u,g:_tetgen_preserving_cap(u,g,settings)
                U,TT,_,_,meta=core.tetgen_exact_boundary(V,F2,core.Config(allow_proxy=False,collision_repair='strict'),mesher)
                Xu=U*rng+origin
                Xu[:n]=v
                ratios=core.native_rest_ratios(Xu,TT,rest_translation,scaling=rest_scaling)
                if ratios.min()<core.CANDIDATE_REST_FLOOR:
                    add=_rest_refit_halfspaces(U,TT,n,UV,feature,axes,ratios)
                    if retry==2 or not add:core.check_native_rest(Xu,TT,rest_translation,scaling=rest_scaling)
                    A.extend(a for a,_ in add);b.extend(vv for _,vv in add)
                    added+=len(add)
                    continue
                native_rest=core.check_native_rest(Xu,TT,rest_translation,scaling=rest_scaling)
                rows_added=added; accepted=True
                break
            except (GeometryError,ValueError,np.linalg.LinAlgError) as exc:
                trials.append(str(exc));break
          if accepted:break
        if not accepted:raise FAIL('no rest-safe constrained tetrahedralization: '+str(trials))
        if trusted_winding(W,f):
            from .geometry import boundary
            side_check(boundary(TT),f)
        Y=(Xu-origin)/rng
        bv,stats=core.validate_tets(Y,TT)
        if abs(stats['volume_normalized']/volume-1.)>thickness_rtol+1e-9:raise FAIL('closed volume leaves accepted range')
        if parent is not None:contain=parent.check(Xu,TT)
        else:contain={'status':'open or no external mother supplied'}
        rec=dict(width=w, plane=fit.x[:3].tolist(), reference_volume_m3=volume*rng**3, volume_m3=stats['volume_normalized']*rng**3,
                 fractional_volume_error=stats['volume_normalized']/volume-1., minimum_tet_quality=stats["min_quality"],
                 clearance_pairs=tested, skipped_negligible_projection=omitted, native_rest_condition=native_rest,native_rest_refit_rows=rows_added,
                 exact_source_preserved=bool(np.array_equal(Xu[:n],v)), parent=contain,
                 prior_attempts=errors, **inf)
        return Design(Xu,TT,F,rec)
      except (GeometryError,np.linalg.LinAlgError,ShapelyError) as exc:
        errors.append({'width':w,'reason':str(exc)})
    raise FAIL('no safe adaptive planar disk: '+str(errors))



"""Geometry-only diagnostics. Accept generated cap faces from the in-memory build."""
import numpy as np
def planar_metrics(vertices,faces,basis=None):
    x=np.asarray(vertices,dtype=np.float64)
    ids=np.asarray(faces)
    T=x[ids]
    if basis is not None:T=T@np.asarray(basis,dtype=np.float64).T
    weight=np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1)/2
    if not len(T) or not np.isfinite(T).all() or (weight<=0).any():
        raise ValueError('need positive finite cap triangles')
    bary=(np.ones((3,3),dtype=float)+3*np.eye(3))/6.
    samples=np.einsum('ia,faj->fij',bary,T).reshape(-1,3)
    w=np.repeat(weight/3,3)
    center=np.average(samples,axis=0,weights=w)
    Z=samples-center
    h=(Z.T*(w/w.sum()))@Z
    val,vec=np.linalg.eigh(h)
    n=vec[:,0]
    if n[np.argmax(abs(n))]<0:n=-n
    dist=np.abs(Z@n);idx=np.argsort(dist)
    order=np.searchsorted(np.cumsum(w[idx]),.95*w.sum())
    # Whole bottom triangles only, not original skin. Rim still bounds maximum.
    return dict(area_m2=float(w.sum()),
                rms_mm=float(np.sqrt(w@(dist*dist)/w.sum()))*1e3,
                area_quadrature_p95_mm=float(dist[idx[order]])*1e3,
                max_mm=float(np.max(abs((T-center)@n)))*1e3,
                normal=n.tolist(),fit_center=center.tolist())



from copy import deepcopy
from dataclasses import replace
from .collision import prepare
from .._intersection_ import check_self_intersection

def _suggest_for_v3(world,faces,reference,cfg):
    """Return a NEW verified Result, or raise (caller retains exact reference).
    A valid older direct cap, ordinary thickness and other solver domains are
    never sent here. Single-island only, with original-facet collision identity.
    """
    r=reference
    if (not r.metadata["native_surface"] or not r.metadata["source_collision_valid"]
        or len(r.metadata["components"])!=1):
        raise FAIL('adaptive plane requires one certified original-surface V3 island')
    part=r.metadata["components"][0]
    if part["route"] not in ("nonplanar_cap_alternate_tetgen","planar_cap_alternate_tetgen"):
        raise FAIL('adaptive plane is only offered after the rare V3 constrained route')
    ids=r.source_vertex_ids
    inv=np.full(len(r.vertices),-1,dtype=int)
    inv[r.map_indices[:,0]]=np.arange(len(ids))
    ref_index=r.boundary_is_original
    old_lid=inv[r.boundary_faces[~ref_index]]
    if np.any(old_lid<0):raise FAIL('V3 reference is not an original-rim-only cap')
    f_orig=inv[r.boundary_faces[ref_index]]
    slot_src_index=r.boundary_source_face_index[ref_index]
    if (np.any(f_orig<0) or len(f_orig)!=len(r.source_faces)
        or not np.array_equal(np.sort(f_orig,axis=1),np.sort(r.source_faces[slot_src_index],axis=1))):
        raise FAIL('V3 source facets do not map back to exact authoring triangles')
    parent=ParentDomain(world,faces,cfg) if r.metadata['mother_context']=='closed_parent' else None
    V=world[ids]
    patch=plane_mesh(V,f_orig,old_lid,parent=parent,rest_translation=cfg.native_rest_translation,rest_scaling=cfg.native_rest_scaling)
    before=planar_metrics(V,old_lid)
    after=planar_metrics(patch.xyz,patch.cap)
    if after['rms_mm']>=before['rms_mm'] or after['area_quadrature_p95_mm']>before['area_quadrature_p95_mm']:
        raise FAIL('whole-cap plane fit not improved; keep V3')
    # Cross-check added cap against all supplied connected mother faces. If
    # the caller splits independently owned components, other Solid islands
    # are still checked together later by _validate_volumes. An audit/budget
    # refusal is a deterministic return to untouched V3.
    n=len(V);num=len(world)
    gm=np.r_[ids,np.arange(num,num+len(patch.xyz)-n)]
    whole=np.vstack((world,patch.xyz[n:]))
    ss=np.vstack((faces,gm[patch.cap]))
    old_only=np.r_[np.ones(len(faces),bool),np.zeros(len(patch.cap),bool)]
    hits=check_self_intersection(whole,ss,is_collider=old_only)
    hits=[(i,j) for i,j in hits if i>=len(faces) or j>=len(faces)]
    if hits:raise FAIL(f'{len(hits)} intersections with supplied mother surface; keep V3')
    scale=r.metadata['normalization_scale']
    b,stat=core.validate_tets((patch.xyz-V.mean(0))/scale,patch.tets,cfg.min_quality)
    ox={tuple(row):i for i,row in enumerate(np.sort(r.source_faces,axis=1))}
    source_idx=np.asarray([ox.get(tuple(k),-1) for k in np.sort(b,axis=1)],dtype=int)
    mask=source_idx>=0
    if (np.count_nonzero(mask)!=len(r.source_faces) or
      not np.array_equal(np.sort(source_idx[mask]),np.arange(len(r.source_faces)))):
        raise FAIL('temporal mesh no longer has all of the original source triangles')
    if {tuple(q) for q in np.sort(b[~mask],axis=1)}!={tuple(q) for q in np.sort(patch.cap,axis=1)}:
        raise FAIL('volume boundary is not the validated planar cap')
    contact=np.zeros(len(b),bool)
    contact[mask]=r.source_collision_enabled[source_idx[mask]]
    mi,mw=core.direct_map(n)
    m=deepcopy(r.metadata)
    q=m['components'][0];existing=q['route']
    q.update(stat)
    q.update(route='nonplanar_cap_adaptive_planes_tetgen',reference_route=existing,
             physical_vertex_range=[0,len(patch.xyz)],volume=patch.record['volume_m3'],
             min_tet_volume=stat['min_tet_volume_normalized']*scale**3,
             parent_containment=patch.record['parent'],reference_cap_plane=before,new_cap_plane=after,
             adaptive_cap=patch.record,generated_mother_intersections=0)
    q['trace'].append({'route':q['route'],'status':'accepted','reference_route':existing})
    m.update(volume=q['volume'],embedding_error_world=0.)
    updated=replace(r,vertices=patch.xyz,tets=patch.tets,boundary_faces=b,boundary_is_original=mask,
                 boundary_source_face_index=source_idx,boundary_collision_enabled=contact,
                 map_indices=mi,map_weights=mw,metadata=m)
    out=prepare(updated,cfg)
    if (not np.array_equal(out.collision_vertices,r.collision_vertices)
        or not np.array_equal(out.collision_faces,r.collision_faces)
        or not np.array_equal(out.collision_enabled,r.collision_enabled)):
        raise FAIL('original collision skin differs from V3')
    return out



def suggest_for_v3(world,faces,reference,cfg):
    """Normalize only GEOS-specific failures on the optional path."""
    try:
        return _suggest_for_v3(world,faces,reference,cfg)
    except ShapelyError as exc:
        raise FAIL("adaptive planar geometry backend refused: "+str(exc)) from exc
