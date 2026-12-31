// Pressure-only triangles are never appended to the physical mesh.
use crate::{args::ProgramArgs, data::DataSet};
use na::{Matrix3xX, Vector3};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::{BTreeMap, BTreeSet}, path::Path};
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Component {
    pub shell_faces: Vec<usize>,
    pub caps: Vec<[usize; 3]>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Caps {
    pub version: u32,
    pub components: Vec<Component>,
}
const MARKER: &str = "shell_pressure_caps_binding_v1.json";
fn error(s: &str) -> String { format!("SHELL_PRESSURE_CAPS_INVALID: {s}") }
pub fn load(args: &ProgramArgs) -> Result<Option<Caps>, String> {
    let path = Path::new(&args.path).join("bin/shell_pressure_caps_v1.json");
    let result = if path.exists() {
        let raw = std::fs::read(path).map_err(|e| error(&e.to_string()))?;
        let c: Caps = serde_json::from_slice(&raw).map_err(|e| error(&e.to_string()))?;
        if c.version != 1 || c.components.is_empty() { return Err(error("version or empty components")); }
        Some(c)
    } else {
        if args.require_shell_pressure_caps_v1 {return Err(error("required sidecar missing"));}
        None
    };
    if args.load > 0 {
        let marker = Path::new(&args.output).join(MARKER);
        match (&result, marker.exists()) {
            (Some(c), true) => {
                let raw=std::fs::read_to_string(marker).map_err(|e|error(&e.to_string()))?;
                let saved:serde_json::Value=serde_json::from_str(&raw).map_err(|e|error(&e.to_string()))?;
                if saved["caps_sha256"].as_str()!=Some(c.digest().as_str()) {
                    return Err(error("checkpoint pressure-cap geometry differs"));
                }
            }
            (None,false) => {}
            _ => return Err(error("checkpoint cap binding missing or removed")),
        }
    }
    Ok(result)
}
type Edge = (usize, usize);
fn edge(a:usize,b:usize)->(Edge,bool) { ((a.min(b),a.max(b)),a<b) }
fn edges(t:[usize;3])->[(Edge,bool);3] { [edge(t[0],t[1]),edge(t[1],t[2]),edge(t[2],t[0])] }
fn key(mut t:[usize;3])->[usize;3] {t.sort_unstable();t}
type V = Vector3<f64>;
fn pos(x:&Matrix3xX<f32>, i:usize)->V {x.column(i).map(|v| f64::from(v))}
fn nondeg(x:&Matrix3xX<f32>,t:[usize;3])->bool {
    let (a,b,c)=(pos(x,t[0]),pos(x,t[1]),pos(x,t[2]));
    let u=b-a;let v=c-a;
    let scale=u.norm_squared().max(v.norm_squared()).max((u-v).norm_squared());
    let area=u.cross(&v).norm_squared();
    area.is_finite() && scale>0.0 && area>scale*scale*1e-24
}
// Exact shared features are allowed. Proper crossings, coplanar overlap,
// and ambiguous non-shared endpoint contacts are rejected on the initial pose.
// Host f64 geometry validation only; no f64 in device kernels.
fn intersects(x:&Matrix3xX<f32>, a:[usize;3], b:[usize;3])->bool {
    let p=a.map(|i|pos(x,i));let q=b.map(|i|pos(x,i));
    for k in 0..3 {
        if p.iter().map(|v|v[k]).fold(f64::NEG_INFINITY,f64::max)<q.iter().map(|v|v[k]).fold(f64::INFINITY,f64::min)
        || q.iter().map(|v|v[k]).fold(f64::NEG_INFINITY,f64::max)<p.iter().map(|v|v[k]).fold(f64::INFINITY,f64::min){return false;}
    }
    let shared:Vec<usize>=a.iter().copied().filter(|i|b.contains(i)).collect();
    let scale=p.iter().chain(q.iter()).map(|v|(*v-p[0]).norm()).fold(0.0,f64::max);
    let tol=scale*1e-11;
    let allowed=|r:V| {
        if shared.iter().any(|&i|(r-pos(x,i)).norm()<=tol){return true;}
        if shared.len()==2 {
            let i=pos(x,shared[0]);let j=pos(x,shared[1]);let d=j-i;
            let s=(r-i).dot(&d)/d.norm_squared();
            return s>=0.0&&s<=1.0&&(r-i-d*s).norm()<=tol;
        }
        false
    };
    let cross=|u:[V;3],v:[V;3]| {
        let n=(v[1]-v[0]).cross(&(v[2]-v[0])).normalize();
        let d=u.map(|r| (r-v[0]).dot(&n));
        let inside=|r:V| (0..3).all(|i|n.dot(&(v[(i+1)%3]-v[i]).cross(&(r-v[i]))) >= -tol*scale);
        for i in 0..3 {
            let j=(i+1)%3;
            if d[i].abs()<=tol && inside(u[i]) && !allowed(u[i]) {return true;}
            if (d[i]>tol&&d[j]< -tol)||(d[i]< -tol&&d[j]>tol) {
                let r=u[i]+(u[j]-u[i])*(d[i]/(d[i]-d[j]));
                if inside(r)&&!allowed(r){return true;}
            }
        }
        // For coplanar edges detect proper interior crossings of opposing
        // segments (including the case with no vertices inside either triangle).
        if d.iter().all(|z|z.abs()<=tol) {
            for i in 0..3 {for j in 0..3 {
                let (r,s)=(u[i],u[(i+1)%3]);let (t,w)=(v[j],v[(j+1)%3]);
                let e=s-r;let f=w-t;let z=n.dot(&e.cross(&f));
                if z.abs()<=tol*scale {continue;}
                let alpha=n.dot(&(t-r).cross(&f))/z;
                let beta=n.dot(&(t-r).cross(&e))/z;
                if (0.0..=1.0).contains(&alpha)&&(0.0..=1.0).contains(&beta)&&!allowed(r+e*alpha){return true;}
            }}
        }
        false
    };
    cross(p,q)||cross(q,p)
}
impl Caps {
    pub fn digest(&self)->String {
        let bytes=serde_json::to_vec(self).expect("cap serialization");
        format!("{:x}",Sha256::digest(bytes))
    }
    fn checkpoint_binding(&self,data:&DataSet)->Result<serde_json::Value,String>{
        let mut hash=Sha256::new();
        // Includes original physical face topology and the actual fixed CSR --
        // no state/pressure bytes, so allowed pressure animation is not sealed away.
        hash.update(data.shell_face_count.to_le_bytes());
        hash.update(data.vertex.curr.size.to_le_bytes());
        hash.update(data.mesh.mesh.face.size.to_le_bytes());
        for tri in data.mesh.mesh.face.as_slice(){for i in tri.iter(){hash.update(i.to_le_bytes());}}
        let table=&data.fixed_index_table;
        hash.update(table.size.to_le_bytes());hash.update(table.nnz.to_le_bytes());
        if table.offset.is_null()||table.data.is_null(){return Err(error("actual CSR missing"));}
        unsafe {
            for &i in std::slice::from_raw_parts(table.offset,table.size as usize+1){hash.update(i.to_le_bytes());}
            for &i in std::slice::from_raw_parts(table.data,table.nnz as usize){hash.update(i.to_le_bytes());}
        }
        let transpose=&data.transpose_table;
        hash.update(transpose.size.to_le_bytes());hash.update(transpose.nnz.to_le_bytes());
        if transpose.offset.is_null()|| (transpose.nnz>0&&transpose.data.is_null()){return Err(error("actual CSR transpose missing"));}
        unsafe {
            for &i in std::slice::from_raw_parts(transpose.offset,transpose.size as usize+1){hash.update(i.to_le_bytes());}
            if transpose.nnz>0{
                for pair in std::slice::from_raw_parts(transpose.data,transpose.nnz as usize){for i in pair.iter(){hash.update(i.to_le_bytes());}}
            }
        }
        Ok(serde_json::json!({"caps_sha256":self.digest(),"topology_csr_sha256":format!("{:x}",hash.finalize())}))
    }
    pub fn intrinsic_binding(&self,data:&DataSet)->Result<String,String>{
        let binding=self.checkpoint_binding(data)?;
        Ok(format!("{:x}",Sha256::digest(serde_json::to_vec(&binding).map_err(|e|error(&e.to_string()))?)))
    }
    pub fn bind_checkpoint(&self,output:&str,data:&DataSet,resuming:bool)->Result<(),String>{
        let binding=self.checkpoint_binding(data)?;
        let path=Path::new(output).join(MARKER);
        if resuming {
            let saved:serde_json::Value=serde_json::from_slice(&std::fs::read(path).map_err(|e|error(&e.to_string()))?).map_err(|e|error(&e.to_string()))?;
            if saved!=binding{return Err(error("checkpoint physical topology or fixed CSR changed"));}
        } else {
            std::fs::write(path,serde_json::to_vec(&binding).unwrap()).map_err(|e|error(&e.to_string()))?;
        }
        Ok(())
    }
    pub fn clear_marker(output:&str)->Result<(),String>{
        let p=Path::new(output).join(MARKER);
        if p.exists(){ std::fs::remove_file(p).map_err(|e|error(&e.to_string()))?;}
        Ok(())
    }
    pub fn triangles(&self)->impl Iterator<Item=&[usize;3]> {
        self.components.iter().flat_map(|c|c.caps.iter())
    }
    pub fn validate(&self, x:&Matrix3xX<f32>, tri:&Matrix3xX<usize>, count:usize) -> Result<(),String> {
        if count>tri.ncols(){return Err(error("shell prefix exceeds mesh"));}
        let physical:Vec<[usize;3]>=tri.column_iter().map(|f|[f[0],f[1],f[2]]).collect();
        if physical.iter().flatten().any(|&i|i>=x.ncols()){return Err(error("physical vertex out of range"));}
        let mut all=BTreeMap::<Edge,Vec<(usize,bool)>>::new();
        let mut vertex_use=BTreeMap::<usize,BTreeSet<usize>>::new();
        for (i,&f) in physical[..count].iter().enumerate(){
            for v in f {vertex_use.entry(v).or_default().insert(i);}
            for (e,d) in edges(f){all.entry(e).or_default().push((i,d));}
        }
        let mut claimed=BTreeSet::new();
        let mut unique:BTreeSet<_>=physical[..count].iter().copied().map(key).collect();
        
        for c in &self.components {
            let rows:BTreeSet<_>=c.shell_faces.iter().copied().collect();
            if rows.is_empty()||rows.len()!=c.shell_faces.len()||c.caps.is_empty()||rows.iter().any(|&i|i>=count||!claimed.insert(i)){
                return Err(error("bad/duplicate original shell row"));
            }
            let mut work=vec![*rows.iter().next().unwrap()];let mut reached=BTreeSet::new();
            let mut boundary=BTreeMap::new();
            let mut closure=BTreeMap::<Edge,Vec<bool>>::new();
            let mut linked=BTreeMap::<usize,Vec<Edge>>::new();
            let mut volume=0.0;
            let first=physical[*rows.iter().next().unwrap()][0];
            if first>=x.ncols() {return Err(error("invalid original vertex"));}
            let center=pos(x,first);
            while let Some(i)=work.pop() {
                if !reached.insert(i){continue;}
                let f=physical[i];
                if f.iter().any(|v|*v>=x.ncols())||!nondeg(x,f){return Err(error("invalid original pressure face"));}
                if f.iter().any(|v|vertex_use[v].iter().any(|j|!rows.contains(j))){return Err(error("edge-disconnected shell components share a vertex"));}
                for (e,d) in edges(f){
                    let adj=&all[&e];
                    if adj.len()>2||adj.iter().any(|(j,_)|!rows.contains(j)){return Err(error("component omits adjacent shell or nonmanifold edge"));}
                    if adj.len()==1 {boundary.insert(e,d);}
                    else {let (j,other)=adj.iter().find(|(j,_)|*j!=i).copied().ok_or_else(||error("repeated face edge"))?;
                        if d==other{return Err(error("inconsistent original orientation"));}
                        work.push(j);}
                }
            }
            if reached!=rows||boundary.is_empty(){return Err(error("not one complete open shell component"));}
            let allowed:BTreeSet<_>=boundary.keys().flat_map(|&(i,j)|[i,j]).collect();
            let mut degree=BTreeMap::<usize,usize>::new();
            for &(i,j) in boundary.keys(){*degree.entry(i).or_default()+=1;*degree.entry(j).or_default()+=1;}
            if degree.values().any(|&n|n!=2){return Err(error("boundary is not simple loops"));}
            let mut cap_edges=BTreeMap::<Edge,Vec<bool>>::new();
            let mut caps_seen=Vec::new();
            for &t in &c.caps {
                if t.iter().any(|v|!allowed.contains(v))||!unique.insert(key(t))||!nondeg(x,t){return Err(error("cap invalid, repeated, or non-boundary vertex"));}
                for (e,d) in edges(t){cap_edges.entry(e).or_default().push(d);}
                for &i in &rows {if intersects(x,t,physical[i]){return Err(error("cap intersects physical mesh"));}}
                for &f in &caps_seen {if intersects(x,t,f){return Err(error("cap intersections"));}}
                caps_seen.push(t);
            }
            for (&e,&d) in &boundary {if cap_edges.get(&e).map(Vec::as_slice)!=Some(&[!d]){return Err(error("boundary cap does not reverse its source edge"));}}
            for (e,d) in &cap_edges {
                if !boundary.contains_key(e) && (all.contains_key(e)||d.len()!=2||d[0]==d[1]) {return Err(error("cap extra edge or incompatible orientation"));}
            }
            for t in rows.iter().map(|&i|physical[i]).chain(c.caps.iter().copied()){
                for (e,d) in edges(t){closure.entry(e).or_default().push(d);}
                for i in 0..3 {linked.entry(t[i]).or_default().push(edge(t[(i+1)%3],t[(i+2)%3]).0);}
                let p=t.map(|i|pos(x,i)-center);volume+=p[0].dot(&p[1].cross(&p[2]))/6.0;
            }
            if closure.values().any(|d|d.len()!=2||d[0]==d[1])||!volume.is_finite()||volume<=0.0{
                return Err(error("not a closed outward pressure surface"));
            }
            for link in linked.values(){
                let mut adj=BTreeMap::<usize,Vec<usize>>::new();
                for &(i,j) in link{adj.entry(i).or_default().push(j);adj.entry(j).or_default().push(i);}
                if adj.values().any(|v|v.len()!=2){return Err(error("nonmanifold vertex links"));}
                let mut seen=BTreeSet::new();let mut stack=vec![*adj.keys().next().unwrap()];
                while let Some(v)=stack.pop(){if seen.insert(v){stack.extend(&adj[&v]);}}
                if seen.len()!=adj.len(){return Err(error("disconnected vertex link"));}
            }
        }
        Ok(())
    }
    pub fn pressures(&self,props:&[crate::data::FaceProp],params:&[crate::data::FaceParam])->Result<Vec<f32>,String>{
        let mut result=Vec::new();
        for c in &self.components{
            let mut pressure=None;
            for &i in &c.shell_faces{
                let prop=props.get(i).ok_or_else(||error("source face missing"))?;
                let material=params.get(prop.param_index as usize).ok_or_else(||error("source face param missing"))?;
                if material.model==crate::data::Model::Pdrd{return Err(error("rigid source face"));}
                let p=material.pressure;
                if !p.is_finite()||p<0.0||pressure.is_some_and(|old|old!=p){return Err(error("all original faces in the component must have identical finite nonnegative pressure"));}
                if p>0.0 && !prop.fixed && (prop.rest_excluded||prop.collider){return Err(error("free source face is excluded from physical pressure assembly"));}
                pressure=Some(p);
            }
            result.extend(std::iter::repeat(pressure.ok_or_else(||error("empty source component"))?).take(c.caps.len()));
        }
        Ok(result)
    }
}

/// The pressure shell topology is immutable throughout a run, unlike the
/// current staged material/constraint records. Cache its real edge components
/// only when pressure is present. Closed legacy shells do not enter the cap path.
#[derive(Debug)]
pub(crate) struct OpenShellTopology {
    components:Vec<Vec<usize>>,
    face_count:usize,
}
impl OpenShellTopology {
    pub fn new(faces:&[[usize;3]],count:usize)->Result<Self,String>{
        if count>faces.len(){return Err(error("shell prefix exceeds effective physical mesh"));}
        let mut edge_rows=BTreeMap::<Edge,Vec<usize>>::new();
        for (i,&tri) in faces[..count].iter().enumerate(){
            for (e,_) in edges(tri){edge_rows.entry(e).or_default().push(i);}
        }
        let mut seen=vec![false;count];let mut components=Vec::new();
        for i in 0..count{
            if seen[i]{continue;}
            let mut stack=vec![i];let mut rows=Vec::new();let mut open=false;
            while let Some(j)=stack.pop(){
                if seen[j]{continue;}
                seen[j]=true;rows.push(j);
                for (e,_) in edges(faces[j]){
                    let adj=&edge_rows[&e];
                    open|=adj.len()!=2;
                    for &k in adj{if !seen[k]{stack.push(k);}}
                }
            }
            if open{rows.sort_unstable();components.push(rows);}
        }
        Ok(Self{components,face_count:count})
    }
    pub fn from_dataset(data:&DataSet)->Result<Self,String>{
        let faces:Vec<_>=data.mesh.mesh.face.as_slice().iter().map(|f|[f[0] as usize,f[1] as usize,f[2] as usize]).collect();
        Self::new(&faces,data.shell_face_count as usize)
    }
    pub fn check(&self,caps:Option<&Caps>,props:&[crate::data::FaceProp],params:&[crate::data::FaceParam])->Result<(),String>{
        if props.len()<self.face_count{return Err(error("effective shell prop count"));}
        let declared:BTreeSet<Vec<usize>>=caps.into_iter().flat_map(|c|c.components.iter()).map(|c|{let mut r=c.shell_faces.clone();r.sort_unstable();r}).collect();
        let registered:BTreeSet<_>=self.components.iter().cloned().collect();
        if !declared.is_subset(&registered){return Err(error("declared cap is not a complete actual open shell component"));}
        let mut required=BTreeSet::new();
        let mut declared_active=BTreeSet::new();
        for rows in &self.components{
            let mut pressure=None;let mut active=false;let mut inconsistent=false;
            for &i in rows{
                let prop=&props[i];
                let p=params.get(prop.param_index as usize).ok_or_else(||error("effective pressure material index"))?.pressure;
                if !p.is_finite()||p<0.0{return Err(error("invalid effective shell pressure"));}
                active|=p>0.0;
                inconsistent|=pressure.is_some_and(|old|old!=p);
                pressure=Some(p);
            }
            if active{
                if inconsistent{return Err(error("open pressure component must have one effective pressure"));}
                required.insert(rows.clone());
                if declared.contains(rows){declared_active.insert(rows.clone());}
            }
        }
        // A registered component at zero pressure contributes nothing and may
        // later reactivate. A newly positive unregistered open component has
        // no correct CSR / closed volume: require fresh Build, never infer it.
        if required!=declared_active{
            return Err(error("positive open shell requires a complete pressure-cap record and pre-registered CSR; rebuild the scene"));
        }
        Ok(())
    }
}

fn validate_binding(current:Option<&str>,accepted_binding:Option<&str>)->Result<(),String>{
    if current!=accepted_binding{
        return Err(error("immutable State pressure-cap binding missing or differs; rebuild; do not resume"));
    }
    Ok(())
}
pub fn validate_resume(caps:Option<&Caps>,data:&DataSet,accepted_binding:Option<&str>)->Result<(),String>{
    let current=caps.map(|c|c.intrinsic_binding(data)).transpose()?;
    validate_binding(current.as_deref(),accepted_binding)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tetra() -> (Matrix3xX<f32>, Matrix3xX<usize>, Caps) {
        // Missing outward base (0,2,1); three original physical triangles.
        let x=Matrix3xX::from_columns(&[
            Vector3::new(0.,0.,0.),Vector3::new(1.,0.,0.),
            Vector3::new(0.,1.,0.),Vector3::new(0.,0.,1.),
            // Independent obstacle crosses only the virtual base, not the
            // original faces. It is not part of the pressure volume boundary.
            Vector3::new(0.2,0.2,-0.1),Vector3::new(0.3,0.2,0.1),Vector3::new(0.2,0.3,0.1),
        ]);
        let f=Matrix3xX::from_columns(&[
            Vector3::new(0,1,3),Vector3::new(1,2,3),Vector3::new(2,0,3),Vector3::new(4,5,6),
        ]);
        let caps=Caps{version:1,components:vec![Component{shell_faces:vec![0,1,2],caps:vec![[0,2,1]]}]};
        (x,f,caps)
    }
    #[test] fn shell_pressure_caps_tetra_with_independent_obstacle() {
        let (x,f,caps)=tetra();
        caps.validate(&x,&f,4).unwrap();
        // A non-SHELL (tet/rigid surface) may be welded to exactly the
        // same rim triangle. Its physical face remains separate and is
        // not an ingredient of this shell's oriented pressure closure.
        let mut all=Matrix3xX::zeros(5);
        all.columns_mut(0,4).copy_from(&f);
        all.set_column(4,&Vector3::new(0,2,1));
        caps.validate(&x,&all,4).unwrap();
        // A second physical SHELL through a vertex is nonmanifold.
        all.set_column(3,&Vector3::new(0,4,5));
        assert!(caps.validate(&x,&all,4).is_err());
    }
    #[test] fn effective_pressure_600_zero_300_and_open_coverage() {
        use crate::data::{FaceProp,FaceParam};
        let (_,_,mut caps)=tetra();
        // Two independent open shells: complete edge components, one live
        // record each. Both use the staged effective pressure values.
        let faces=[[0,1,3],[1,2,3],[2,0,3],[4,5,7],[5,6,7],[6,4,7]];
        let topology=OpenShellTopology::new(&faces,6).unwrap();
        caps.components.push(Component{shell_faces:vec![3,4,5],caps:vec![[4,6,5]]});
        let mut props=vec![FaceProp::default();6];
        for p in &mut props[3..]{p.param_index=1;}
        let mut params=vec![FaceParam::default();2];
        for value in [600.0,0.0,300.0]{
            params[0].pressure=value;params[1].pressure=value;
            topology.check(Some(&caps),&props,&params).unwrap();
            assert_eq!(caps.pressures(&props,&params).unwrap(),vec![value;2]);
        }
        let mut missing=caps.clone();missing.components.pop();
        assert!(topology.check(Some(&missing),&props,&params).is_err());
        assert!(topology.check(None,&props,&params).is_err());
        params[0].pressure=0.;params[1].pressure=0.;
        assert!(topology.check(None,&props,&params).is_ok());
        params[1].pressure=300.;
        assert!(topology.check(Some(&missing),&props,&params).is_err());
        // Active source excluded by rest/collider cannot be closed by a lid alone.
        props[3].rest_excluded=true;
        assert!(caps.pressures(&props,&params).is_err());
        props[3].fixed=true;
        assert!(caps.pressures(&props,&params).is_ok());
    }
    #[test] fn immutable_binding_requires_caps_even_when_both_external_files_are_missing(){
        let d="a".repeat(64);
        assert!(validate_binding(None,Some(&d)).is_err());
        assert!(validate_binding(Some(&d),None).is_err());
        assert!(validate_binding(None,None).is_ok());
        assert!(validate_binding(Some(&d),Some(&d)).is_ok());
    }
    #[test] fn shell_pressure_caps_reject_bad_topology() {
        let (x,f,caps)=tetra();
        let mut bad=caps.clone();bad.components[0].caps[0]=[0,1,2];
        assert!(bad.validate(&x,&f,4).is_err());
        let mut bad=caps.clone();bad.components[0].caps[0]=[0,2,4];
        assert!(bad.validate(&x,&f,4).is_err());
        let mut bad=caps.clone();bad.components[0].shell_faces.pop();
        assert!(bad.validate(&x,&f,4).is_err());
        let mut bad=caps.clone();bad.components[0].caps.push([0,2,1]);
        assert!(bad.validate(&x,&f,4).is_err());
        let mut bad=caps.clone();bad.components[0].shell_faces.push(3);
        assert!(bad.validate(&x,&f,4).is_err());
    }
}
