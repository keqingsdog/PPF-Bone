import bpy
from ..i18n import ensure_shower1_rna_name as _s1_rna_name
from pathlib import Path
import numpy as np
from .mixed_topology import partition_mixed_regions
from .export_payload import export_payload
from . import integration as mode
from .drivers import sample_rigid_drives, at_start, snapshot
from . import jobs
from .authoring import CLASSES as AUTHORING_CLASSES

# Local deployments may set only this constant. Never change the standard Solver Path.
DEFAULT_MIXED_EXECUTABLE = ""
STATIC_GROUP = "PPF Static"
SHELL_ATTR = "ppf_shell"

def topology_from_object(obj, cell_file, *, element_params=None):
    if obj is None or obj.type != 'MESH' or obj.mode != 'OBJECT' or len(obj.modifiers):
        raise ValueError("请选择无修改器的网格，切回物体模式后导出")
    mesh=obj.data
    source=np.array([tuple(v.co) for v in mesh.vertices],dtype=np.float64)
    with np.load(cell_file,allow_pickle=False) as f:
        tets=f["tetrahedra"]
        tet_slots = f["ppf_solid_slot"] if "ppf_solid_slot" in f else None
        local=np.asarray(f["vertices"],dtype=np.float64)
        has_surface_mapping="surface_vertex_ids" in f
        surface_ids=(np.asarray(f["surface_vertex_ids"]) if has_surface_mapping
                     else np.arange(len(source),dtype=np.int64))
        explicit_static=np.asarray(f["static_cell_mask"]) if "static_cell_mask" in f else None
        fixed_faces=f["fixed_surface_faces"] if "fixed_surface_faces" in f else ()
        fixed_ids=f["fixed_surface_vertices"] if "fixed_surface_vertices" in f else ()
        drives=[]
        import re
        idx={int(k.rsplit("_",1)[1]) for k in f.files
             if re.fullmatch(r"pin_(ids|times|targets)_[0-9]+",k)}
        if len(idx)>32 or idx!=set(range(len(idx))):
            raise ValueError("驱动组必须从 0 起连续编号，最多 32 组")
        for i in range(len(idx)):
            ids=f[f"pin_ids_{i}"]; times=f[f"pin_times_{i}"]; targets=f[f"pin_targets_{i}"]
            if targets.ndim!=3 or targets.shape[-1]!=3 or targets.dtype.kind not in "iuf":
                raise ValueError("驱动目标必须是三维坐标")
            drives.append((ids,times,targets))

    if local.ndim!=2 or local.shape[1]!=3 or not np.isfinite(local).all():
        raise ValueError("体网格顶点不是有效三维坐标")
    if (surface_ids.shape!=(len(source),) or surface_ids.dtype.kind not in "iu"
        or len(np.unique(surface_ids))!=len(source)
        or (len(surface_ids) and (surface_ids.min()<0 or surface_ids.max()>=len(local)))
        or (not has_surface_mapping and len(local)!=len(source))
        or not np.allclose(local[surface_ids],source,atol=1e-7,rtol=0)):
        raise ValueError("体网格与当前 Blender 表面顶点不匹配")
    if tets.ndim!=2 or tets.shape[1]!=4 or tets.dtype.kind not in "iu" or (tets.size and (tets.min()<0 or tets.max()>=len(local))):
        raise ValueError("四面体索引无效")
    w=np.asarray(obj.matrix_world,dtype=float)
    if abs(np.linalg.det(w[:3,:3]))<1e-14:
        raise ValueError("物体变换不可逆")
    coords=local@w[:3,:3].T+w[:3,3]
    sg=obj.vertex_groups.get(STATIC_GROUP)
    is_fixed=np.zeros(len(local),dtype=bool)
    is_fixed[surface_ids]=[sg is not None and any(g.group==sg.index and g.weight>=.999 for g in v.groups) for v in mesh.vertices]
    static=is_fixed[tets].all(axis=1)
    if explicit_static is not None:
        if (explicit_static.shape!=static.shape or explicit_static.dtype.kind not in "biu"
            or np.any((explicit_static!=0)&(explicit_static!=1))):
            raise ValueError("体网格 Static 标签应逐四面体标记 0 或 1")
        static |= explicit_static.astype(bool)
    data=mesh.attributes.get(SHELL_ATTR)
    shell=[]
    mesh.calc_loop_triangles()
    if data is not None:
        if (data.domain,data.data_type)!=('FACE','BOOLEAN'):
            raise ValueError("ppf_shell 必须是面域布尔属性")
        flagged=[val.value for val in data.data]
        shell=[tuple(surface_ids[i] for i in tri.vertices) for tri in mesh.loop_triangles if flagged[tri.polygon_index]]
    pinned=obj.vertex_groups.get("PPF Fixed")
    if pinned is not None:
        tagged=[surface_ids[v.index] for v in mesh.vertices
                if any(g.group==pinned.index and g.weight>=.999 for g in v.groups)]
        fixed_ids=np.unique(np.r_[np.array(fixed_ids,dtype=np.int64),tagged]).astype(np.int64)
    topology=partition_mixed_regions(coords,tets,static,shell,fixed_faces,fixed_ids)
    rods=[]
    tag=mesh.attributes.get("ppf_rod")
    if tag is not None:
        if (tag.domain,tag.data_type)!=('EDGE','BOOLEAN'):
            raise ValueError("ppf_rod 必须是边域布尔属性")
        face_edges={tuple(sorted(key)) for poly in mesh.polygons for key in poly.edge_keys}
        for edge,flag in zip(mesh.edges,tag.data):
            if flag.value:
                if tuple(sorted(edge.vertices)) in face_edges:
                    raise ValueError("Rod 仅支持独立边，可与表面共用端点")
                rods.append(tuple(surface_ids[j] for j in edge.vertices))
    rods=np.asarray(rods,dtype=np.int64).reshape(-1,2)
    rigid=[]
    ra=mesh.attributes.get('ppf_dynamic_rigid')
    if ra is not None:
        if (ra.domain,ra.data_type)!=('FACE','BOOLEAN'):
            raise ValueError("ppf_dynamic_rigid 必须是面域布尔属性")
        rigid=[tuple(surface_ids[i] for i in tri.vertices) for tri in mesh.loop_triangles if ra.data[tri.polygon_index].value]
    rigid=np.asarray(rigid,dtype=np.int64).reshape(-1,3)
    if pinned is not None and np.intersect1d(rigid,tagged).size:
        raise ValueError("动态刚体与 PPF Fixed 冲突，需要锚点请改用 PPF Static")
    # Boundary tags constrain exactly the authored vertices. Do not infer
    # cell ownership, propagate weights or pin a generated volume center.
    boundary=np.flatnonzero(is_fixed)
    if len(boundary):
        from dataclasses import replace
        topology=replace(topology,static_vertices=np.union1d(topology.static_vertices,boundary))
    used=np.unique(np.r_[tets.ravel().astype(np.int64),topology.surface.ravel(),topology.static_vertices,rods.ravel(),rigid.ravel()])
    if len(used)!=len(coords):
        raise ValueError("体网格含有未参与任何单元或约束的孤立点，请清理后再导出")
    visible=[tuple(sorted(surface_ids[i] for i in tri.vertices)) for tri in mesh.loop_triangles]
    native=[tuple(sorted(face)) for face in np.r_[topology.surface,rigid]]
    if len(set(visible))!=len(visible) or set(visible)!=set(native):
        raise ValueError("体网格的外表面与 Blender 网格不一致，请核对三角面和 Shell 分区")
    if element_params is not None and mode.integrated():
        from . import slot_data
        cfg = mode.source_of(obj).s1mix_settings
        tri_ids = [t.polygon_index for t in mesh.loop_triangles if data is not None and flagged[t.polygon_index]]
        rod_ids = [i for i, value in enumerate(tag.data) if value.value] if tag else []
        if tet_slots is None:
            tet_slots = np.zeros(len(tets), dtype=np.int32)
        if tet_slots.shape != (len(tets),) or tet_slots.dtype.kind not in "iu":
            raise ValueError("ppf_solid_slot 应为逐四面体整数编号")
        element_params.update(slot_data.native_rows(cfg, mesh, tri_ids, rod_ids, tet_slots[~static],
                                                  external=cfg.s1mix_cell_mesher == "EXTERNAL"))
    return coords,topology,surface_ids,rods,rigid,[(ids, times, targets@w[:3,:3].T+w[:3,3]) for ids,times,targets in drives]

class PPFMIX_OT_export(bpy.types.Operator):
    bl_idname="s1_mix.export_native"
    bl_label="导出混合解算场景"

    @classmethod
    def poll(cls,context):
        return mode.can_dispatch(context,"run")

    def execute(self, context):
        with at_start(context):
            return self._at_rest(context)

    def _at_rest(self, context):
        scene=context.scene
        cfg=mode.settings(context)
        try:
            if mode.integrated() and any(s.kind == "SHELL" and s.shell_open_base for s in cfg.material_slots):
                # The legacy standalone exporter cannot represent the pressure-only sidecar.
                raise ValueError("Temporary pressure closure requires the normal Transfer and Build path")
            if not cfg.s1mix_cells or not cfg.s1mix_destination:
                raise ValueError("请选择体网格文件和导出目录")
            paths=[Path(bpy.path.abspath(cfg.s1mix_cells)),Path(__file__).parent/'native_template',Path(bpy.path.abspath(cfg.s1mix_destination))]
            if cfg.s1mix_template:
                paths[1]=Path(bpy.path.abspath(cfg.s1mix_template))
            element_params = {}
            x,result,surface_ids,rods,rigid,drives=topology_from_object(context.active_object,paths[0],element_params=element_params)
            from .export_payload import apply_scene_timing
            fps=scene.render.fps/scene.render.fps_base
            frames=scene.frame_end-scene.frame_start
            if not np.isfinite(fps) or fps<1 or frames<1 or frames>=400:
                raise ValueError("帧率须至少为 1，预览范围须为 2 至 400 帧")
            if abs(fps-round(fps))>1e-6:
                raise ValueError("原生混合解算器使用整数帧率，请选 24、30、60 等整数帧率")
            if result.elastic_tets.size and np.isin(result.elastic_tets,result.static_vertices).all():
                raise ValueError("静态分区锁住了所有 Solid 节点")
            capture=snapshot(context,context.active_object)
            drives=sample_rigid_drives(result,surface_ids,capture,drives)
            soft_ids=()
            if cfg.s1mix_soft_plates:
                with np.load(paths[0],allow_pickle=False) as cells:
                    if 'fixed_surface_faces' in cells:
                        soft_ids=np.unique(cells['fixed_surface_faces'])
                shared=np.intersect1d(soft_ids,np.r_[result.static_tets.ravel(),result.elastic_tets.ravel(),result.shell_faces.ravel(),rigid.ravel()])
                if len(shared):
                    raise ValueError("软约束仅用于独立 Static 碰撞面，不能包含共享节点")
            # Stage the entire session, including mappings, on the same
            # volume. A failed validation must not leave a runnable half-scene.
            import tempfile
            target=paths[2]
            if target.exists() or target.is_symlink():
                raise ValueError("请选择尚不存在的新导出目录")
            target.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent,prefix=".ppfmix-") as stage:
                paths[2]=Path(stage)/"session"
                order=export_payload(paths[1],paths[2],result,x,young=cfg.s1mix_young,driven_pins=drives,
                                 solid_density=cfg.s1mix_solid_density if cfg.s1mix_solid_density>0 else None,
                                 shell_young=cfg.s1mix_shell_young,
                                 shell_density=cfg.s1mix_shell_density,shell_bend=cfg.s1mix_shell_bend, soft_ids=soft_ids,
                                 soft_pull=cfg.s1mix_plate_stiffness if cfg.s1mix_soft_plates else 0.0, rod_edges=rods, rigid_faces=rigid, rigid_density=cfg.s1mix_rigid_density,
                                 rod_young=cfg.s1mix_rod_young,rod_density=cfg.s1mix_rod_density,
                                 element_params=element_params)
                apply_scene_timing(paths[2],fps,frames,scene.gravity if scene.use_gravity else (0,0,0))
                np.save(paths[2]/'solver_vertex_to_blender.npy',order)
                np.save(paths[2]/'blender_vertex_to_solver.npy',np.argsort(order)[surface_ids])
                from .rigid_export import needs_weld_solver
                from .static_anchors import needs_anchor_solver
                needs_weld_solver(paths[2])
                needs_anchor_solver(paths[2])
                if target.exists() or target.is_symlink():
                    raise ValueError("导出目录已被占用，请换用新目录")
                token=jobs.store(paths[2],capture,context.active_object)
                paths[2].rename(target)
                jobs.bind(context.active_object,target,token)
        except (ValueError,OSError,KeyError) as e:
            self.report({'ERROR'},str(e))
            return {'CANCELLED'}
        info=f"Static {len(result.static_tets)} / Solid {len(result.elastic_tets)} / Shell {len(result.shell_faces)}"
        if np.intersect1d(rigid,result.static_vertices).size:
            info+=f" / 刚体锚点 {len(np.intersect1d(rigid,result.static_vertices))}"
        self.report({'INFO'},info)
        return {'FINISHED'}

class PPFMIX_OT_mark_region(bpy.types.Operator):
    bl_idname="s1_mix.mark_region"
    bl_label="指定混合分区"
    bl_options={'REGISTER','UNDO'}
    mode: bpy.props.EnumProperty(items=[
        ('STATIC','Static 锚点','按所选顶点加入 PPF Static（权重 1）'),
        ('FIXED','Fixed 固定','固定在初始世界位置，不跟随物体动画'),
        ('CLEAR_POINT','清除点标记','移除显式 Static 和 Fixed，不改变面的属性'),
        ('UNSTATIC','取消锚点','只移除所选点的显式 Static，不改变 Static 体或碰撞面的连接'),
        ('SHELL','Shell','指定为独立 Shell 面，替换当前面的其他标记'),
        ('SOLID','Solid 外表面','体编号取区域 A 的绝对值，外侧为 0；共面请用 A/B'),
        ('FIXED_FACE','Static','将所选面指定为 Static'),
        ('STATIC_VOLUME','Static 体外表面','体编号取区域 A 的负绝对值，外侧为 0'),
        ('RIGID','刚体','指定为独立 PDRD 外表面；与体区共面时再标 A/B'),
        ('SHELL_LAYER','叠加 Shell','保留体区，在外表面增加 Shell；不能覆盖已标为刚体的面'),
        ('CLEAR','清除所选面','不改变顶点组或独立 Rod 标记')])

    @classmethod
    def poll(cls,ctx):
        return mode.editable(ctx) and ctx.active_object is not None and ctx.active_object.type=='MESH' and ctx.mode=='EDIT_MESH'

    def execute(self,ctx):
        import bmesh
        obj=ctx.active_object
        bm=bmesh.from_edit_mesh(obj.data)
        point=self.mode in ('STATIC','UNSTATIC','FIXED','CLEAR_POINT')
        seq=bm.verts if point else bm.faces
        seq.index_update()
        selection=[v.index for v in seq if v.select and not v.hide]
        if not selection:
            self.report({'ERROR'},'请选择顶点' if point else '请选择面')
            return {'CANCELLED'}
        number=abs(mode.settings(ctx).s1mix_region_a) or 1
        bpy.ops.object.mode_set(mode='OBJECT')
        try:
            if point:
                if self.mode == 'FIXED':
                    rigid=obj.data.attributes.get("ppf_dynamic_rigid")
                    chosen=set(selection)
                    if rigid and any(rigid.data[p.index].value and chosen.intersection(p.vertices) for p in obj.data.polygons):
                        raise ValueError("动态刚体共点请使用 Static 锚点")
                for key,name in (('STATIC',STATIC_GROUP),('FIXED','PPF Fixed')):
                    if self.mode=='UNSTATIC' and key!='STATIC':
                        continue
                    group=obj.vertex_groups.get(name)
                    if self.mode==key:
                        group=group or obj.vertex_groups.new(name=name)
                        group.add(selection,1.,'REPLACE')
                    elif group is not None:
                        group.remove(selection)
                if mode.integrated():
                    from . import slot_data
                    slot_data.hydrate(obj,focus=self.mode)
                return {'FINISHED'}
            mesh=obj.data
            mask={'ppf_region_a':('INT',number if self.mode=='SOLID' else -number if self.mode=='STATIC_VOLUME' else 0),
                  'ppf_region_b':('INT',0),
                  SHELL_ATTR:('BOOLEAN',self.mode in ('SHELL','SHELL_LAYER')),
                  'ppf_fixed_surface':('BOOLEAN',self.mode=='FIXED_FACE'),
                  'ppf_dynamic_rigid':('BOOLEAN',self.mode=='RIGID')}
            # Validate all domains before mutating the first selected face.
            for name,(kind,value) in mask.items():
                attr=mesh.attributes.get(name)
                if attr is not None and (attr.domain,attr.data_type)!=('FACE',kind):
                    raise ValueError(f"{name} 必须是面域 {kind} 属性")
            if self.mode=='SHELL_LAYER':
                for name in ('ppf_fixed_surface','ppf_dynamic_rigid'):
                    attr=mesh.attributes.get(name)
                    if attr is not None and any(attr.data[i].value for i in selection):
                        raise ValueError("Shell 不能覆盖刚体或 Static 碰撞面")
                a,b=(mesh.attributes.get(k) for k in ('ppf_region_a','ppf_region_b'))
                if a is not None and b is not None and any(a.data[i].value and b.data[i].value for i in selection):
                    raise ValueError("Shell 不能叠加在内部接口面")
                mask={SHELL_ATTR:('BOOLEAN',True)}
            for name,(kind,value) in mask.items():
                attr=mesh.attributes.get(name)
                if attr is None and (value or (kind=='INT' and self.mode in ('SOLID','STATIC_VOLUME'))):
                    attr=mesh.attributes.new(name,kind,'FACE')
                if attr is not None:
                    for i in selection:
                        attr.data[i].value=value
            if mode.integrated():
                from . import slot_data
                # The old API has no explicit slot argument. New markings
                # inherit their type's first slot, never a stale old ID.
                for role in (("SHELL",) if self.mode == 'SHELL_LAYER' else ("SOLID", "SHELL")):
                    attr = mesh.attributes.get(slot_data.IDS[role])
                    if attr and (attr.domain,attr.data_type)==("FACE","INT"):
                        for i in selection:
                            attr.data[i].value = 0
                slot_data.hydrate(obj,focus=self.mode)
            mesh.update()
        except (RuntimeError,ValueError) as e:
            self.report({'ERROR'},str(e))
            return {'CANCELLED'}
        finally:
            bpy.ops.object.mode_set(mode='EDIT')
        return {'FINISHED'}


class PPFMIX_OT_mark_element(bpy.types.Operator):
    bl_idname="s1_mix.mark_element"
    bl_label="标记混合物理单元"
    bl_options={'REGISTER','UNDO'}
    kind: bpy.props.EnumProperty(items=[('ROD','Rod',''),('RIGID','动态刚体','')])
    enabled: bpy.props.BoolProperty(default=True)

    @classmethod
    def poll(cls,ctx):
        return mode.editable(ctx) and ctx.mode=='EDIT_MESH' and ctx.object and ctx.object.type=='MESH'

    def execute(self,ctx):
        import bmesh
        obj=ctx.object
        bm=bmesh.from_edit_mesh(obj.data)
        is_rod=self.kind=='ROD'
        domain,name,seq=('EDGE','ppf_rod',bm.edges) if is_rod else ('FACE','ppf_dynamic_rigid',bm.faces)
        seq.index_update()
        picked=[e for e in seq if e.select and not e.hide]
        if not picked or (self.enabled and is_rod and any(e.link_faces for e in picked)):
            self.report({'ERROR'},"请选择独立边（Rod 可共享端点）" if is_rod else "请选择动态刚体的闭合表面")
            return {'CANCELLED'}
        indices=[e.index for e in picked]
        bpy.ops.object.mode_set(mode='OBJECT')
        try:
            attr=obj.data.attributes.get(name)
            if attr is not None and (attr.domain,attr.data_type)!=(domain,'BOOLEAN'):
                self.report({'ERROR'},f"{name} 必须是 {domain} 域布尔属性")
                return {'CANCELLED'}
            if attr is None:
                if not self.enabled:return {'FINISHED'}
                attr=obj.data.attributes.new(name,'BOOLEAN',domain)
            for i in indices: attr.data[i].value=self.enabled
            if mode.integrated():
                from . import slot_data
                if is_rod:
                    uid_attr = obj.data.attributes.get(slot_data.IDS["ROD"])
                    if uid_attr and (uid_attr.domain,uid_attr.data_type)==("EDGE","INT"):
                        for i in indices:
                            uid_attr.data[i].value = 0
                slot_data.hydrate(obj,focus=self.kind)
        finally:
            bpy.ops.object.mode_set(mode='EDIT')
        return {'FINISHED'}

# Jobs belong to the exported session, not to whichever object is currently
# active. Never probe file paths on panel redraw; they may be network paths.
_session_status = {}


def _refresh_panels():
    wm = bpy.context.window_manager
    if wm is not None:
        for win in wm.windows:
            for area in win.screen.areas:
                if area.type == 'VIEW_3D':
                    area.tag_redraw()


class PPFMIX_OT_run(bpy.types.Operator):
    bl_idname="s1_mix.solve_native"
    bl_label="解算已导出的场景"

    @classmethod
    def poll(cls,context):
        return mode.can_dispatch(context,"run")

    def execute(self, context):
        import os
        import subprocess
        sc=mode.settings(context)
        root=jobs.session(context)
        if not root:
            self.report({'ERROR'},'请先传输分区网格');return {'CANCELLED'}
        solver=Path(bpy.path.abspath(sc.s1mix_executable))
        out=root/'output'
        if _session_status.get(root) == 'RUNNING':
            self.report({'ERROR'},"该混合场景已在解算，不会重复启动")
            return {'CANCELLED'}
        if not solver.is_file():
            self.report({'ERROR'},"请在随心配 → 高级中指定配套的原生解算器")
            return {'CANCELLED'}
        if not (root/'info.toml').is_file() or out.exists():
            self.report({'ERROR'},"解算目录缺失或已有输出，请重新传输，不会覆盖旧缓存")
            return {'CANCELLED'}
        try:
            from .rigid_export import needs_weld_solver
            from .static_anchors import needs_anchor_solver
            jobs.verify(context,root,context.active_object)
            anchored=needs_anchor_solver(root)
            requires_weld=needs_weld_solver(root) or anchored
            requires_shell_caps=(root/'bin'/'shell_pressure_caps_v1.json').is_file()
            back=None
            detail=''
            fields={}
            for option in ('--probe','--backend'):
                probe=subprocess.run(
                    [str(solver),option],capture_output=True,text=True,
                    encoding='utf-8',errors='replace',timeout=15,cwd=solver.parent,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
                )
                if option=='--probe':
                    fields=dict(line.split(':',1) for line in probe.stdout.splitlines() if ':' in line)
                    backend=fields.get('backend','').strip().lower()
                    if not probe.returncode and backend=='cuda' and not fields.get('device','').strip():
                        self.report({'ERROR'},'CUDA 求解器未识别到显卡')
                        return {'CANCELLED'}
                else:
                    backend=probe.stdout.strip().lower()
                if not probe.returncode and backend in ('cpu','cuda'):
                    if requires_shell_caps and (option!='--probe' or fields.get('mixed-shell-pressure-caps','').strip()!='1'):
                        self.report({'ERROR'}, 'Temporary pressure closure needs a solver advertising mixed-shell-pressure-caps: 1')
                        return {'CANCELLED'}
                    if anchored and (option!='--probe' or fields.get('mixed-static-anchors','').strip()!='1'):
                        self.report({'ERROR'},"Static 锚点需要配套的 mixed-static-anchors: 1 解算器，已阻止旧版运行")
                        return {'CANCELLED'}
                    if anchored and (backend!='cpu' or fields.get('pdrd-unified-clock','').strip()!='1'):
                        self.report({'ERROR'},"Static 锚点需要支持 pdrd-unified-clock: 1 的配套 CPU 解算器，已阻止不兼容版本运行")
                        return {'CANCELLED'}
                    if requires_weld and (option!='--probe' or fields.get('mixed-rigid-weld','').strip()!='1'):
                        self.report({'ERROR'},"共点场景需要支持 mixed-rigid-weld: 1 的新版解算器及匹配的后端库，已阻止旧版运行")
                        return {'CANCELLED'}
                    back=backend
                    break
                detail=(probe.stderr or probe.stdout).strip() or f'退出码 {probe.returncode}'
            if not back:
                self.report({'ERROR'},f"无法确认 CPU 或 CUDA 后端：{detail[:160]}")
                return {'CANCELLED'}
            with (root/'solve.log').open('xb') as f:
                print(f'PPF 混合网格后端：{back}')
                command=[str(solver),'--path',str(root),'--output',str(out)]
                if anchored:
                    command.append('--require-pdrd-object-animation-v1')
                job=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT,cwd=solver.parent)
        except (OSError,ValueError,KeyError,TypeError,subprocess.TimeoutExpired) as e:
            self.report({'ERROR'},str(e));return {'CANCELLED'}
        _session_status[root]='RUNNING'
        self.report({'INFO'},f"混合网格解算中：{back.upper()}")
        _refresh_panels()
        def tick():
            try:
                from ..core.capture_origin import is_timeline_batch_active
                if is_timeline_batch_active():
                    return .3
            except Exception:
                pass
            if job.poll() is None:
                return .3
            if job.returncode!=0 or not (out/'finished.txt').is_file():
                _session_status[root]='FAILED'
                print("PPF 混合网格解算未完成，请查看场景目录 solve.log")
            else:
                _session_status[root]='COMPLETE'
                print("PPF 混合网格解算完成，可导入缓存")
            _refresh_panels()
            return None
        # Non-persistent one-shot polling while our own subprocess runs; it
        # returns None when the job finishes, so it never survives as a
        # resident timer in a saved/reloaded file.
        bpy.app.timers.register(tick,first_interval=.3)
        return {'FINISHED'}

class PPFMIX_OT_import(bpy.types.Operator):
    bl_idname="s1_mix.import_native"
    bl_label="将已完成的缓存导入形态键"
    bl_options={'REGISTER','UNDO'}

    @classmethod
    def poll(cls,context):
        return mode.can_dispatch(context,"fetch")

    def execute(self,context):
        root=jobs.session(context)
        if not root:
            self.report({'ERROR'},'请先传输分区网格');return {'CANCELLED'}
        out=root/'output'
        obj=context.active_object
        if obj is None or obj.type!='MESH' or obj.mode!='OBJECT' or not (out/'finished.txt').is_file():
            self.report({'ERROR'},"选择导出时的网格，并确认解算已经完成");return {'CANCELLED'}
        if obj.data.shape_keys is not None:
            self.report({'ERROR'},"为避免覆盖已有形态键，请在复制的网格上导入缓存");return {'CANCELLED'}
        try:
            order=np.load(root/'solver_vertex_to_blender.npy',allow_pickle=False)
            n=len(obj.data.vertices)
            native_n=len(order)
            if order.shape!=(native_n,) or order.dtype.kind not in "iu" or not np.array_equal(np.sort(order),np.arange(native_n)):
                raise ValueError("缓存顶点顺序无效")
            idx=root/'blender_vertex_to_solver.npy'
            inv=np.load(idx,allow_pickle=False) if idx.is_file() else np.argsort(order)
            if (inv.shape!=(n,) or inv.dtype.kind not in "iu" or len(np.unique(inv))!=n
                or (len(inv) and (inv.min()<0 or inv.max()>=native_n))):
                raise ValueError("缓存与当前网格顶点不匹配")
            transforms=jobs.verify(context,root,obj)
            frames=sorted(out.glob('vert_*.bin'),key=lambda p:int(p.stem[5:]))
            import tomllib
            expected=int(tomllib.loads((root/'param.toml').read_text())['param']['frames'])+1
            if not 2<=expected<=400 or len(frames)!=expected:
                raise ValueError(f"缓存帧数不完整：预期 {expected}，实际 {len(frames)}")
            if len(frames)*n>1500000:
                raise ValueError("无缓存或超过形态键导入上限")
            if len(transforms) not in (1,expected):
                raise ValueError("缓存与动画采样帧数不同，请重新传输")
            # Each world-space solver frame must be expressed in its own
            # evaluated local frame. A single current inverse doubles K motion.
            inverse=np.linalg.inv(np.broadcast_to(transforms,(expected,4,4)))
            poses=np.stack([np.fromfile(f,'<f4').reshape(native_n,3)[inv]@w[:3,:3].T+w[:3,3]
                            for f,w in zip(frames,inverse)])
            if [int(f.stem[5:]) for f in frames]!=list(range(len(frames))) or not np.isfinite(poses).all():
                raise ValueError("缓存过长或无效")
            rest=np.array([tuple(v.co) for v in obj.data.vertices])
            if not np.allclose(poses[0],rest,atol=1e-5,rtol=0):
                raise ValueError("当前网格或物体变换不再匹配缓存首帧")
        except (OSError,ValueError,KeyError,np.linalg.LinAlgError) as e:
            self.report({'ERROR'},str(e));return {'CANCELLED'}
        if len(poses)*n>1500000:
            self.report({'ERROR'},"缓存超过形态键导入上限");return {'CANCELLED'}
        obj.shape_key_add(name='Basis')
        start=context.scene.frame_start
        for i,(f,xyz) in enumerate(zip(frames,poses)):
            at=start+int(f.stem[5:])
            key=obj.shape_key_add(name=f'PPF {at:04d}')
            key.data.foreach_set('co',np.asarray(xyz,dtype=np.float32).ravel())
            for t,v in ((at-1,0.),(at,1.),(at+1,0.)):
                key.value=v
                key.keyframe_insert(data_path='value',frame=t)
        context.scene.frame_set(context.scene.frame_current,subframe=context.scene.frame_subframe)
        return {'FINISHED'}

class PPFMIX_PT_panel(bpy.types.Panel):
    bl_label="PPF Bone 混合分区"
    bl_space_type='VIEW_3D'
    bl_region_type='UI'
    bl_options={'DEFAULT_CLOSED'}
    bl_idname='S1_PPF_PT_MixedMesh'
    bl_category='PPFbone Mixed'

    @classmethod
    def poll(cls, context):
        if context.object is None or context.object.type!='MESH':
            return False
        if _standalone:
            return True
        from ..ui.layout import classic_visible
        return classic_visible(context)

    def draw(self, context):
        draw_settings(self.layout,context,context.scene)


def draw_settings(l,context,cfg):
    for p in ('s1mix_cells','s1mix_destination','s1mix_executable'):
        l.prop(cfg,p)
    for field in ('young','solid_density','shell_young','shell_density','shell_bend'):
        l.prop(cfg,'s1mix_'+field)
    box=l.box()
    box.label(text="从共用接口生成体网格")
    box.prop(cfg,'s1mix_cell_mesher')
    if cfg.s1mix_cell_mesher=='CONSTRAINED':
        box.prop(cfg,'s1mix_gmsh_library')
    row=box.row(align=True)
    row.prop(cfg,'s1mix_region_a')
    row.prop(cfg,'s1mix_region_b')
    box.label(text="0 外部，正数 Solid，负数 Static")
    box.operator('s1_mix.tag_cells')
    if cfg.s1mix_cell_mesher=='EXTERNAL':
        box.label(text='选中与 .npz 对应的表面副本，取回会加形态键',icon='INFO')
    else:
        box.operator('s1_mix.build_cells')
    small=l.box()
    small.label(text="编辑模式 · 替换所选面的物理类型")
    small.label(text="外表面取 |A|（0 用 1）；共面用上方 A/B")
    for pair in (('SOLID','STATIC_VOLUME'), ('SHELL','FIXED_FACE'), ('RIGID','CLEAR')):
        row=small.row(align=True)
        for k in pair:
            title={'SOLID':'Solid 体','STATIC_VOLUME':'Static 体','SHELL':'Shell 壳',
                   'FIXED_FACE':'Static','RIGID':'PDRD 刚体','CLEAR':'清除面标记'}[k]
            row.operator('s1_mix.mark_region',text=title).mode=k
    box=l.box()
    box.label(text="锚点：Static 与刚体共顶点即连接")
    box.label(text="1 点球铰；2 点转轴；3 点不共线随动")
    row=box.row(align=True)
    row.operator('s1_mix.mark_region',text='指定 Static 点').mode='STATIC'
    row.operator('s1_mix.mark_region',text='移除显式标记').mode='UNSTATIC'
    box.label(text="PPF Static：锚点；PPF Fixed：独立固定点")
    box.label(text="Rod 共端点接合，不固定杆朝向")
    row=box.row(align=True)
    for enabled in (True,False):
        op=row.operator('s1_mix.mark_element',text=('标记 ' if enabled else '取消 ')+'Rod 边')
        op.kind='ROD'
        op.enabled=enabled
    l.prop(cfg,'s1mix_rod_young')
    l.prop(cfg,'s1mix_rod_density')
    l.prop(cfg,'s1mix_rigid_density')
    anim=l.box()
    anim.label(text="Static 动画（独立 Empty 平移／旋转）")
    anim.label(text="按同名顶点组权重 1，未绑定保持静止")
    for key in ('base','left','right'):
        anim.prop(cfg,f's1mix_drive_{key}')
    anim.prop(cfg,'s1mix_soft_plates')
    if cfg.s1mix_soft_plates:
        anim.prop(cfg,'s1mix_plate_stiffness')
    if mode.integrated():
        mode.draw_actions(l,context)
        return
    l.operator('s1_mix.export_native')
    session_path=cfg.s1mix_destination
    status=_session_status.get(Path(bpy.path.abspath(session_path))) if session_path else None
    solve=l.row()
    solve.enabled=status!='RUNNING'
    solve.operator('s1_mix.solve_native')
    if status=='RUNNING':
        l.label(text='正在解算，请稍候…',icon='TIME')
    elif status=='COMPLETE':
        l.label(text='缓存已完成，选中生成的表面后导入',icon='CHECKMARK')
    elif status=='FAILED':
        l.label(text='解算未完成，请查看 solve.log',icon='ERROR')
    readback=l.row()
    readback.enabled=status!='RUNNING'
    readback.operator('s1_mix.import_native')

classes=[PPFMIX_OT_export,PPFMIX_OT_mark_region,PPFMIX_OT_mark_element,PPFMIX_OT_run,PPFMIX_OT_import,*AUTHORING_CLASSES,PPFMIX_PT_panel]

_standalone=False
_registered=[]
_scene_fields=[]


class PPFMIX_PG_Settings(bpy.types.PropertyGroup):
    """Mixed settings belong to the assigned object, not a render material."""


def _shell_positive(owner, context):
    # Permit old positive values below today's soft UI minimum to survive
    # unchanged. A newly entered 0 is NOT a reference to another material.
    if owner.s1mix_shell_young <= 0:
        owner.s1mix_shell_young = .01


def register(standalone=False,integrated=False):
    global _standalone
    if hasattr(bpy.types.Scene,"s1mix_cells") or mode.integrated():
        raise RuntimeError("已有混合网格模块启用，请先停用旧模块，避免重复注册")
    _standalone=bool(standalone)
    fields={}
    fields["s1mix_young"]=bpy.props.FloatProperty(name='Solid Young 模量 (Pa)',default=3200,min=1)
    for key,label,default,help_text in [
        ('solid_density','Solid 密度 (kg/m³)',0,'0 使用原生场景模板密度'),
        ('shell_density','Shell 面密度 (kg/m²)',1.0,'每平方米质量'),
        ('shell_bend','Shell 弯曲系数',.05,'薄壳弯曲系数')]:
        fields['s1mix_'+key]=bpy.props.FloatProperty(name=label,description=help_text,default=default,min=0 if key!='shell_density' else .000001)
    fields["s1mix_shell_young"] = bpy.props.FloatProperty(
        name="Shell Young 模量 (Pa/ρ)", description="独立的壳面刚度；默认按密度归一化，使用 Pa 时按本槽密度换算",
        default=1000., min=0, soft_min=.01, soft_max=1.e7, precision=2, update=_shell_positive)
    fields["s1mix_cell_mesher"]=bpy.props.EnumProperty(name='体网格方法',items=[
        ('CONVEX','凸区','自带，无需依赖'),
        ('CONSTRAINED','凹区（Gmsh）','需 Gmsh 动态库；保留原表面三角形和接缝'),
        ('EXTERNAL','已有体网格（NPZ）','使用已有四面体和表面映射；请选无形态键的对应表面副本')],default='CONVEX')
    fields["s1mix_gmsh_library"]=bpy.props.StringProperty(name='Gmsh 动态库（可选）',subtype='FILE_PATH')
    for k,label in [('a','区域 A'),('b','区域 B')]:
        fields[f's1mix_region_{k}']=bpy.props.IntProperty(name=label,default=1 if k=='a' else 0,min=-32767,max=32767)
    for k,label in [('base','PPF Drive Base'),('left','PPF Drive Left'),('right','PPF Drive Right')]:
        fields[f's1mix_drive_{k}']=bpy.props.PointerProperty(name=label,type=bpy.types.Object)
    fields["s1mix_rod_young"]=bpy.props.FloatProperty(name='Rod Young 模量 (Pa)',description='0 沿用模板',default=0,min=0)
    fields["s1mix_rod_density"]=bpy.props.FloatProperty(name='Rod 线密度 (kg/m)',description='0 沿用模板',default=0,min=0)
    fields["s1mix_rigid_density"]=bpy.props.FloatProperty(name='动态刚体密度 (kg/m³)',default=500,min=.000001)
    fields["s1mix_soft_plates"]=bpy.props.BoolProperty(name='Static 软约束',default=False)
    fields["s1mix_plate_stiffness"]=bpy.props.FloatProperty(name='软约束刚度',default=100.0,min=.000001)
    for k,title,typ in [
            ('s1mix_cells','体网格文件（.npz）','FILE_PATH'),
            ('s1mix_template','原生模板','DIR_PATH'),
            ('s1mix_destination','解算目录（新）','DIR_PATH'),
            ('s1mix_executable','原生解算器（锚点请用配套 CPU）','FILE_PATH')]:
        fields[k]=bpy.props.StringProperty(name=title,subtype=typ,default=DEFAULT_MIXED_EXECUTABLE if k=='s1mix_executable' else '')
    if integrated:
        # Match the existing receiver's effective material values. Legacy 0
        # stored in a .blend meant inherit, not a physically zero material.
        def effective_material_field(key, label, default, description):
            return bpy.props.FloatProperty(
                name=label, description=description, default=default, min=0.000001,
                get=lambda self: float(self.get(key, default) or default),
                set=lambda self, value: self.__setitem__(key, float(value)),
            )

        for key, label, default, description in (
            ("s1mix_solid_density", "Solid 密度 (kg/m³)", 500., "每立方米质量"),
            ("s1mix_rod_young", "Rod 刚度", 10000., "默认按密度归一化；勾选 Pa 时按本槽密度换算"),
            ("s1mix_rod_density", "Rod 线密度 (kg/m)", 100., "每米质量"),
        ):
            fields[key] = effective_material_field(key, label, default, description)

        from . import region_overlay, workflow_ui, slot_data, material_slots
        from . import slot_material
        from . import slot_weights
        for cl in slot_weights.CLASSES:
            (_s1_rna_name(cl), bpy.utils.register_class(cl))
            _registered.append(cl)
        typ = slot_data.PPFMIX_PG_Material
        typ.__annotations__["material_maps"] = bpy.props.CollectionProperty(type=slot_weights.PPFMIX_PG_Weight)
        typ.__annotations__.update(slot_material.fields())
        for role in slot_data.IDS:
            for param in slot_data.PARAMETERS[role]:
                key = "s1mix_" + param
                typ.__annotations__[key] = fields[key]
        (_s1_rna_name(typ), bpy.utils.register_class(typ))
        _registered.append(typ)
        fields["material_slots"] = bpy.props.CollectionProperty(type=typ)
        fields["shell_young_version"] = bpy.props.IntProperty(default=0, options={"HIDDEN"})
        fields["active_material_index"] = bpy.props.IntProperty(default=0, min=0, options=set())
        fields["next_material_uid"] = bpy.props.IntProperty(default=1, min=1, options={"HIDDEN"})
        fields.update(region_overlay.legend_fields())
        PPFMIX_PG_Settings.__annotations__=fields
        (_s1_rna_name(PPFMIX_PG_Settings), bpy.utils.register_class(PPFMIX_PG_Settings))
        _registered.append(PPFMIX_PG_Settings)
        bpy.types.Object.s1mix_settings=bpy.props.PointerProperty(type=PPFMIX_PG_Settings)
        # A disabled, empty UIList needs an RNA owner even when no mesh is
        # active. Never borrow material data from a different object/group.
        bpy.types.WindowManager.s1mix_empty_settings = bpy.props.PointerProperty(
            type=PPFMIX_PG_Settings, options={"HIDDEN", "SKIP_SAVE"})
        bpy.types.Object.s1mix_source=bpy.props.PointerProperty(type=bpy.types.Object,options={'HIDDEN'})
        bpy.types.Object.s1mix_session=bpy.props.StringProperty(name="本次缓存",subtype='DIR_PATH',options={'HIDDEN'})
        bpy.types.Object.s1mix_job_id=bpy.props.StringProperty(options={'HIDDEN'})
        (_s1_rna_name(workflow_ui.PPFMIX_OT_edit_partition), bpy.utils.register_class(workflow_ui.PPFMIX_OT_edit_partition))
        _registered.append(workflow_ui.PPFMIX_OT_edit_partition)
        for cl in material_slots.CLASSES:
            (_s1_rna_name(cl), bpy.utils.register_class(cl))
            _registered.append(cl)
        if slot_data.load_materials not in bpy.app.handlers.load_post:
            bpy.app.handlers.load_post.append(slot_data.load_materials)
        if hasattr(bpy.app.handlers, "blend_import_post"):
            if slot_data.migrate_shell_files not in bpy.app.handlers.blend_import_post:
                bpy.app.handlers.blend_import_post.append(slot_data.migrate_shell_files)
        # Registration can happen after a .blend was already opened.
        if not bpy.app.timers.is_registered(slot_data.migrate_shell_files):
            bpy.app.timers.register(slot_data.migrate_shell_files, first_interval=0.)
        region_overlay.register()
        (_s1_rna_name(mode.PPFMIX_OT_legacy), bpy.utils.register_class(mode.PPFMIX_OT_legacy))
        _registered.append(mode.PPFMIX_OT_legacy)
    else:
        PPFMIX_PT_panel.bl_category="PPFbone Mixed"
        for k,prop in fields.items():
            setattr(bpy.types.Scene,k,prop)
            _scene_fields.append(k)
    for cl in classes:
        if integrated and cl is PPFMIX_PT_panel:
            continue
        (_s1_rna_name(cl), bpy.utils.register_class(cl))
        _registered.append(cl)


def unregister():
    if PPFMIX_PG_Settings in _registered:
        from . import region_overlay, slot_data
        if slot_data.load_materials in bpy.app.handlers.load_post:
            bpy.app.handlers.load_post.remove(slot_data.load_materials)
        if (hasattr(bpy.app.handlers, "blend_import_post") and
                slot_data.migrate_shell_files in bpy.app.handlers.blend_import_post):
            bpy.app.handlers.blend_import_post.remove(slot_data.migrate_shell_files)
        if bpy.app.timers.is_registered(slot_data.migrate_shell_files):
            bpy.app.timers.unregister(slot_data.migrate_shell_files)
        if hasattr(bpy.types.WindowManager, "s1mix_empty_settings"):
            del bpy.types.WindowManager.s1mix_empty_settings
        region_overlay.unregister()
        for key in ('s1mix_settings','s1mix_source','s1mix_session','s1mix_job_id'):
            if hasattr(bpy.types.Object,key):
                delattr(bpy.types.Object,key)
    for key in _scene_fields:
        if hasattr(bpy.types.Scene,key):
            delattr(bpy.types.Scene,key)
    _scene_fields.clear()
    for cl in reversed(_registered):
        if cl.is_registered:
            try:
                bpy.utils.unregister_class(cl)
            except RuntimeError:
                pass
    _registered.clear()
