"""Blender authoring for explicitly closed convex regions."""
from pathlib import Path
import bpy
import numpy as np
from .convex_cells import mesh_convex_cells
from .mixed_topology import partition_mixed_regions
from . import integration as mode
from .rigid_export import weld_plan

_LEFT="ppf_region_a"
_RIGHT="ppf_region_b"


class PPFMIX_OT_tag_cells(bpy.types.Operator):
    bl_idname="ppf_mix.tag_cells"
    bl_label="标记所选面的两侧区域"
    bl_options={'REGISTER','UNDO'}

    @classmethod
    def poll(cls,ctx):
        return mode.editable(ctx) and bool(ctx.object and ctx.object.type=='MESH' and ctx.mode=='EDIT_MESH')

    def execute(self,ctx):
        import bmesh
        bm=bmesh.from_edit_mesh(ctx.object.data)
        bm.faces.index_update()
        selected=[f.index for f in bm.faces if f.select and not f.hide]
        if not selected:
            self.report({'ERROR'},"请先选面")
            return {'CANCELLED'}
        a,b=mode.settings(ctx).ppfmix_region_a,mode.settings(ctx).ppfmix_region_b
        if a==b and a!=0:
            self.report({'ERROR'},"接口两侧不能是同一区域")
            return {'CANCELLED'}
        la=bm.faces.layers.int.get(_LEFT) or bm.faces.layers.int.new(_LEFT)
        lb=bm.faces.layers.int.get(_RIGHT) or bm.faces.layers.int.new(_RIGHT)
        bm.faces.ensure_lookup_table()
        for i in selected:
            face=bm.faces[i]
            face[la]=a
            face[lb]=b
        bmesh.update_edit_mesh(ctx.object.data,loop_triangles=False,destructive=False)
        return {'FINISHED'}


class PPFMIX_OT_build_cells(bpy.types.Operator):
    bl_idname="ppf_mix.build_cells"
    bl_label="生成体网格与解算表面"
    bl_options={'REGISTER','UNDO'}

    @classmethod
    def poll(cls,ctx):
        return (mode.editable(ctx) and bool(ctx.object and ctx.object.type=='MESH' and ctx.mode=='OBJECT')
                and mode.settings(ctx).ppfmix_cell_mesher!='EXTERNAL')

    def execute(self,ctx):
        src=ctx.object
        mesh=src.data
        path=mode.settings(ctx).ppfmix_cells
        try:
            if not path:
                raise ValueError("先选择要新建的 .npz 文件")
            path=Path(bpy.path.abspath(path))
            if path.suffix.lower()!='.npz' or path.exists() or not path.parent.is_dir():
                raise ValueError("请选择已有目录中的新 .npz 文件")
            if src.modifiers or mesh.shape_keys:
                raise ValueError("请在没有修改器和形态键的分区编辑网格上生成")
            a,b=(mesh.attributes.get(k) for k in (_LEFT,_RIGHT))
            have_regions = a is not None or b is not None
            if have_regions and any(q is None or q.domain!='FACE' or q.data_type!='INT' for q in (a,b)):
                raise ValueError("区域 A、B 必须同时为面域整数属性")
            mesh.calc_loop_triangles()
            x=np.array([v.co[:] for v in mesh.vertices])
            f=np.array([t.vertices[:] for t in mesh.loop_triangles],dtype=np.int64)
            ids=np.array([t.polygon_index for t in mesh.loop_triangles],dtype=np.int64)
            o=(np.array([[q.value for q in p.data] for p in (a,b)],dtype=np.int64).T[ids]
               if have_regions else np.zeros((len(f),2),dtype=np.int64))
            # A welded shell or rod needs no dummy Solid and no Gmsh.
            if np.any(o) and mode.settings(ctx).ppfmix_cell_mesher=='CONSTRAINED':
                from .constrained_cells import mesh_constrained_cells
                lib=mode.settings(ctx).ppfmix_gmsh_library
                result=mesh_constrained_cells(x,f,o,bpy.path.abspath(lib) if lib else "")
            else:
                result=mesh_convex_cells(x,f,o)
            free=(o==0).all(axis=1)
            shell_attr=mesh.attributes.get("ppf_shell")
            shell_flags=(np.array([q.value for q in shell_attr.data],dtype=bool)[ids]
                         if shell_attr is not None and shell_attr.domain=='FACE' and shell_attr.data_type=='BOOLEAN'
                         else np.zeros(len(f),dtype=bool))
            collision_attr=mesh.attributes.get("ppf_fixed_surface")
            collision_flags=(np.asarray([q.value for q in collision_attr.data],dtype=bool)[ids]
                             if collision_attr is not None and (collision_attr.domain,collision_attr.data_type)==('FACE','BOOLEAN')
                             else np.zeros(len(f),dtype=bool))
            def flags(name,domain,count):
                a=mesh.attributes.get(name)
                if a is None:
                    return np.zeros(count,dtype=bool)
                if (a.domain,a.data_type)!=(domain,'BOOLEAN'):
                    raise ValueError(f"{name} 必须是 {domain} 域布尔属性")
                return np.array([d.value for d in a.data],dtype=bool)
            rigid_flags=flags('ppf_dynamic_rigid','FACE',len(mesh.polygons))[ids]
            rod_flags=flags('ppf_rod','EDGE',len(mesh.edges))
            rods=np.array([e.vertices[:] for e in mesh.edges if rod_flags[e.index]],dtype=np.int64).reshape(-1,2)
            face_edges={tuple(sorted(e)) for poly in mesh.polygons for e in poly.edge_keys}
            if any(tuple(sorted(e)) in face_edges for e in rods):
                raise ValueError("Rod 仅支持独立边")
            if np.any(collision_flags & (~free | shell_flags | rigid_flags)):
                raise ValueError("Static 碰撞面不能同时标记为体区、Shell 或刚体")
            # A conforming interface is a single marked face with exactly
            # one Solid or Static cell. Its rigid side closes the body.
            interface=(o!=0).sum(axis=1)==1
            if np.any(rigid_flags & (shell_flags | (~free & ~interface))):
                raise ValueError("刚体面只能独立标记，或与一侧 Solid / Static 体共用接口，不可叠加 Shell")
            if np.any(free & ~shell_flags & ~collision_flags & ~rigid_flags):
                raise ValueError("有面没标区域。独立面请标为 Shell、Static 碰撞面或刚体")
            shell_faces=f[shell_flags]
            fixed_faces=f[collision_flags]
            fixed_ids=np.unique(fixed_faces)
            topology=partition_mixed_regions(result.vertices,result.tetrahedra,result.static_cell_mask,shell_faces,fixed_faces,fixed_ids)
            lock_groups={g.index for g in src.vertex_groups if g.name=="PPF Fixed"}
            locked=[p.index for p in mesh.vertices if any(
                g.group in lock_groups and g.weight>=.999 for g in p.groups)]
            plan=weld_plan(result.vertices,topology,f[rigid_flags],rods,mode.settings(ctx).ppfmix_rigid_density,locked)
            v=np.unique(np.r_[result.visible_faces.ravel(),rods.ravel()])
            ff=np.searchsorted(v,result.visible_faces)
            visible_tri_indices=np.flatnonzero((o!=0).sum(axis=1)!=2)
            visible_polys=ids[visible_tri_indices]
            src_loops=[int(j) for i in visible_tri_indices for j in mesh.loop_triangles[int(i)].loops]
            shell={tuple(sorted(t)) for t in shell_faces}
            material_data = {}
            if mode.integrated():
                from . import slot_data
                slot_data.validate_registry(src.ppfmix_settings)
                material_data = slot_data.tet_materials(mesh, slot_data.sides(mesh), result)
                shell_ids = slot_data.indices(mesh, "SHELL")[visible_polys]
                rod_ids = slot_data.indices(mesh, "ROD")[rod_flags]
            with path.open('xb') as fh:
                np.savez_compressed(fh,vertices=result.vertices,tetrahedra=result.tetrahedra,
                                    static_cell_mask=result.static_cell_mask,surface_vertex_ids=v,
                                    fixed_surface_faces=fixed_faces,fixed_surface_vertices=fixed_ids,**material_data)
        except (OSError,ValueError,KeyError) as e:
            self.report({'ERROR'},str(e))
            return {'CANCELLED'}
        obj=out=None
        try:
            out=bpy.data.meshes.new(src.name+" Mixed Surface")
            rods_local=np.searchsorted(v,rods)
            out.from_pydata(result.vertices[v].tolist(),rods_local.tolist(),ff.tolist())
            out.update()
            # Copy per-face visual materials and per-vertex groups from the
            # authored surface, excluding geometry removed as an internal interface.
            for material in mesh.materials:
                out.materials.append(material)
            for i,t in enumerate(result.visible_faces):
                original=mesh.polygons[int(visible_polys[i])]
                out.polygons[i].material_index=original.material_index
                out.polygons[i].use_smooth=original.use_smooth
            for uv in mesh.uv_layers:
                new_uv=out.uv_layers.new(name=uv.name)
                values=np.empty(2*len(mesh.loops),dtype=np.float32)
                uv.uv.foreach_get('vector',values)
                new_uv.uv.foreach_set('vector',values.reshape(-1,2)[src_loops].ravel())
            if mesh.uv_layers.active is not None:
                out.uv_layers.active_index=mesh.uv_layers.active_index
            flag=out.attributes.new("ppf_shell",'BOOLEAN','FACE')
            flag.data.foreach_set("value",[tuple(sorted(t)) in shell for t in result.visible_faces])
            rigid=out.attributes.new("ppf_dynamic_rigid",'BOOLEAN','FACE')
            rigid.data.foreach_set("value",rigid_flags[visible_tri_indices])
            rod=out.attributes.new("ppf_rod",'BOOLEAN','EDGE')
            selected_rods={tuple(sorted(e)) for e in rods_local.tolist()}
            rod.data.foreach_set("value",[tuple(sorted(e.vertices)) in selected_rods for e in out.edges])
            obj=bpy.data.objects.new(out.name,out)
            (src.users_collection[0] if src.users_collection else ctx.collection).objects.link(obj)
            for i, material in enumerate(src.material_slots):
                if material.link == "OBJECT":
                    obj.material_slots[i].link = "OBJECT"
                    obj.material_slots[i].material = material.material
            if src.material_slots:
                obj.active_material_index = src.active_material_index
            if mode.integrated():
                # Identity child: Blender evaluates the animated owner every
                # frame. Fetch cancels this matrix once, at the matching time.
                obj.parent=src
                obj.ppfmix_source=src
                # Preserve all authored region domains for Object Mode overlay
                # on the generated surface, after removing internal boundaries.
                for name,values in (("ppf_region_a",o[:,0]),("ppf_region_b",o[:,1])):
                    attr=out.attributes.new(name,'INT','FACE')
                    attr.data.foreach_set("value",values[visible_tri_indices].astype(np.int32))
                attr=out.attributes.new("ppf_fixed_surface",'BOOLEAN','FACE')
                attr.data.foreach_set("value",collision_flags[visible_tri_indices])
                # Generated triangle IDs follow original polygon IDs. Blender
                # can reorder loose edges, so map Rod by endpoints, not row.
                if shell_ids.any():
                    attr = out.attributes.new(slot_data.IDS["SHELL"], 'INT', 'FACE')
                    attr.data.foreach_set("value", shell_ids)
                if rod_ids.any():
                    lookup = {tuple(sorted(edge)): uid for edge, uid in zip(rods_local, rod_ids)}
                    attr = out.attributes.new(slot_data.IDS["ROD"], 'INT', 'EDGE')
                    values = [lookup.get(tuple(sorted(e.vertices)), 0) for e in out.edges]
                    attr.data.foreach_set("value", np.asarray(values, dtype=np.int32))
            else:
                obj.matrix_world=src.matrix_world.copy()
            groups=[obj.vertex_groups.new(name=g.name) for g in src.vertex_groups]
            for i,j in enumerate(v):
                for assignment in mesh.vertices[int(j)].groups:
                    groups[assignment.group].add([i],assignment.weight,'REPLACE')
            src.select_set(False)
            obj.select_set(True)
            ctx.view_layer.objects.active=obj
            ctx.view_layer.update()
        except Exception:
            if obj is not None:
                bpy.data.objects.remove(obj,do_unlink=True)
            if out is not None and not out.users:
                bpy.data.meshes.remove(out)
            ctx.view_layer.objects.active=src
            src.select_set(True)
            raise
        self.report({'INFO'},f"生成 {len(result.tetrahedra)} 个体单元，刚体与可变形网格共用 {len(plan.shared)} 点，保留原网格")
        return {'FINISHED'}


CLASSES=(PPFMIX_OT_tag_cells,PPFMIX_OT_build_cells)
