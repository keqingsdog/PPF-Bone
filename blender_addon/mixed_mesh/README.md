# Mixed mesh 0.2.0: integrated 随心配 development mode

Use the existing Dynamics Groups > Type list, after Sand. Select 随心配
(MIXED = 6); it is not a Blender render material. The original first six
entries, default and standard encoder remain on their original path.
Use the complete independent 0.2.0 extension, not the older standalone
panel. Disable another Bone or mixed preview before enabling this build.
The mixed run takes one included mesh per scene; remove other objects from
the solver selection, not from the actual Blender scene. The per-object
configuration survives switching away and back.

The panel can generate a conforming volume directly when the regions are
closed and convex. Model the shared interface as one face using the same
vertices for both sides; set its two region IDs in Edit Mode, then set every
outer face's other region to 0. Positive region IDs are Solid, negative IDs
are Static. Mark any standalone Shell faces or pinned Static collision faces
separately, without assigning them volume-region numbers. Set a new output NPZ
path and generate the mesh. The operator retains the source authoring object
and selects a new simulation surface. For concave regions use the optional constrained mesher below, split the
region into conforming convex cells, or supply a conforming premeshed NPZ.

For externally meshed volumes, in Blender object-local
coordinates, supply float vertices (N × 3) and integer tetrahedra (T × 4).
If volume-only nodes exist or the vertices are reordered, include a one-to-one
surface_vertex_ids array in Blender vertex order. The actual triangulated
Blender surface must match the resulting solver surface. Blender shape keys
read back only the visible vertices. The generated surface copies the authored
material slots and assignments, smooth-face settings, UV layers, and vertex
groups. The original authoring object is left in place.

For a concave closed region, select the optional Gmsh mesher. Keep the
same explicit shared interface. This uses the installed Gmsh shared library
in a separate Python process; it does not install a dependency or bundle
Gmsh. The library path can be specified manually if it isn't discoverable.
The optional constrained
path rejects changes to original boundary or interface triangles or region
volume. Each region number must have a single connected closed boundary.
Holes open to the outside are allowed, but disconnected islands or enclosed
cavities under a single region number are not. This revision did not exercise Gmsh, Windows, Blender 5.x or CUDA.

Solid uses volumetric density (kg/m³), Shell uses areal density (kg/m²).
Optional Solid density 0 preserves the scene template; Shell stiffness 0
inherits Solid. These are type-wide settings, not Blender visual materials.

To animate exact Static pins in Blender, assign an independent Empty to Base,
Left plate or Right plate, then put the intended pinned surface vertices in
the corresponding PPF Drive Base/Left/Right vertex group (weight 1).
Solid/Shell vertices outside the exact Static set cannot be driven by this
control. A connected Static volume must be assigned as a whole; its interior
vertices move with it automatically. Translation and rotation are sampled at half-frame intervals and sent as
linear native pin segments for ordinary pins. A shared rigid anchor and its carrier followers instead use rigid transforms, interpolating rotations along a quaternion arc.
A sampled orientation change above 12 degrees per interval is rejected, as are
changes in scale or shear. Keep the simulation mesh itself unparented and unanimated, and
use either Blender animation or native pin arrays, not both.

Optional keys:
- static_cell_mask: Boolean or 0/1 per tet. Cells with all four vertices
  marked in Blender's PPF Static group are also treated as Static. They lose
  their elastic contribution but retain surface contacts and pin shared nodes.
- fixed_surface_vertices and fixed_surface_faces: exact-pinned vertex IDs and
  explicit collision-only faces. Faces must be fully pinned, nondegenerate,
  and must not duplicate a face of the volume. A static strip or wall may
  share global vertex IDs with the Solid.
- pin_ids_0, pin_times_0, pin_targets_0 etc.: disjoint pinned groups, with
  increasing nonoverlapping local-time intervals (seconds from start, excluding
  Blender frame offset) and one local-space absolute target per vertex per
  interval. Interpolation uses the native smooth MoveTo. These arrays are an
  interchange input, separate from the Blender Empty controls.
- Mark Shell in Blender on explicit faces that can share the volume boundary
  and its vertices. Shell on a shared *internal* tet face is rejected.

## Dynamic rigid weld

Mark one consistently oriented, closed manifold with PDRD 刚体. Merge
vertices in Edit Mode. A matching coordinate on another vertex is not a weld.
An incident Shell triangle may share one or two vertices, a loose Rod may share
an endpoint, and a Solid may share vertices, an edge, or a conforming face.
For a common face, draw it only once: give it one positive Solid owner and
one zero side, and include it in the rigid selection. Its mass belongs to
the Solid tet and PDRD volume, not to two coincident contact triangles.
A shell or rod alone needs no dummy positive volume or external mesher.
A single point connects position, not orientation; a welded line still
permits rotation about the line. Use PPF Fixed only on independent non-rigid nodes. Multiple dynamic bodies,
proximity matching and a clamped Rod director are not provided.

## Static anchors

A Static region sharing a solver vertex with the rigid skin constrains that
point. Explicitly marking a PPF Static node (weight >= 0.999) also works.
One point permits all three rotations. Two distinct points, or multiple
collinear points, permit twist about the line. Three noncollinear points
prescribe the pose. No extra mass is added by the point constraint.
For animated anchors assign the corresponding Empty to PPF Drive Base,
Left or Right. Samples and between-key orbits, including unbound stationary
points, must agree with a single supplied rigid carrier. The exporter
rejects near-ambiguous rank, soft anchors and per-point NPZ anchor tracks,
rather than fitting a deformed body. Use mesh collision geometry, not
analytical sphere or floor templates, for this mode.

## Use and limits

Choose a new .npz, an unused session directory and the matching executable.
In Object Mode use 传输分区 (generate and export), then 运行 and 取回
on the generated simulation surface. Hide the original to inspect the
animation. Use an integer frame rate, 2–400 poses including rest, and
at most 1,500,000 displayed vertex-poses. Keep source meshes free of
modifiers and shape keys. Existing NPZ mode writes shape keys to the
selected matching surface; work from a duplicate.

The mixed path uses the paired CLI, not standard server control. A welded
session requires mixed-rigid-weld: 1; a Static anchor also requires
mixed-static-anchors: 1 and pdrd-unified-clock: 1. Keep the session's
animation, ownership and anchor files together. Use package_bone_extension.py
in tools/mixed_weld for this complete development add-on. See that directory's
README.md for validation scope and USAGE.zh-CN.md for hands-on examples.
