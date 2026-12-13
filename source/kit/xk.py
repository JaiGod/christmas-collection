"""xk — shared Christmas model kit (Blender 5.3 bpy module).

Every model lives in models_src/<slug>.py and defines:
    META = dict(name=..., category=..., real_size="...", description="...", reference="what real object it is based on")
    def build(): ...   # create objects in the current (empty) scene, real-world metres, Z up, resting on Z=0, centred on X/Y.

Run one model:   python3 kit/run.py <slug>
Outputs: out/models/<slug>.glb, out/thumbs/<slug>.jpg, out/blend/<slug>.blend, out/catalog/<slug>.json

RULES for web-safe materials: the GLB exporter only keeps Principled BSDF constant values,
image textures and vertex colours. Do NOT rely on procedural texture nodes (noise, wave...) for looks.
Use xk.mat(...) constants, xk.image_mat(...) for numpy-generated textures, and real geometry for detail.
"""
import bpy, bmesh, math, os, json
from mathutils import Vector, Matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out")

# ---------------------------------------------------------------- scene
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = 'METRIC'
    return sc

# ---------------------------------------------------------------- materials
_mats = {}
def mat(name, color=(0.8, 0.8, 0.8), rough=0.5, metal=0.0, coat=0.0, trans=0.0,
        emit=None, emit_strength=0.0, alpha=1.0, ior=1.45, sss=0.0, sheen=0.0):
    """Principled material with constant values. color is linear-ish sRGB tuple 0..1."""
    key = name
    if key in _mats and _mats[key].name in bpy.data.materials:
        return _mats[key]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    c = tuple(color) + ((1.0,) if len(color) == 3 else ())
    b.inputs["Base Color"].default_value = c
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["IOR"].default_value = ior
    if coat: b.inputs["Coat Weight"].default_value = coat
    if trans: b.inputs["Transmission Weight"].default_value = trans
    if sss: b.inputs["Subsurface Weight"].default_value = sss
    if sheen: b.inputs["Sheen Weight"].default_value = sheen
    if emit is not None:
        b.inputs["Emission Color"].default_value = tuple(emit) + (1.0,)
        b.inputs["Emission Strength"].default_value = emit_strength
    if alpha < 1.0:
        b.inputs["Alpha"].default_value = alpha
        try: m.surface_render_method = 'BLENDED'
        except Exception: pass
    _mats[key] = m
    return m

def image_mat(name, rgba_array, rough=0.5, metal=0.0, coat=0.0):
    """rgba_array: numpy float32 (H,W,4) 0..1. Packed into the .blend and embedded in the GLB."""
    import numpy as np
    h, w = rgba_array.shape[:2]
    img = bpy.data.images.new(name + "_img", w, h, alpha=True)
    img.pixels.foreach_set(np.ascontiguousarray(rgba_array, dtype=np.float32).ravel())
    img.pack()
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes.get("Principled BSDF")
    t = nt.nodes.new("ShaderNodeTexImage"); t.image = img
    nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if coat: b.inputs["Coat Weight"].default_value = coat
    return m

def assign(obj, m):
    obj.data.materials.clear(); obj.data.materials.append(m); return obj

# ---------------------------------------------------------------- mesh helpers
def link(obj):
    bpy.context.scene.collection.objects.link(obj); return obj

def from_bmesh(name, bm, m=None, smooth=True):
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    o = link(bpy.data.objects.new(name, me))
    if smooth: shade_smooth(o)
    if m: assign(o, m)
    return o

def shade_smooth(o, angle=40):
    for p in o.data.polygons: p.use_smooth = True
    try:
        mod = o.modifiers.new("Smooth", 'SMOOTH_BY_ANGLE') if False else None
    except Exception: pass
    return o

def lathe(name, profile, m=None, segments=64, smooth=True, cap=True):
    """profile: list of (radius, z) from bottom to top. Revolved around Z. Radius 0 points close the shape."""
    bm = bmesh.new()
    rings = []
    for (r, z) in profile:
        ring = []
        if r <= 1e-6:
            ring = [bm.verts.new((0, 0, z))]
        else:
            for i in range(segments):
                a = 2 * math.pi * i / segments
                ring.append(bm.verts.new((r * math.cos(a), r * math.sin(a), z)))
        rings.append(ring)
    for r0, r1 in zip(rings, rings[1:]):
        if len(r0) == 1 and len(r1) == 1: continue
        if len(r0) == 1:
            for i in range(segments): bm.faces.new((r0[0], r1[i], r1[(i + 1) % segments]))
        elif len(r1) == 1:
            for i in range(segments): bm.faces.new((r0[i], r1[0], r0[(i + 1) % segments]))
        else:
            for i in range(segments):
                bm.faces.new((r0[i], r0[(i + 1) % segments], r1[(i + 1) % segments], r1[i]))
    if cap:
        if len(rings[0]) > 1: bm.faces.new(list(reversed(rings[0])))
        if len(rings[-1]) > 1: bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return from_bmesh(name, bm, m, smooth)

def prim(kind, name, m=None, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1), **kw):
    """kind: cube, uv_sphere, ico_sphere, cylinder, cone, torus. kw passed to the op (radius, depth, vertices, segments...)."""
    op = {"cube": bpy.ops.mesh.primitive_cube_add, "uv_sphere": bpy.ops.mesh.primitive_uv_sphere_add,
          "ico_sphere": bpy.ops.mesh.primitive_ico_sphere_add, "cylinder": bpy.ops.mesh.primitive_cylinder_add,
          "cone": bpy.ops.mesh.primitive_cone_add, "torus": bpy.ops.mesh.primitive_torus_add}[kind]
    op(location=loc, rotation=rot, **kw)
    o = bpy.context.active_object; o.name = name; o.scale = scale
    if kind not in ("cube",): shade_smooth(o)
    if m: assign(o, m)
    return o

def bevel(o, width=0.002, segments=3, angle=30):
    md = o.modifiers.new("Bevel", 'BEVEL'); md.width = width; md.segments = segments
    md.limit_method = 'ANGLE'; md.angle_limit = math.radians(angle); md.harden_normals = False
    return o

def subsurf(o, levels=2):
    md = o.modifiers.new("Subd", 'SUBSURF'); md.levels = levels; md.render_levels = levels; return o

def solidify(o, t=0.002):
    md = o.modifiers.new("Solid", 'SOLIDIFY'); md.thickness = t; return o

def tube(name, points, radius, m=None, res=12, closed=False, bevel_res=4):
    """Curve tube through 3D points (wire, ribbon edge, candy cane, handle). Converted to mesh."""
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
    cu.bevel_depth = radius; cu.bevel_resolution = bevel_res; cu.resolution_u = res
    sp = cu.splines.new('BEZIER'); sp.bezier_points.add(len(points) - 1)
    for bp, p in zip(sp.bezier_points, points):
        bp.co = p; bp.handle_left_type = bp.handle_right_type = 'AUTO'
    sp.use_cyclic_u = closed
    cu.use_fill_caps = True
    o = link(bpy.data.objects.new(name, cu))
    if m: o.data.materials.append(m)
    return to_mesh(o)

def to_mesh(o):
    bpy.context.view_layer.objects.active = o
    for ob in bpy.context.selected_objects: ob.select_set(False)
    o.select_set(True)
    bpy.ops.object.convert(target='MESH')
    return bpy.context.active_object

def apply_mods(o):
    bpy.context.view_layer.objects.active = o
    for md in list(o.modifiers):
        try: bpy.ops.object.modifier_apply(modifier=md.name)
        except Exception: o.modifiers.remove(md)
    return o

def dup(o, loc=None, rot=None, scale=None, linked=True):
    n = o.copy()
    if not linked: n.data = o.data.copy()
    link(n)
    if loc is not None: n.location = loc
    if rot is not None: n.rotation_euler = rot
    if scale is not None: n.scale = scale
    return n

def parent_all(name="Root"):
    root = link(bpy.data.objects.new(name, None))
    for o in bpy.context.scene.objects:
        if o is not root and o.parent is None and o.type in ('MESH', 'CURVE', 'EMPTY'):
            o.parent = root
    return root

# ---------------------------------------------------------------- output
def _bounds():
    mn = Vector((1e9,) * 3); mx = Vector((-1e9,) * 3)
    dg = bpy.context.evaluated_depsgraph_get()
    for o in bpy.context.scene.objects:
        if o.type != 'MESH': continue
        oe = o.evaluated_get(dg)
        for c in oe.bound_box:
            w = o.matrix_world @ Vector(c)
            mn = Vector(map(min, mn, w)); mx = Vector(map(max, mx, w))
    return mn, mx

def studio(sc, mn, mx):
    size = (mx - mn).length
    ctr = (mn + mx) / 2
    # world
    w = bpy.data.worlds.new("World"); sc.world = w; w.use_nodes = True
    bg = w.node_tree.nodes["Background"]; bg.inputs[0].default_value = (0.035, 0.05, 0.08, 1); bg.inputs[1].default_value = 0.6
    def area(nm, loc, energy, color, sz):
        d = bpy.data.lights.new(nm, 'AREA'); d.energy = energy * size * size; d.color = color; d.size = sz * size
        o = link(bpy.data.objects.new(nm, d)); o.location = loc
        dirv = (ctr - Vector(loc)); o.rotation_euler = dirv.to_track_quat('-Z', 'Y').to_euler(); return o
    area("Key", ctr + Vector((1.2, -1.4, 1.5)) * size, 170, (1.0, 0.9, 0.78), 0.8)
    area("Fill", ctr + Vector((-1.6, -0.8, 0.6)) * size, 70, (0.75, 0.85, 1.0), 1.2)
    area("Rim", ctr + Vector((-0.4, 1.6, 1.2)) * size, 200, (1.0, 0.8, 0.6), 0.6)
    # floor disc
    bpy.ops.mesh.primitive_cylinder_add(radius=size * 3, depth=0.001, location=(ctr.x, ctr.y, mn.z - 0.0006), vertices=64)
    fl = bpy.context.active_object; fl.name = "_floor"
    assign(fl, mat("_floor", (0.025, 0.035, 0.05), rough=0.6))
    # camera
    cd = bpy.data.cameras.new("Cam"); cd.lens = 70
    cam = link(bpy.data.objects.new("Cam", cd)); sc.camera = cam
    dirv = Vector((0.62, -1.0, 0.48)).normalized()
    ext = mx - mn
    radius = max(ext.x, ext.y, ext.z) * 0.5 * 1.25 + size * 0.05
    dist = radius / math.tan(cd.angle / 2) * 1.05
    cam.location = ctr + dirv * dist
    cam.rotation_euler = (ctr - cam.location).to_track_quat('-Z', 'Y').to_euler()
    cd.clip_start = dist * 0.01; cd.clip_end = dist * 10
    return fl, cam

def render_thumb(path, res=640, samples=48):
    if os.environ.get("XK_PREVIEW"): res, samples = 360, 12
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = samples
    try: sc.cycles.use_denoising = True
    except Exception: pass
    sc.render.resolution_x = sc.render.resolution_y = res; sc.render.resolution_percentage = 100
    sc.view_settings.view_transform = 'AgX'
    try: sc.view_settings.look = 'AgX - Medium High Contrast'
    except Exception: pass
    sc.render.image_settings.file_format = 'JPEG'; sc.render.image_settings.quality = 88
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)

def finish(slug, meta, thumb=True, samples=48):
    for d in ("models", "thumbs", "blend", "catalog"): os.makedirs(os.path.join(OUT, d), exist_ok=True)
    sc = bpy.context.scene
    mn, mx = _bounds()
    stats = dict(tris=0, objects=0)
    dg = bpy.context.evaluated_depsgraph_get()
    for o in sc.objects:
        if o.type == 'MESH':
            stats["objects"] += 1
            me = o.evaluated_get(dg).to_mesh(); me.calc_loop_triangles(); stats["tris"] += len(me.loop_triangles)
            o.evaluated_get(dg).to_mesh_clear()
    # save .blend (model only)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "blend", slug + ".blend"), compress=True)
    # GLB
    for o in sc.objects: o.select_set(o.type in ('MESH', 'EMPTY'))
    bpy.ops.export_scene.gltf(filepath=os.path.join(OUT, "models", slug + ".glb"), export_format='GLB',
                              use_selection=True, export_apply=True, export_yup=True)
    if thumb:
        fl, cam = studio(sc, mn, mx)
        render_thumb(os.path.join(OUT, "thumbs", slug + ".jpg"), samples=samples)
    ext = mx - mn
    entry = dict(slug=slug, **meta, dims_m=[round(ext.x, 4), round(ext.y, 4), round(ext.z, 4)], **stats,
                 glb=f"models/{slug}.glb", thumb=f"thumbs/{slug}.jpg", blend=f"blend/{slug}.blend")
    json.dump(entry, open(os.path.join(OUT, "catalog", slug + ".json"), "w"), indent=1)
    print("DONE", json.dumps(entry))
    return entry
