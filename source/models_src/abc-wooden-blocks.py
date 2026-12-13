"""Stack of six classic wooden alphabet blocks (1.75 in / 44.5 mm basswood cubes).
Construction follows classic embossed ABC blocks: each face has a natural-wood raised border frame around a
recessed field about 1 mm deep, and the letter / number / picture is left standing proud in the field and
painted. Edges are softened and handled-looking (rounded, grimy toward the edges). Side faces show long grain,
two opposite faces show end grain with growth rings. Stacked 3-2-1 with the slight misalignment of a child's stack."""
import math, os, bmesh
import numpy as np
import bpy
from mathutils import Matrix, Vector
import xk

META = dict(name="ABC Wooden Blocks", category="Toys",
            real_size="six 44.5 mm (1.75 in) cubes; stack approx. 140 mm wide x 133 mm tall",
            description="A 3-2-1 stack of basswood alphabet blocks with raised, painted letters, numbers and pictures (star, heart, tree, bell, apple, house) inside recessed, framed faces, with softened, worn edges and visible end grain.",
            reference="Classic embossed alphabet blocks (Uncle Goose classic ABC blocks: 1.75 in basswood cubes, framed faces with letters, numbers and pictures)")

S = 0.0445          # block edge
BORDER = 0.0036     # frame width
DEPTH = 0.0010      # field recess depth
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"

RED = (0.52, 0.035, 0.03); BLUE = (0.03, 0.11, 0.42); GREEN = (0.03, 0.27, 0.08)
ORANGE = (0.75, 0.27, 0.02); PURPLE = (0.24, 0.05, 0.33); YELLOW = (0.80, 0.58, 0.05)

# face order: +X, -X, +Y, -Y, +Z, -Z   ; ('L', char) letter/number, ('P', shape)
BLOCKS = [
    [("L", "A", RED), ("L", "N", BLUE), ("P", "apple", RED), ("L", "B", GREEN), ("L", "C", ORANGE), ("P", "star", YELLOW)],
    [("P", "heart", RED), ("L", "O", GREEN), ("L", "P", PURPLE), ("L", "D", BLUE), ("L", "E", RED), ("L", "3", GREEN)],
    [("L", "F", PURPLE), ("P", "bell", YELLOW), ("L", "Q", RED), ("P", "tree", GREEN), ("L", "G", BLUE), ("L", "R", ORANGE)],
    [("L", "H", GREEN), ("L", "S", RED), ("P", "house", BLUE), ("L", "I", ORANGE), ("P", "star", RED), ("L", "1", PURPLE)],
    [("L", "J", BLUE), ("L", "T", ORANGE), ("L", "U", GREEN), ("P", "star", YELLOW), ("L", "K", RED), ("L", "2", BLUE)],
    [("L", "L", ORANGE), ("P", "tree", GREEN), ("L", "V", RED), ("L", "M", PURPLE), ("P", "heart", RED), ("L", "W", BLUE)],
]

# ----------------------------------------------------------------- textures
def wood_side(seed):
    n = 512
    rng = np.random.default_rng(seed)
    u = np.linspace(0, 1, n)[None, :]; v = np.linspace(0, 1, n)[:, None]
    wob = np.cumsum(rng.normal(0, 1, (n, 1)), 0) * 0.004
    lines = 0.5 + 0.5 * np.sin((u + wob + 0.02 * np.sin(v * 7)) * 2 * math.pi * 26)
    lines = lines ** 3
    fine = rng.normal(0, 1, (1, n)) * 0.02
    base = np.array([0.80, 0.66, 0.47])
    col = base[None, None, :] * (1 - 0.07 * lines[..., None] + fine[..., None])
    return grime(col)

def wood_end(seed):
    n = 512
    rng = np.random.default_rng(seed)
    u = np.linspace(0, 1, n)[None, :]; v = np.linspace(0, 1, n)[:, None]
    cx, cy = -0.6 + rng.random() * 0.3, -0.4 + rng.random() * 0.3     # pith far outside the block
    d = np.hypot(u - cx, v - cy)
    rings = 0.5 + 0.5 * np.sin(d * 2 * math.pi * 30 + 0.3 * np.sin(np.arctan2(v - cy, u - cx) * 9))
    rings = rings ** 4
    pores = rng.random((n, n)) * 0.04
    base = np.array([0.74, 0.60, 0.42])
    col = base[None, None, :] * (1 - 0.14 * rings[..., None] - pores[..., None])
    return grime(col)

def grime(col):
    n = col.shape[0]
    u = np.linspace(0, 1, n)[None, :]; v = np.linspace(0, 1, n)[:, None]
    d = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v))
    g = 0.22 * np.exp(-d / 0.035)
    # soft handling marks: low-frequency mottling, strongest near the edges
    blot = 0.5 + 0.25 * np.sin(u * 23.0 + 1.3) * np.sin(v * 17.0 + 0.4) + 0.25 * np.sin(u * 7.0 + v * 11.0)
    col = col * (1 - g[..., None] - 0.06 * blot[..., None] * np.exp(-d / 0.08)[..., None])
    out = np.ones((n, n, 4), np.float32); out[..., :3] = np.clip(col, 0, 1)
    return out

# ----------------------------------------------------------------- block core
NORMALS = [Vector((1, 0, 0)), Vector((-1, 0, 0)), Vector((0, 1, 0)), Vector((0, -1, 0)), Vector((0, 0, 1)), Vector((0, 0, -1))]

def block_core(name, m_side, m_end, seed):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=S)
    rng = np.random.default_rng(seed)
    # handled wear: corners knocked in a little, unevenly
    for v in bm.verts:
        v.co -= v.co.normalized() * float(rng.random()) * 0.00035
    faces = list(bm.faces)
    bmesh.ops.inset_individual(bm, faces=faces, thickness=BORDER, depth=-DEPTH, use_even_offset=True)
    uv = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        n = f.normal
        ax = max(range(3), key=lambda i: abs(n[i]))
        a, b = [(1, 2), (0, 2), (0, 1)][ax]
        f.material_index = 1 if ax == 2 else 0
        for l in f.loops:
            c = l.vert.co
            l[uv].uv = ((c[a] + S / 2) / S, (c[b] + S / 2) / S)
    o = xk.from_bmesh(name, bm, None, smooth=False)
    o.data.materials.append(m_side); o.data.materials.append(m_end)
    xk.bevel(o, 0.0014, 3, angle=30)
    return o

# ----------------------------------------------------------------- raised relief (letters / pictures)
def curve_obj(name, polys, m, ext, bev):
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '2D'; cu.fill_mode = 'BOTH'
    cu.extrude = ext; cu.bevel_depth = bev; cu.bevel_resolution = 1
    for poly in polys:
        sp = cu.splines.new('POLY'); sp.points.add(len(poly) - 1)
        for p, (x, y) in zip(sp.points, poly): p.co = (x, y, 0, 1)
        sp.use_cyclic_u = True
    o = xk.link(bpy.data.objects.new(name, cu)); o.data.materials.append(m)
    return xk.to_mesh(o)

def text_obj(name, ch, m, ext, bev):
    cu = bpy.data.curves.new(name, 'FONT'); cu.body = ch; cu.size = 0.034
    if os.path.exists(FONT):
        try: cu.font = bpy.data.fonts.load(FONT, check_existing=True)
        except Exception: pass
    cu.extrude = ext; cu.bevel_depth = bev; cu.bevel_resolution = 1; cu.resolution_u = 5
    cu.align_x = 'CENTER'
    o = xk.link(bpy.data.objects.new(name, cu)); o.data.materials.append(m)
    return xk.to_mesh(o)

def shape_polys(kind):
    P = []
    if kind == "star":
        pts = []
        for i in range(10):
            a = math.pi / 2 + i * math.pi / 5
            r = 0.0145 if i % 2 == 0 else 0.0058
            pts.append((r * math.cos(a), r * math.sin(a)))
        P.append(pts)
    elif kind == "heart":
        pts = []
        for i in range(64):
            t = 2 * math.pi * i / 64
            x = 16 * math.sin(t) ** 3
            y = 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)
            pts.append((x * 0.00085, y * 0.00085 + 0.001))
        P.append(pts)
    elif kind == "tree":
        tiers = [(-0.006, 0.0135, 0.004), (0.0015, 0.0105, 0.010), (0.008, 0.0072, 0.015)]
        pts = [(-0.0022, -0.0125), (0.0022, -0.0125), (0.0022, -0.0075)]
        # right side going up
        pts += [(0.0135, -0.0075), (0.005, 0.0)]
        pts += [(0.0105, 0.0), (0.0035, 0.0065)]
        pts += [(0.0075, 0.0065), (0.0, 0.0145)]
        right = pts[3:]
        left = [(-x, y) for (x, y) in reversed(right[:-1])]
        pts = pts + left + [(-0.0022, -0.0075)]
        P.append(pts)
    elif kind == "bell":
        prof = [(0.0125, -0.009), (0.0118, -0.0075), (0.0090, -0.0055), (0.0075, 0.000), (0.0068, 0.006),
                (0.0052, 0.0095), (0.0030, 0.0112), (0.0012, 0.0118)]
        right = prof
        left = [(-x, y) for (x, y) in reversed(prof)]
        P.append(right + left)
        # clapper
        P.append([(0.0026 * math.cos(2 * math.pi * i / 20), -0.0112 + 0.0026 * math.sin(2 * math.pi * i / 20)) for i in range(20)])
        # hanging loop knob
        P.append([(0.0018 * math.cos(2 * math.pi * i / 16), 0.0134 + 0.0018 * math.sin(2 * math.pi * i / 16)) for i in range(16)])
    elif kind == "apple":
        pts = []
        for i in range(72):
            t = 2 * math.pi * i / 72
            r = 0.0115 * (1 - 0.16 * math.cos(t - math.pi / 2) ** 8 - 0.05 * math.cos(t + math.pi / 2) ** 8)
            # top dimple
            r *= 1 - 0.18 * math.exp(-((t - math.pi / 2) / 0.35) ** 2)
            pts.append((r * math.cos(t) * 1.05, r * math.sin(t) - 0.0015))
        P.append(pts)
        P.append([(-0.0008, 0.0085), (0.0008, 0.0085), (0.0016, 0.0140), (0.0002, 0.0140)])           # stem
        leaf = [(0.0015 + 0.0060 * t, 0.0110 + 0.0040 * t + 0.0018 * math.sin(math.pi * t)) for t in np.linspace(0, 1, 10)]
        leaf += [(0.0015 + 0.0060 * t, 0.0110 + 0.0040 * t - 0.0016 * math.sin(math.pi * t)) for t in np.linspace(1, 0, 10)[1:-1]]
        P.append(leaf)
    elif kind == "house":
        outer = [(-0.0115, -0.0125), (0.0115, -0.0125), (0.0115, 0.0020), (0.0145, 0.0020), (0.0, 0.0140),
                 (-0.0145, 0.0020), (-0.0115, 0.0020)]
        P.append(outer)
        P.append([(-0.0030, -0.0125 + 0.0001), (-0.0030, -0.0040), (0.0030, -0.0040), (0.0030, -0.0125 + 0.0001)][::-1])  # door (hole)
        P.append([(0.0050, -0.0040), (0.0090, -0.0040), (0.0090, 0.0000), (0.0050, 0.0000)][::-1])   # window hole
    return P

def recenter_fit(o, maxw, maxh):
    vs = [v.co for v in o.data.vertices]
    mn = Vector((min(v.x for v in vs), min(v.y for v in vs), min(v.z for v in vs)))
    mx = Vector((max(v.x for v in vs), max(v.y for v in vs), max(v.z for v in vs)))
    c = (mn + mx) / 2
    k = min(1.0, maxw / (mx.x - mn.x), maxh / (mx.y - mn.y))
    for v in o.data.vertices:
        v.co.x = (v.co.x - c.x) * k; v.co.y = (v.co.y - c.y) * k; v.co.z = v.co.z - c.z
    return mx.z - mn.z

def face_matrix(i):
    n = NORMALS[i]
    up = Vector((0, 0, 1)) if i < 4 else (Vector((0, 1, 0)) if i == 4 else Vector((0, -1, 0)))
    x = up.cross(n).normalized()          # right-hand as seen from outside the face
    m3 = Matrix((x, up, n)).transposed()
    return m3

def build_block(idx, paints):
    m_side = xk.image_mat(f"Basswood side {idx}", wood_side(10 + idx), rough=0.62)
    m_end = xk.image_mat(f"Basswood end {idx}", wood_end(20 + idx), rough=0.7)
    parts = [block_core(f"Block{idx}", m_side, m_end, 100 + idx)]
    ext, bev = 0.00032, 0.00012
    for fi, (kind, val, col) in enumerate(BLOCKS[idx]):
        m = paints[col]
        if kind == "L":
            o = text_obj(f"B{idx}_{val}", val, m, ext, bev)
            th = recenter_fit(o, 0.031, 0.029)
        else:
            o = curve_obj(f"B{idx}_{val}", shape_polys(val), m, ext, bev)
            th = recenter_fit(o, 0.031, 0.030)
        floor = S / 2 - DEPTH
        zc = floor - 0.0001 + th / 2          # seated into the field, top just under the frame
        m3 = face_matrix(fi)
        o.matrix_world = Matrix.Translation(NORMALS[fi] * zc) @ m3.to_4x4()
        xk.shade_smooth(o)
        parts.append(o)
    # join into one object
    for ob in bpy.context.selected_objects: ob.select_set(False)
    for p in parts: p.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    b = bpy.context.active_object
    return b

def build():
    paints = {c: xk.mat(f"Paint {i}", c, rough=0.45, coat=0.25) for i, c in enumerate([RED, BLUE, GREEN, ORANGE, PURPLE, YELLOW])}
    g = 0.0015
    # (x, y, z, rot_z deg, extra rotation to choose which faces show)
    layout = [(-(S + g), 0.002, 0, 3.5), (0.0, -0.0015, 0, -2.0), (S + g, 0.0025, 0, 4.5),
              (-(S + g) / 2 + 0.002, 0.001, S, -5.0), ((S + g) / 2 + 0.001, -0.002, S, 6.0),
              (0.003, 0.0, 2 * S, 11.0)]
    for i, (x, y, z, rz) in enumerate(layout):
        b = build_block(i, paints)
        b.matrix_world = Matrix.Translation((x, y, z + S / 2)) @ Matrix.Rotation(math.radians(rz), 4, 'Z')
        bpy.context.view_layer.update()
        for ob in bpy.context.selected_objects: ob.select_set(False)
        b.select_set(True); bpy.context.view_layer.objects.active = b
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        b.name = f"AlphabetBlock_{i + 1}"
