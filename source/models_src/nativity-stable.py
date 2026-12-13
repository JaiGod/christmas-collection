"""Wooden nativity stable (creche) with thatched roof, straw-filled manger and simple carved, painted figures.
Reference: tabletop wooden creche stables 10.5-16 in wide (Fontanini 10.5 in wooden stable, 16 in wooden nativity stables)
for 4-5 in figure scale; Ostheimer / Erzgebirge style simple carved and painted wooden figures."""
import math, bmesh
import numpy as np
import xk
from mathutils import Vector, Matrix, Euler

META = dict(name="Wooden Nativity Stable", category="Decor",
            real_size="44 x 28 cm base, 52 cm across thatch eaves, 46 cm tall to gable star; Joseph figure 14.5 cm with staff",
            description="Rustic post-and-plank wooden creche with a layered straw-thatch roof, gable star, straw-filled V-trough manger on X-legs, and simple carved painted figures of Mary, Joseph, the swaddled baby and a lying sheep.",
            reference="Tabletop wooden creche stables 10.5-16 in wide (Fontanini 10.5 in wooden stable, 16 in wooden nativity stables) for 4-5 in figures; Ostheimer-style simple carved figures")

RNG = np.random.default_rng(11)

# ---------------------------------------------------------------- textures
def grain_tex(name, base, dark, size=512, rough=0.7, seed=1, rings=22.0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size] / size
    n = np.zeros_like(x)
    for f, a in ((3, 0.5), (7, 0.25), (17, 0.12)):
        ph = rng.uniform(0, 6.28, 2)
        n += a * np.sin(2 * math.pi * f * y + ph[0]) * np.sin(2 * math.pi * (f * 0.5) * x + ph[1])
    v = (np.sin(2 * math.pi * (rings * y + 1.3 * n + 0.3 * x)) * 0.5 + 0.5) ** 3
    fine = rng.normal(0, 1, (size, size)).cumsum(axis=1)
    fine = (fine - fine.mean(axis=1, keepdims=True)) / (fine.std() + 1e-6)
    t = np.clip(0.7 * v + 0.12 * fine, 0, 1)[..., None]
    rgb = np.array(base)[None, None] * (1 - t) + np.array(dark)[None, None] * t
    return xk.image_mat(name, np.concatenate([rgb, np.ones((size, size, 1))], axis=2).astype(np.float32), rough=rough)

def straw_tex(name, size=512):
    """Thatch: dense stalks running along V (u varies across stalks)."""
    rng = np.random.default_rng(3)
    x = np.arange(size)
    cols = np.zeros((size, 3))
    base = np.array([0.66, 0.50, 0.26]); dark = np.array([0.38, 0.27, 0.13]); light = np.array([0.84, 0.70, 0.42])
    k = 0
    while k < size:
        w = rng.integers(2, 6)
        c = rng.choice([0, 1, 2], p=[0.55, 0.25, 0.2])
        col = [base, dark, light][c] * rng.uniform(0.9, 1.05)
        cols[k:k + w] = col; cols[k + w - 1] = col * 0.6   # shadow between stalks
        k += w
    img = np.repeat(cols[None, :, :], size, axis=0)
    # stalk ends / breaks along the length
    v = np.arange(size)[:, None] / size
    img *= (0.88 + 0.12 * np.abs(np.sin(2 * math.pi * (6 * v + rng.uniform(0, 1, size)[None, :]))))[..., None]
    return xk.image_mat(name, np.concatenate([np.clip(img, 0, 1), np.ones((size, size, 1))], axis=2).astype(np.float32), rough=0.85)

# ---------------------------------------------------------------- helpers
def box(name, size, m, loc=(0, 0, 0), rot=(0, 0, 0), uv_scale=0.25, bev=0.0012):
    sx, sy, sz = size
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= sx; v.co.y *= sy; v.co.z *= sz
    uvl = bm.loops.layers.uv.new()
    # grain runs along the longest axis
    longest = max(range(3), key=lambda i: size[i])
    for f in bm.faces:
        ax = max(range(3), key=lambda i: abs(f.normal[i]))
        other = [i for i in range(3) if i != ax]
        if longest in other:
            a1 = longest; a2 = [i for i in other if i != longest][0]
        else:
            a1, a2 = other
        for l in f.loops:
            p = l.vert.co
            l[uvl].uv = (p[a2] / uv_scale, p[a1] / uv_scale)
    o = xk.from_bmesh(name, bm, m, smooth=False)
    o.location = loc; o.rotation_euler = rot
    if bev: xk.bevel(o, bev, 2)
    return o

def prism_x(name, pts_yz, x0, x1, m, uv_scale=0.25, bev=0.0008):
    """Extrude polygon given in (y,z) between x0..x1 (planks with sloped tops)."""
    bm = bmesh.new()
    a = [bm.verts.new((x0, y, z)) for y, z in pts_yz]
    b = [bm.verts.new((x1, y, z)) for y, z in pts_yz]
    n = len(a)
    bm.faces.new(a[::-1]); bm.faces.new(b)
    for i in range(n):
        bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    uvl = bm.loops.layers.uv.new()
    for f in bm.faces:
        for l in f.loops:
            p = l.vert.co
            l[uvl].uv = ((p.x + p.y) / uv_scale, p.z / uv_scale)
    o = xk.from_bmesh(name, bm, m, smooth=False)
    if bev: xk.bevel(o, bev, 2)
    return o

def thatch_panel(name, L, Wd, th, m, nu=40, nv=60):
    """Thatch slab in local coords: x 0..L down-slope (0 = ridge), y -Wd/2..Wd/2, z 0..th (+ lumps).
    Eave edge (x=L) is ragged and thinner like trimmed straw; top surface has irregular bundle lumps."""
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new()
    top, bot = [], []
    ph = RNG.uniform(0, 6.28, 4)
    coarse = RNG.uniform(-1, 1, (7, 34))          # straw bundle heights (courses x bundles)
    def bundle(u, v):
        a = u * 6; b = v * 33
        i0, j0 = int(min(a, 5.999)), int(min(b, 32.999)); fa, fb = a - i0, b - j0
        c = coarse
        return ((c[i0, j0] * (1 - fb) + c[i0, j0 + 1] * fb) * (1 - fa) + (c[i0 + 1, j0] * (1 - fb) + c[i0 + 1, j0 + 1] * fb) * fa)
    for i in range(nu + 1):
        rt, rb = [], []
        for j in range(nv + 1):
            u = i / nu; v = j / nv
            x = u * L
            y = -Wd / 2 + v * Wd
            # course steps (layered thatch) + bundle lumps
            course = 0.006 * ((u * 5) % 1.0) ** 1.5          # each course thickens toward its butt end
            lump = 0.0022 * bundle(u, v) + 0.0006 * RNG.uniform(-1, 1)
            z = th + course + lump
            if i == nu:
                x += RNG.uniform(-0.004, 0.006); z *= 0.75
            rt.append(bm.verts.new((x, y, z)))
            rb.append(bm.verts.new((x, y, 0.0)))
        top.append(rt); bot.append(rb)
    faces = []
    for i in range(nu):
        for j in range(nv):
            faces.append(bm.faces.new((top[i][j], top[i + 1][j], top[i + 1][j + 1], top[i][j + 1])))
            faces.append(bm.faces.new((bot[i][j], bot[i][j + 1], bot[i + 1][j + 1], bot[i + 1][j])))
    for i in range(nu):   # side edges
        faces.append(bm.faces.new((top[i][0], bot[i][0], bot[i + 1][0], top[i + 1][0])))
        faces.append(bm.faces.new((top[i][nv], top[i + 1][nv], bot[i + 1][nv], bot[i][nv])))
    for j in range(nv):   # ridge and eave edges
        faces.append(bm.faces.new((top[0][j], top[0][j + 1], bot[0][j + 1], bot[0][j])))
        faces.append(bm.faces.new((top[nu][j], bot[nu][j], bot[nu][j + 1], top[nu][j + 1])))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        for l in f.loops:
            p = l.vert.co
            l[uvl].uv = (p.y / 0.12, (p.x + p.z) / 0.25)   # stalks run down-slope
    return xk.from_bmesh(name, bm, m, smooth=True)

def straws(name, n, center, spread, m, length=(0.02, 0.04), zjit=0.004, horiz=True, r=0.0006):
    bm = bmesh.new()
    for k in range(n):
        L = RNG.uniform(*length)
        ret = bmesh.ops.create_cone(bm, cap_ends=False, segments=4, radius1=r, radius2=r * 0.8, depth=L)
        vs = ret["verts"]
        yaw = RNG.uniform(0, 2 * math.pi)
        pitch = RNG.uniform(1.2, 1.95) if horiz else RNG.uniform(0, 1.0)
        rot = Euler((pitch, 0, yaw)).to_matrix()
        p = Vector(center) + Vector((RNG.uniform(-spread[0], spread[0]), RNG.uniform(-spread[1], spread[1]), RNG.uniform(0, zjit)))
        for v in vs:
            v.co = rot @ v.co + p
    return xk.from_bmesh(name, bm, m, smooth=True)

# ---------------------------------------------------------------- figures
def figure_joseph(x, y, rotz, robe, cloak, skin, hair, wood):
    g = []
    prof = [(0, 0), (0.021, 0), (0.022, 0.004), (0.019, 0.03), (0.017, 0.06), (0.0165, 0.08), (0.0175, 0.088),
            (0.016, 0.094), (0.011, 0.099), (0.006, 0.101), (0, 0.101)]
    g.append(xk.lathe("Joseph robe", prof, robe, segments=40))
    # cloak / mantle draped over shoulders and back (lathe sector built as full shell slightly larger, cut by scaling)
    cl = xk.lathe("Joseph mantle", [(0.0, 0.098), (0.012, 0.099), (0.019, 0.092), (0.0205, 0.075), (0.022, 0.04), (0.0235, 0.008),
                                   (0.0225, 0.006), (0.0205, 0.04), (0.019, 0.075), (0.0175, 0.09), (0.011, 0.096), (0.0, 0.0955)], cloak, segments=40)
    cl.scale = (1.0, 0.92, 1.0)
    # open the mantle at the front: delete front-facing verts
    bm = bmesh.new(); bm.from_mesh(cl.data)
    kill = [v for v in bm.verts if v.co.y < -0.008 and v.co.z < 0.094]
    bmesh.ops.delete(bm, geom=kill, context='VERTS'); bm.to_mesh(cl.data); bm.free()
    xk.solidify(cl, 0.0015)
    g.append(cl)
    g.append(xk.prim("cylinder", "Joseph neck", skin, loc=(0, 0, 0.104), radius=0.005, depth=0.008, vertices=16))
    g.append(xk.prim("uv_sphere", "Joseph head", skin, loc=(0, 0, 0.114), radius=0.0105, segments=24, ring_count=16))
    hr = xk.prim("uv_sphere", "Joseph hair", hair, loc=(0, 0.0015, 0.1165), radius=0.0112, segments=24, ring_count=16)
    hr.scale = (1, 1, 0.92)
    bm = bmesh.new(); bm.from_mesh(hr.data)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.y < -0.004 and v.co.z < 0.006], context='VERTS'); bm.to_mesh(hr.data); bm.free()
    g.append(hr)
    beard = xk.prim("uv_sphere", "Joseph beard", hair, loc=(0, -0.0075, 0.108), radius=0.0062, segments=16, ring_count=10)
    beard.scale = (1.15, 0.7, 1.1); g.append(beard)
    # arms: carved sleeves meeting in front holding a staff
    for s in (-1, 1):
        g.append(xk.tube(f"Joseph sleeve {s}", [(s * 0.017, 0.0, 0.088), (s * 0.019, -0.006, 0.072), (s * 0.010, -0.019, 0.066)], 0.0048, robe))
    g.append(xk.prim("uv_sphere", "Joseph hands", skin, loc=(0.006, -0.022, 0.066), radius=0.0045, segments=12, ring_count=8))
    g.append(xk.prim("cylinder", "Joseph staff", wood, loc=(0.008, -0.024, 0.068), radius=0.0018, depth=0.136, vertices=10))
    hook = xk.tube("Staff crook", [(0.008, -0.024, 0.135), (0.008, -0.024, 0.143), (0.013, -0.024, 0.147), (0.017, -0.024, 0.142)], 0.0017, wood)
    g.append(hook)
    _place(g, x, y, rotz)

def figure_mary(x, y, rotz, robe, veil, skin):
    g = []
    # kneeling: wide low skirt mass, upright torso
    prof = [(0, 0), (0.024, 0), (0.025, 0.004), (0.023, 0.018), (0.017, 0.03), (0.0135, 0.05), (0.0125, 0.062), (0.0095, 0.068), (0, 0.069)]
    body = xk.lathe("Mary robe", prof, robe, segments=40)
    body.scale = (1.0, 1.25, 1.0)
    g.append(body)
    g.append(xk.prim("cylinder", "Mary neck", skin, loc=(0, 0, 0.071), radius=0.0042, depth=0.007, vertices=16))
    g.append(xk.prim("uv_sphere", "Mary head", skin, loc=(0, 0, 0.0795), radius=0.0092, segments=24, ring_count=16))
    # veil: hood over head flowing down the back to the ground
    v = xk.lathe("Mary veil", [(0.0, 0.0915), (0.006, 0.0905), (0.0102, 0.085), (0.0112, 0.078), (0.0145, 0.068), (0.020, 0.045), (0.026, 0.018), (0.027, 0.002)],
                 veil, segments=40, cap=False)
    v.scale = (1.0, 1.25, 1.0)
    bm = bmesh.new(); bm.from_mesh(v.data)
    bmesh.ops.delete(bm, geom=[q for q in bm.verts if q.co.y < -0.004 and q.co.z < 0.088], context='VERTS'); bm.to_mesh(v.data); bm.free()
    xk.solidify(v, 0.0016)
    g.append(v)
    # hands folded in prayer
    for s in (-1, 1):
        g.append(xk.tube(f"Mary sleeve {s}", [(s * 0.012, -0.002, 0.063), (s * 0.010, -0.014, 0.053), (s * 0.003, -0.02, 0.056)], 0.0038, robe))
    hp = xk.prim("uv_sphere", "Mary hands", skin, loc=(0, -0.022, 0.059), radius=0.0038, segments=12, ring_count=8)
    hp.scale = (0.8, 0.8, 1.4); g.append(hp)
    _place(g, x, y, rotz)

def figure_sheep(x, y, rotz, wool, face):
    g = []
    b = xk.prim("uv_sphere", "Sheep body", wool, loc=(0, 0, 0.016), radius=0.02, segments=24, ring_count=14)
    b.scale = (0.85, 1.4, 0.8)
    # wool texture as carved lumps
    for k in range(14):
        a = RNG.uniform(0, 2 * math.pi); zz = RNG.uniform(0.012, 0.028); yy = RNG.uniform(-0.022, 0.022)
        rr = 0.016 * math.sqrt(max(0.1, 1 - (yy / 0.028) ** 2))
        g.append(xk.prim("uv_sphere", f"Wool tuft {k}", wool, loc=(rr * math.cos(a) * 0.95, yy, min(zz, 0.012 + rr * 0.9)), radius=0.0065, segments=10, ring_count=6))
    g.append(b)
    h = xk.prim("uv_sphere", "Sheep head", face, loc=(0, -0.031, 0.026), radius=0.0085, segments=16, ring_count=10)
    h.scale = (0.8, 1.3, 0.9); h.rotation_euler = (0.5, 0, 0); g.append(h)
    for s in (-1, 1):
        e = xk.prim("uv_sphere", f"Sheep ear {s}", face, loc=(s * 0.008, -0.027, 0.031), radius=0.004, segments=10, ring_count=6)
        e.scale = (1.6, 0.6, 0.4); g.append(e)
    # folded legs under the body
    for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        g.append(xk.prim("uv_sphere", "Sheep leg", face, loc=(sx * 0.013, sy * 0.016 - 0.004, 0.004), radius=0.004, segments=10, ring_count=6))
    _place(g, x, y, rotz)

def _place(objs, x, y, rotz):
    root = xk.link(__import__("bpy").data.objects.new("grp", None))
    for o in objs: o.parent = root
    root.location = (x, y, 0); root.rotation_euler = (0, 0, rotz)

# ---------------------------------------------------------------- build
def build():
    rough_wood = grain_tex("Weathered pine", (0.52, 0.38, 0.24), (0.30, 0.20, 0.12), seed=3)
    post_wood = grain_tex("Dark stained posts", (0.40, 0.27, 0.16), (0.22, 0.14, 0.08), seed=8, rings=30)
    base_wood = grain_tex("Base board", (0.46, 0.33, 0.21), (0.28, 0.18, 0.10), seed=9)
    thatch = straw_tex("Thatch straw")
    straw_m = xk.mat("Loose straw", (0.72, 0.55, 0.24), rough=0.75)
    skin = xk.mat("Painted skin", (0.78, 0.55, 0.42), rough=0.6, sss=0.05)
    blue = xk.mat("Painted blue veil", (0.10, 0.22, 0.52), rough=0.6)
    red = xk.mat("Painted madder robe", (0.55, 0.12, 0.10), rough=0.6)
    brown = xk.mat("Painted brown robe", (0.32, 0.18, 0.09), rough=0.65)
    green = xk.mat("Painted green mantle", (0.17, 0.30, 0.16), rough=0.65)
    hair = xk.mat("Painted dark hair", (0.10, 0.06, 0.035), rough=0.6)
    cream = xk.mat("Painted white", (0.86, 0.82, 0.72), rough=0.6)
    swaddle = xk.mat("Painted swaddle", (0.88, 0.85, 0.78), rough=0.6)
    gold = xk.mat("Gold leaf star", (0.88, 0.68, 0.28), rough=0.3, metal=1.0)

    BW, BD, BT = 0.44, 0.28, 0.022   # base board
    box("Base board", (BW, BD, BT), base_wood, loc=(0, 0, BT / 2), bev=0.003)
    z0 = BT
    W, D = 0.38, 0.22                # post footprint (outer)
    PS = 0.022                       # post section
    EAVE = z0 + 0.21
    RIDGE = z0 + 0.315
    px, py = W / 2 - PS / 2, D / 2 - PS / 2
    for sx in (-1, 1):
        for sy in (-1, 1):
            box(f"Post {sx}{sy}", (PS, PS, EAVE - z0), post_wood, loc=(sx * px, sy * py, (z0 + EAVE) / 2), bev=0.002)
    # wall plates (top beams) along Y on both sides, lintel across front & back
    box("Plate L", (PS, D + 0.02, 0.018), post_wood, loc=(-px, 0, EAVE + 0.009))
    box("Plate R", (PS, D + 0.02, 0.018), post_wood, loc=(px, 0, EAVE + 0.009))
    box("Front lintel", (W - 2 * PS, 0.016, 0.02), post_wood, loc=(0, -py, EAVE - 0.01))
    # roof frame: front & back rafter pairs, ridge beam
    pitch = math.atan2(RIDGE - (EAVE + 0.018), px)
    rl = math.hypot(px, RIDGE - (EAVE + 0.018)) + 0.035
    for yy in (-D / 2 - 0.004, D / 2 - PS / 2, 0.0):
        for s in (-1, 1):
            cx = s * px / 2; cz = (EAVE + 0.018 + RIDGE) / 2
            box(f"Rafter {yy:.2f} {s}", (rl, 0.016, 0.018), post_wood, loc=(cx + s * 0.012 * math.cos(pitch), yy, cz - 0.012 * math.sin(pitch)),
                rot=(0, s * pitch, 0))
    box("Ridge beam", (0.02, D + 0.07, 0.02), post_wood, loc=(0, -0.012, RIDGE - 0.004), rot=(0, math.pi / 4, 0))
    # back wall: vertical planks with sloped tops following the gable
    nplank = 9
    pw = (W - 2 * PS) / nplank
    yb = D / 2 - 0.006
    for i in range(nplank):
        xa = -W / 2 + PS + i * pw + 0.0008
        xb = xa + pw - 0.0016
        def topz(xx):
            return EAVE + 0.018 + (px - abs(xx)) * math.tan(pitch) - 0.01
        L = RNG.uniform(-0.004, 0.0)
        bm = bmesh.new()
        pts = [(xa, z0), (xb, z0), (xb, topz(xb) + L), (xa, topz(xa) + L)]
        if xa < 0 < xb: pts = [(xa, z0), (xb, z0), (xb, topz(xb) + L), (0, topz(0) + L), (xa, topz(xa) + L)]
        a = [bm.verts.new((x, yb - 0.004, z)) for x, z in pts]
        b = [bm.verts.new((x, yb + 0.004, z)) for x, z in pts]
        bm.faces.new(a); bm.faces.new(b[::-1])
        for k in range(len(a)): bm.faces.new((a[k], b[k], b[(k + 1) % len(a)], a[(k + 1) % len(a)]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        uvl = bm.loops.layers.uv.new()
        for f in bm.faces:
            for l in f.loops:
                p = l.vert.co; l[uvl].uv = ((p.x + p.y) / 0.25 + i * 0.37, p.z / 0.25)
        o = xk.from_bmesh(f"Back plank {i}", bm, rough_wood, smooth=False)
        xk.bevel(o, 0.0008, 1)
    # side walls: horizontal boards, lower 2/3 closed, top left open (ventilation, like a real stall)
    for s in (-1, 1):
        for k in range(3):
            h = 0.044
            zc = z0 + 0.004 + k * (h + 0.003) + h / 2
            o = box(f"Side board {s}{k}", (0.009, D - 2 * PS, h), rough_wood, loc=(s * (px + 0.004), 0, zc), bev=0.0012)
            o.rotation_euler = (RNG.uniform(-0.01, 0.01), 0, 0)
    # thatched roof: two thick straw panels on the rafters + ridge roll
    over_eave = 0.05
    Lr = math.hypot(px + PS / 2, RIDGE - EAVE) + over_eave
    TD = D + 0.09
    for s in (-1, 1):
        tp = thatch_panel(f"Thatch {s}", Lr, TD, 0.03, thatch)
        # local x runs down-slope; place ridge edge at (0, RIDGE)
        tp.rotation_euler = (0, pitch, 0) if s > 0 else (0, pitch, math.pi)
        tp.location = (0, -0.025, RIDGE + 0.004)
    ridge_roll = xk.prim("cylinder", "Thatch ridge roll", None, loc=(0, -0.025, RIDGE + 0.032), rot=(math.pi / 2, 0, 0), radius=0.022, depth=TD + 0.006, vertices=24)
    ridge_roll.scale = (1.0, 0.75, 1.0)
    bm = bmesh.new(); bm.from_mesh(ridge_roll.data)
    uvl = bm.loops.layers.uv.new()
    for f in bm.faces:
        for l in f.loops:
            p = l.vert.co; l[uvl].uv = (math.atan2(p.x, p.y) * 0.4, p.z / 0.12)
    bm.to_mesh(ridge_roll.data); bm.free()
    xk.assign(ridge_roll, thatch)
    # binding twine bands on the ridge roll
    twine = xk.mat("Twine", (0.45, 0.33, 0.18), rough=0.9)
    for yy in np.linspace(-TD / 2 + 0.03, TD / 2 - 0.03, 5):
        t = xk.prim("torus", "Ridge binding", twine, loc=(0, yy - 0.025, RIDGE + 0.032), rot=(math.pi / 2, 0, 0),
                    major_radius=0.0205, minor_radius=0.0016, major_segments=32, minor_segments=6)
        t.scale = (1.0, 0.76, 1.0)
    # gable star on a short post above the front of the ridge
    yS = -D / 2 - 0.065
    box("Star post", (0.008, 0.008, 0.06), post_wood, loc=(0, yS, RIDGE + 0.05), bev=0.001)
    pts = []
    for i in range(10):
        a = math.pi / 2 + i * math.pi / 5
        rr = 0.032 if i % 2 == 0 else 0.013
        pts.append((rr * math.cos(a), RIDGE + 0.095 + rr * math.sin(a)))
    bm = bmesh.new()
    a = [bm.verts.new((x, yS - 0.004, z)) for x, z in pts]
    b = [bm.verts.new((x, yS + 0.004, z)) for x, z in pts]
    bm.faces.new(a); bm.faces.new(b[::-1])
    for k in range(10): bm.faces.new((a[k], b[k], b[(k + 1) % 10], a[(k + 1) % 10]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    st = xk.from_bmesh("Gable star", bm, gold, smooth=False); xk.bevel(st, 0.0012, 2)
    # ---------------- manger: V trough on X-legs
    mx, my = 0.0, 0.01
    ML, MH = 0.11, 0.07
    ang = math.radians(28)
    for s in (-1, 1):
        box(f"Manger side {s}", (0.006, ML, 0.042), rough_wood, loc=(mx + s * 0.019, my, z0 + MH - 0.02), rot=(0, s * ang, 0), bev=0.0008)
    for e in (-1, 1):
        # trapezoid end board
        prism_x(f"Manger end {e}", [(my + e * ML / 2 - 0.003, z0 + MH - 0.04), (my + e * ML / 2 + 0.003, z0 + MH - 0.04),
                                     (my + e * ML / 2 + 0.003, z0 + MH), (my + e * ML / 2 - 0.003, z0 + MH)], -0.03, 0.03, rough_wood)
        # cut end board to trapezoid by scaling bottom verts inward
        o = __import__("bpy").data.objects[f"Manger end {e}"]
        for v in o.data.vertices:
            if v.co.z < z0 + MH - 0.02: v.co.x *= 0.45
        # X legs
        for s in (-1, 1):
            box(f"Manger leg {e}{s}", (0.006, 0.006, 0.075), post_wood, loc=(mx, my + e * (ML / 2 - 0.006), z0 + 0.034), rot=(0, s * 0.62, 0), bev=0.0008)
    box("Manger stretcher", (0.006, ML - 0.01, 0.006), post_wood, loc=(mx, my, z0 + 0.024), bev=0.0006)
    straws("Manger straw", 260, (mx, my, z0 + MH - 0.012), (0.022, ML / 2 - 0.006), straw_m, zjit=0.012)
    straws("Manger straw overhang", 60, (mx, my, z0 + MH - 0.002), (0.035, ML / 2), straw_m, zjit=0.004)
    straws("Floor straw", 420, (0, 0.015, z0 + 0.0008), (0.15, 0.08), straw_m, zjit=0.002, length=(0.015, 0.035))
    # baby, swaddled, lying in the straw
    bz = z0 + MH + 0.004
    bb = xk.prim("uv_sphere", "Baby swaddle", swaddle, loc=(mx, my + 0.006, bz), radius=0.012, segments=24, ring_count=14)
    bb.scale = (0.85, 2.1, 0.7)
    xk.prim("uv_sphere", "Baby head", skin, loc=(mx, my - 0.024, bz + 0.003), radius=0.0078, segments=20, ring_count=12)
    for k in range(3):
        t = xk.prim("torus", "Swaddle band", cream, loc=(mx, my + 0.0 + k * 0.012, bz), rot=(math.pi / 2, 0, 0),
                    major_radius=0.0103, minor_radius=0.0011, major_segments=28, minor_segments=6)
        t.scale = (0.85, 0.72, 1.0)
    # figures
    figure_mary(-0.075, -0.005, math.radians(60), red, blue, skin)
    figure_joseph(0.085, 0.03, math.radians(-55), brown, green, skin, hair, post_wood)
    figure_sheep(-0.12, -0.075, math.radians(-25), cream, hair)
