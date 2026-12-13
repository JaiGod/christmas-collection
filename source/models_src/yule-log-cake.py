"""Buche de Noel (yule log cake) on a wooden serving board.
Reference: chocolate sponge baked in a 10x15 in (25x38 cm) jelly-roll pan and rolled from the short side with
whipped cream -> log ~26 cm long, ~8-9 cm across; ends trimmed on a bias, one trimmed piece set on top as a
branch stump; ganache coat (~3 mm) dragged with a fork into bark lines; meringue mushrooms with cocoa-dusted caps;
powdered-sugar snow; served on a ~42x20 cm wooden board."""
import math, bmesh, bpy
import numpy as np
from mathutils import Vector, Matrix
import xk

META = dict(name="Yule Log Cake (Buche de Noel)", category="Food & Treats",
            real_size="Log 26 cm long x 8.5 cm wide; board 42 x 20 x 2 cm",
            description="Chocolate roll cake with fork-textured ganache bark, spiral cream-filled cut ends, a branch stump, meringue mushrooms, holly and powdered-sugar snow on a wooden board.",
            reference="Classic French buche de Noel from a 10x15 in jelly-roll sponge, meringue mushroom garnish")

RNG = np.random.default_rng(5)
BOARD_T = 0.020


# ------------------------------------------------------------ textures
def spiral_tex(n=512, turns=3.4, ganache=0.075):
    y, x = np.mgrid[0:n, 0:n]
    u = (x + 0.5) / n * 2 - 1; v = (y + 0.5) / n * 2 - 1
    r = np.sqrt(u * u + v * v); th = np.arctan2(v, u)
    pitch = (1 - ganache) / turns
    phase = ((r - pitch * (th + math.pi) / (2 * math.pi)) / pitch) % 1.0
    cream = (phase < 0.26).astype(np.float32)
    cream *= (r > 0.04)
    sponge = np.array([0.30, 0.15, 0.07]); creamc = np.array([0.90, 0.84, 0.72]); gan = np.array([0.07, 0.035, 0.018])
    pores = RNG.random((n, n)) * 0.25 + 0.85
    img = sponge[None, None] * pores[..., None] * (1 - cream[..., None]) + creamc[None, None] * cream[..., None]
    g = np.clip((r - (1 - ganache)) / 0.01, 0, 1)[..., None]
    img = img * (1 - g) + gan[None, None] * g
    out = np.ones((n, n, 4), np.float32); out[..., :3] = img
    return out


def wood_tex(w=1024, h=512):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    yy = y / h; xx = x / w
    warp = 0.03 * np.sin(xx * 9 + 1.3) + 0.015 * np.sin(xx * 23 + yy * 4) + 0.01 * np.sin(xx * 3.1)
    rings = np.sin((yy + warp) * 160) * 0.5 + 0.5
    rings = rings ** 3
    fine = RNG.random((h, 1)).repeat(w, 1) * 0.12
    base = np.array([0.36, 0.23, 0.13]); dark = np.array([0.22, 0.13, 0.07])
    t = np.clip(rings * 0.7 + fine, 0, 1)[..., None]
    img = base[None, None] * (1 - t) + dark[None, None] * t
    out = np.ones((h, w, 4), np.float32); out[..., :3] = img
    return out


def planar_uv(obj, fn):
    bm = bmesh.new(); bm.from_mesh(obj.data)
    uv = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for l in f.loops: l[uv].uv = fn(l.vert.co)
    bm.to_mesh(obj.data); bm.free()


# ------------------------------------------------------------ log piece
def log_piece(name, R, L, mtx, bark_m, cap_m, flat=None, cap_start=True, cap_end=True, bias=0.0, na=128, nx=90, seed=0):
    """Ganache-covered roll along local X (0..L). Fork-dragged bark grooves in geometry.
    flat: local z below which the cake is flattened (sits on board). bias: end cut tilt (radians)."""
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 6.28, 8)
    knots = [(rng.uniform(0.15, 0.85) * L, rng.uniform(0, 2 * math.pi)) for _ in range(2)]
    A = np.linspace(0, 2 * math.pi, na, endpoint=False)
    X = np.linspace(0, L, nx)
    verts = []
    for x in X:
        t = x / L
        # fork lines: grooves running lengthwise that wander slightly
        wob = 0.10 * np.sin(x * 38 + ph[0]) + 0.05 * np.sin(x * 91 + ph[1])
        g = np.sin(A * 46 + wob * 6 + ph[2]) * 0.55 + np.sin(A * 23 + x * 17 + ph[3]) * 0.30 + np.sin(A * 71 + x * 9) * 0.15
        dr = 0.0014 * g
        # spatula ripples along the length
        dr += 0.0006 * np.sin(x * 60 + A * 2 + ph[4])
        for kx, ka in knots:
            d = np.hypot((x - kx) / (R * 0.35), (np.angle(np.exp(1j * (A - ka)))) / 0.35)
            dr += 0.004 * np.exp(-d * d * 2.5) - 0.0025 * np.exp(-d * d * 9)
        r = R + dr
        # rounded ends: ganache rolls over the edge slightly
        edge = min(t * L, (1 - t) * L)
        r = r - 0.0015 * np.exp(-edge / 0.002)
        yy = r * np.cos(A); zz = r * np.sin(A)
        if flat is not None:
            zz = np.where(zz < flat, flat + (zz - flat) * 0.05, zz)
        for i in range(na):
            xb = x
            if bias and (t == 0 or t == 1):
                xb = x + math.tan(bias) * zz[i] * (1 if t == 1 else -1)
            verts.append((xb, yy[i], zz[i]))
    faces = []
    for j in range(nx - 1):
        for i in range(na):
            a = j * na + i; b = j * na + (i + 1) % na
            faces.append((a, b, b + na, a + na))
    me = bpy.data.meshes.new(name); me.from_pydata(verts, [], faces); me.update()
    o = xk.link(bpy.data.objects.new(name, me)); xk.shade_smooth(o); xk.assign(o, bark_m)
    o.matrix_world = mtx
    caps = []
    for which, use in ((0, cap_start), (nx - 1, cap_end)):
        if not use: continue
        ring = [verts[which * na + i] for i in range(na)]
        bm = bmesh.new()
        vs = [bm.verts.new(p) for p in ring]
        f = bm.faces.new(vs if which else list(reversed(vs)))
        uv = bm.loops.layers.uv.new("UVMap")
        for l in f.loops:
            l[uv].uv = (0.5 + l.vert.co.y / (2 * R) * 0.995, 0.5 + l.vert.co.z / (2 * R) * 0.995)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        c = xk.from_bmesh(name + ("_end" if which else "_start"), bm, cap_m, smooth=False)
        c.matrix_world = mtx
        caps.append(c)
    return o, caps


def blobs(name, pts, m, rmin, rmax, flat=0.35, sub=0):
    bm = bmesh.new()
    for p, n in pts:
        r = RNG.uniform(rmin, rmax)
        res = bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=r)
        vs = res["verts"]
        bmesh.ops.scale(bm, verts=vs, vec=(1, 1, flat))
        q = Vector((0, 0, 1)).rotation_difference(Vector(n))
        bmesh.ops.rotate(bm, verts=vs, cent=(0, 0, 0), matrix=q.to_matrix())
        bmesh.ops.translate(bm, verts=vs, vec=Vector(p) + Vector(n) * r * flat * 0.3)
    return xk.from_bmesh(name, bm, m)


def mushroom(name, loc, s, tilt, white, cocoa):
    stem = xk.lathe(name + "_stem", [(0, 0), (0.0062, 0), (0.0066, 0.0012), (0.0050, 0.004), (0.0042, 0.012),
                                     (0.0040, 0.019), (0, 0.019)], white, segments=24)
    cap = xk.lathe(name + "_cap", [(0, 0.0165), (0.0040, 0.0170), (0.0095, 0.0180), (0.0125, 0.0195), (0.0132, 0.0215),
                                   (0.0125, 0.0245), (0.0100, 0.0272), (0.0060, 0.0288), (0, 0.0293)], white, segments=32)
    dust = xk.lathe(name + "_cocoa", [(0.0127, 0.0232), (0.0128, 0.0242), (0.0103, 0.0272), (0.0062, 0.0290), (0, 0.0296)],
                    cocoa, segments=32, cap=False)
    for o in (stem, cap, dust):
        o.scale = (s, s, s * RNG.uniform(0.92, 1.05)); o.rotation_euler = tilt; o.location = loc
    return stem, cap, dust


def holly_leaf(name, L, m):
    W = L * 0.42
    pts = []
    n = 5
    for side in (1, -1):
        seq = []
        for k in range(n + 1):
            t = k / n
            x = -L / 2 + L * t
            w = W / 2 * math.sin(math.pi * t) ** 0.8
            seq.append((x, side * w * 1.25 if 0 < k < n else 0))   # spine tips
            if k < n:
                tm = (k + 0.5) / n
                seq.append((-L / 2 + L * tm, side * W / 2 * math.sin(math.pi * tm) ** 0.8 * 0.7))
        pts += seq if side == 1 else list(reversed(seq))[1:-1]
    bm = bmesh.new()
    top = [bm.verts.new((x, y, 0.0004 + abs(y) * 0.25)) for x, y in pts]
    bot = [bm.verts.new((x, y, -0.0004 + abs(y) * 0.25)) for x, y in pts]
    bm.faces.new(top); bm.faces.new(list(reversed(bot)))
    k = len(pts)
    for i in range(k): bm.faces.new((bot[i], bot[(i + 1) % k], top[(i + 1) % k], top[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m, smooth=False)


# ------------------------------------------------------------ build
def build():
    bark = xk.mat("Chocolate ganache", (0.085, 0.040, 0.020), rough=0.38, coat=0.25)
    spiral = xk.image_mat("Sponge spiral", spiral_tex(), rough=0.8)
    wood = xk.image_mat("Walnut board", wood_tex(), rough=0.7)
    meringue = xk.mat("Meringue", (0.93, 0.89, 0.80), rough=0.7, sss=0.15)
    cocoa = xk.mat("Cocoa dusting", (0.33, 0.18, 0.09), rough=0.95)
    sugar = xk.mat("Powdered sugar", (0.97, 0.97, 0.96), rough=0.9)
    leaf_m = xk.mat("Holly leaf", (0.03, 0.20, 0.06), rough=0.3, coat=0.6)
    berry_m = xk.mat("Holly berry", (0.55, 0.02, 0.02), rough=0.2, coat=0.8)

    # board
    bpy.ops.mesh.primitive_cube_add(size=1)
    board = bpy.context.active_object; board.name = "Board"
    board.scale = (0.42, 0.20, BOARD_T); board.location = (0, 0, BOARD_T / 2)
    bpy.ops.object.transform_apply(scale=True)
    planar_uv(board, lambda c: (c.x / 0.42 + 0.5, (c.y + c.z * 0.3) / 0.20 + 0.5))
    xk.assign(board, wood); xk.bevel(board, 0.004, 4, 30)

    # main log
    R = 0.0425; L = 0.26
    flat = -0.86 * R
    zc = BOARD_T - flat + 0.0002
    mtx = Matrix.Translation((-L / 2, 0, zc))
    log, caps = log_piece("Log", R, L, mtx, bark, spiral, flat=flat, bias=math.radians(12), seed=1)

    # branch stump: trimmed end piece set on top, angled
    Rs = 0.032; Ls = 0.085
    ms = Matrix.Translation((0.055, 0.004, zc + 0.004)) @ Matrix.Rotation(math.radians(-20), 4, 'X') @ \
        Matrix.Rotation(math.radians(-72), 4, 'Y')
    stump, scaps = log_piece("Stump", Rs, Ls, ms, bark, spiral, cap_start=False, bias=math.radians(8), na=96, nx=40, seed=4)

    # meringue mushrooms
    mushroom("Mushroom_a", (-0.075, -0.064, BOARD_T), 1.25, (0, 0.06, 0.3), meringue, cocoa)
    mushroom("Mushroom_b", (-0.042, -0.074, BOARD_T), 1.0, (0.05, -0.08, 1.2), meringue, cocoa)
    mushroom("Mushroom_c", (0.155, -0.050, BOARD_T), 1.15, (0, 0, 2.0), meringue, cocoa)
    mushroom("Mushroom_d", (-0.050, 0.012, zc + R - 0.004), 0.95, (-0.25, 0.1, 0.4), meringue, cocoa)

    # holly sprig on top
    for k, (dx, dy, rz, ry) in enumerate(((0.0, 0.0, 0.5, 0.25), (0.022, 0.016, 2.3, -0.2))):
        lf = holly_leaf(f"Holly_leaf_{k}", 0.042, leaf_m)
        lf.location = (-0.115 + dx, -0.012 + dy, zc + R + 0.002)
        lf.rotation_euler = (ry, 0.15, rz)
    berries = [(-0.098, -0.002), (-0.092, 0.004), (-0.090, -0.006)]
    for k, (bx, by) in enumerate(berries):
        xk.prim("uv_sphere", f"Holly_berry_{k}", berry_m, loc=(bx, by, zc + R + 0.006), radius=0.0045, segments=16, ring_count=10)

    # powdered sugar: dusting falls from above -> lands on upward-facing ganache + board
    pts = []
    dg = bpy.context.evaluated_depsgraph_get()
    targets = [log, stump]
    for _ in range(4200):
        x = RNG.uniform(-0.2, 0.2); y = RNG.uniform(-0.095, 0.095)
        if RNG.random() < 0.55:   # concentrate on the cake
            x = RNG.uniform(-L / 2, L / 2); y = RNG.normal(0, 0.025)
        best = None
        for o in targets + [board]:
            inv = o.matrix_world.inverted()
            org = inv @ Vector((x, y, 0.5)); d = (inv.to_3x3() @ Vector((0, 0, -1))).normalized()
            hit, loc, nrm, idx = o.ray_cast(org, d)
            if hit:
                wl = o.matrix_world @ loc
                if best is None or wl.z > best[0].z:
                    best = (wl, (o.matrix_world.to_3x3() @ nrm).normalized())
        if best and best[1].z > 0.35:
            if best[0].z < BOARD_T + 0.001 and RNG.random() < 0.55: continue
            pts.append((best[0], best[1]))
    blobs("Powdered_sugar", pts, sugar, 0.0005, 0.0013, flat=0.18, sub=0)
