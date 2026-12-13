"""Holly sprig — English holly (Ilex aquifolium) cut sprig with spiny, undulate glossy leaves and red berry clusters.
Reference: I. aquifolium leaves 5-12 cm x 2-6 cm, elliptic, wavy cartilaginous margin with 3-7 spines per side
alternately pointing up/down, short petiole; drupes 6-10 mm, bright red, on short pedicels in axillary clusters,
with a dark stigma remnant at the apex and a small 4-lobed calyx at the base."""
import math, bmesh, bpy
import xk
# ---------------------------------------------------------------- local helpers (botanical)
import random
import numpy as np
from mathutils import Vector, Matrix

def leaf_mesh(name, L, W, width_fn, nu=32, nv=6, fold=0.1, curl=0.0, wave_fn=None, thick=0.0004, m=None, side_w=None):
    """Leaf blade along +X from base (origin), width along Y, normal +Z. UV: u along length, v across.
    width_fn(t, side) -> 0..1 half-width factor. fold: V-fold height as fraction of local half-width.
    curl: tip droop (fraction of L). wave_fn(t, s) -> z offset in metres. Real thickness via bmesh solidify."""
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("UVMap")
    grid = []
    for i in range(nu + 1):
        t = i / nu
        row = []
        for j in range(nv + 1):
            s = -1 + 2 * j / nv
            side = 1 if s >= 0 else -1
            hw = 0.5 * W * width_fn(t, side)
            x = t * L
            y = s * hw
            z = fold * abs(s) * hw - curl * L * t * t
            if wave_fn: z += wave_fn(t, s)
            row.append((bm.verts.new((x, y, z)), (t, (s + 1) / 2)))
        grid.append(row)
    for i in range(nu):
        for j in range(nv):
            q = [grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]]
            f = bm.faces.new([a[0] for a in q])
            for lp, a in zip(f.loops, q): lp[uvl].uv = a[1]
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=1e-7)
    if thick > 0:
        bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=thick)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m)

def orient(o, base, d, up=(0, 0, 1), roll=0.0):
    d = Vector(d).normalized(); up = Vector(up)
    y = up.cross(d)
    if y.length < 1e-6: y = Vector((0, 1, 0)).cross(d)
    y.normalize(); z = d.cross(y)
    if roll:
        R = Matrix.Rotation(roll, 3, d); y = R @ y; z = R @ z
    M = Matrix((d, y, z)).transposed().to_4x4(); M.translation = Vector(base)
    o.matrix_world = M
    return o

def dirv(az, el):
    return Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))

def join(objs, name):
    objs = [o for o in objs if o is not None]
    if not objs: return None
    bpy.context.view_layer.update()
    for o in objs:  # bake transforms into the mesh first (robust join)
        if o.data.users > 1: o.data = o.data.copy()
        o.data.transform(o.matrix_world); o.data.update(); o.matrix_world = Matrix.Identity(4)
    for o in bpy.context.selected_objects: o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1: bpy.ops.object.join()
    o = bpy.context.active_object; o.name = name
    return o

def leaf_tex(name, base, vein, n_lat=9, slope=0.55, mid_w=0.03, lat_w=0.05, lat_k=0.6, edge=None,
             parallel=None, rough=0.5, coat=0.0, H=256, W=512, seed=1):
    """Leaf colour map in UV space (u along blade, v across). Midrib + pinnate (or parallel) veins."""
    rng = np.random.default_rng(seed)
    u = (np.arange(W) + 0.5) / W
    v = (np.arange(H) + 0.5) / H
    U, V = np.meshgrid(u, v)
    S = 2 * V - 1; A = np.abs(S)
    k = np.exp(-(S / mid_w) ** 2) * (1 - 0.6 * U)
    if parallel:
        for c in parallel:
            k = np.maximum(k, lat_k * np.exp(-((S - c * (1 - 0.0 * U)) / lat_w) ** 2) * np.clip(U * 6, 0, 1) * np.clip((1 - U) * 4, 0, 1))
    elif n_lat:
        ph = U * n_lat - slope * n_lat * A ** 0.75
        f = ph - np.round(ph)
        lat = np.exp(-(f / (lat_w * n_lat * 0.1)) ** 2) * np.clip((U - 0.04) * 10, 0, 1) * (1 - A ** 3) * (1 - A * 0.5)
        k = np.maximum(k, lat_k * lat)
    base = np.array(base, np.float32); vein = np.array(vein, np.float32)
    col = base[None, None, :] * (1 - k[..., None]) + vein[None, None, :] * k[..., None]
    if edge is not None:
        e = np.clip((A - 0.75) / 0.25, 0, 1)[..., None] ** 2
        col = col * (1 - e) + np.array(edge, np.float32)[None, None, :] * e
    col *= (1 + 0.06 * rng.standard_normal((H, W, 1)).astype(np.float32) * 0.5)
    col *= (0.92 + 0.12 * U)[..., None]
    rgba = np.concatenate([np.clip(col, 0, 1), np.ones((H, W, 1), np.float32)], axis=2).astype(np.float32)
    return xk.image_mat(name, rgba, rough=rough, coat=coat)

def rest_and_centre():
    """Bake transforms, then move everything so the model rests on Z=0 and is centred on X/Y."""
    bpy.context.view_layer.update()
    obs = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    for o in obs:
        if o.data.users > 1: o.data = o.data.copy()
        o.data.transform(o.matrix_world); o.data.update(); o.matrix_world = Matrix.Identity(4)
    vs = [v.co for o in obs for v in o.data.vertices]
    mn = Vector((min(v.x for v in vs), min(v.y for v in vs), min(v.z for v in vs)))
    mx = Vector((max(v.x for v in vs), max(v.y for v in vs), max(v.z for v in vs)))
    off = Matrix.Translation(Vector((-(mn.x + mx.x) / 2, -(mn.y + mx.y) / 2, -mn.z)))
    for o in obs: o.data.transform(off); o.data.update()

META = dict(name="Holly Sprig", category="Greenery & Plants", real_size="approx. 24 cm long sprig, leaves 7-8 cm, berries 8 mm",
            description="Cut English holly sprig: alternate spiny leaves with undulating margins, glossy dark upper surface, pale midrib and margin, and axillary clusters of red berries with dark stigma dots.",
            reference="Ilex aquifolium (English/Christmas holly) — botanical descriptions (leaf 5-12 cm, berries 6-10 mm, alternate phyllotaxis)")

def holly_width(spines_pos, spines_neg):
    def segs(sp):
        return [0.0] + sp + [1.0]
    P, N = segs(spines_pos), segs(spines_neg)
    def env(t):
        return math.sin(math.pi * min(1, t) ** 0.85) ** 0.75 if t > 0 else 0.0
    def f(t, side):
        pts = P if side > 0 else N
        e = env(t)
        for a, b in zip(pts, pts[1:]):
            if a <= t <= b:
                u = (t - a) / (b - a) if b > a else 0
                first = a == 0.0
                if first:  # base segment: smooth, rounded-cuneate
                    return max(0.06, e * (0.85 + 0.15 * u))
                last = b == 1.0
                sc = 1 - (0.34 if not last else 0.18) * math.sin(math.pi * u) ** 1.1
                if u < 1e-6: sc = 1.18
                return e * sc
        return e
    return f

def holly_wave(spines_pos, spines_neg, amp):
    def idx(t, pts):
        pts = [0.0] + pts + [1.0]
        for k, (a, b) in enumerate(zip(pts, pts[1:])):
            if a <= t <= b:
                return k + (t - a) / max(1e-6, b - a)
        return len(pts)
    def f(t, s):
        pts = spines_pos if s >= 0 else spines_neg
        ph = idx(t, pts) + (0.0 if s >= 0 else 1.0)
        return amp * abs(s) ** 2 * math.cos(math.pi * ph) * min(1, t * 4) - 0.003 * abs(s) ** 2
    return f

def snap(ts, nu):
    return [round(t * nu) / nu for t in ts]

def build():
    random.seed(7)
    nu = 60
    leaf_m = leaf_tex("Holly leaf", base=(0.016, 0.075, 0.018), vein=(0.17, 0.27, 0.07), n_lat=7, slope=0.5,
                      mid_w=0.045, lat_w=0.05, lat_k=0.35, edge=(0.16, 0.22, 0.05), rough=0.28, coat=0.6, seed=3)
    stem_m = xk.mat("Holly twig", (0.055, 0.075, 0.025), rough=0.55)
    pet_m = xk.mat("Holly petiole", (0.06, 0.10, 0.03), rough=0.45)
    berry_m = xk.mat("Holly berry", (0.40, 0.004, 0.005), rough=0.25, coat=0.35, sss=0.05)
    dot_m = xk.mat("Berry stigma", (0.02, 0.012, 0.01), rough=0.6)
    calyx_m = xk.mat("Berry calyx", (0.09, 0.13, 0.04), rough=0.6)

    # twig: gently curved, lying on the table along X, tapering
    Ltw = 0.24
    tw_pts = [(-0.12, 0.0, 0.006), (-0.06, 0.004, 0.009), (0.0, 0.002, 0.012), (0.06, -0.004, 0.013), (0.12, -0.002, 0.012)]
    def twig_at(t):
        # piecewise linear lookup along the control polyline (close enough to the bezier for attachment points)
        n = len(tw_pts) - 1; x = t * n; i = min(n - 1, int(x)); f = x - i
        a, b = Vector(tw_pts[i]), Vector(tw_pts[i + 1]); return a.lerp(b, f)
    twig = xk.tube("Twig", tw_pts, 0.0024, stem_m, res=10, bevel_res=3)
    # taper twig radius toward the tip
    for v in twig.data.vertices:
        t = (v.co.x + 0.12) / Ltw
        c = twig_at(max(0, min(1, t)))
        k = 1.0 - 0.45 * max(0, min(1, t))
        v.co.y = c.y + (v.co.y - c.y) * k; v.co.z = c.z + (v.co.z - c.z) * k
    # cut end at the base: lighter exposed wood disc
    wood = xk.mat("Holly cut wood", (0.55, 0.50, 0.33), rough=0.7)
    cut = xk.prim("cylinder", "CutEnd", wood, loc=(-0.1205, 0.0, 0.006), rot=(0, math.pi / 2, 0), radius=0.0023, depth=0.0006, vertices=16)

    leaves, pets = [], []
    # alternate leaves: spiral ~2/5 phyllotaxis flattened toward horizontal because the sprig lies on a table
    specs = [
        # t along twig, side angle (deg, around twig), length, width, n spines/side
        (0.10, 70, 0.068, 0.036, 3), (0.24, -65, 0.074, 0.040, 4), (0.38, 60, 0.080, 0.042, 4),
        (0.50, -70, 0.078, 0.041, 4), (0.62, 75, 0.072, 0.038, 4), (0.74, -60, 0.066, 0.035, 3),
        (0.85, 55, 0.058, 0.031, 3), (0.94, -40, 0.046, 0.026, 3), (1.0, 5, 0.038, 0.021, 2),
    ]
    for k, (t, ang, L, W, ns) in enumerate(specs):
        p = twig_at(t)
        sp = sorted(random.uniform(-0.03, 0.03) + 0.18 + 0.68 * (i + 0.5) / ns for i in range(ns))
        sn = sorted(random.uniform(-0.03, 0.03) + 0.22 + 0.66 * (i + 0.5) / ns for i in range(ns))
        sp, sn = snap(sp, nu), snap(sn, nu)
        lf = leaf_mesh(f"Leaf{k}", L, W, holly_width(sp, sn), nu=nu, nv=8, fold=-0.06,
                       curl=random.uniform(0.02, 0.06), wave_fn=holly_wave(sp, sn, 0.0042 * W / 0.04),
                       thick=0.0005, m=leaf_m)
        a = math.radians(ang)
        fwd = 0.55 if t < 1.0 else 1.0  # leaves point forward toward the tip
        d = Vector((fwd, math.sin(a), 0.0)).normalized()
        d.z = random.uniform(0.04, 0.16)
        pet_len = 0.008
        base = p + Vector((0, math.copysign(0.0015, ang), 0.001))
        tip = base + d.normalized() * pet_len
        pets.append(xk.tube(f"Petiole{k}", [tuple(base), tuple(base.lerp(tip, 0.5) + Vector((0, 0, 0.001))), tuple(tip)], 0.0011, pet_m, res=4, bevel_res=2))
        orient(lf, tip - d.normalized() * 0.0005, d, roll=math.radians(random.uniform(-12, 12)))
        leaves.append(lf)

    # berry clusters in the leaf axils (holly fruits on the previous year's wood)
    berries, dots, cals, peds = [], [], [], []
    clusters = [(0.30, 5, 1), (0.44, 4, -1), (0.56, 6, 1), (0.66, 3, -1)]
    R = 0.0042
    for ci, (t, n, side) in enumerate(clusters):
        c0 = twig_at(t) + Vector((0, side * 0.002, 0.003))
        for b in range(n):
            az = 2 * math.pi * b / n + random.uniform(-0.3, 0.3) + ci
            el = math.radians(random.uniform(15, 60))
            dd = Vector((math.cos(az) * math.cos(el) * 0.8, math.sin(az) * math.cos(el), math.sin(el)))
            plen = random.uniform(0.006, 0.010)
            cen = c0 + dd * (plen + R)
            peds.append(xk.tube(f"Pedicel{ci}_{b}", [tuple(c0), tuple(c0 + dd * plen * 0.55 + Vector((0, 0, 0.0008))), tuple(c0 + dd * (plen + 0.0006))], 0.00055, pet_m, res=4, bevel_res=2))
            rr = R * random.uniform(0.9, 1.08)
            bb = xk.prim("uv_sphere", f"Berry{ci}_{b}", berry_m, loc=tuple(cen), radius=rr, segments=20, ring_count=12)
            bb.scale = (1, 1, 0.94)
            orient(bb, cen, dd, roll=0); bb.scale = (0.94, 1, 1)
            # calyx (4 small sepals) at the pedicel end and dark stigma remnant at the apex
            cal = xk.prim("cone", f"Calyx{ci}_{b}", calyx_m, radius1=0.0016, radius2=0.0004, depth=0.0010, vertices=8)
            orient(cal, cen - dd * (rr * 0.92), dd); cal.rotation_mode = 'XYZ'
            # cone axis is local Z; orient puts local X along dd -> rotate so cone axis aligns: build via matrix
            Mz = Matrix.Rotation(math.radians(90), 4, 'Y')
            cal.matrix_world = cal.matrix_world @ Mz
            dt = xk.prim("uv_sphere", f"Stigma{ci}_{b}", dot_m, radius=0.0009, segments=10, ring_count=6)
            orient(dt, cen + dd * (rr * 0.93), dd); dt.matrix_world = dt.matrix_world @ Matrix.Diagonal((0.45, 1, 1, 1))
            berries.append(bb); dots.append(dt); cals.append(cal)

    join(leaves, "Leaves"); join(pets + peds, "Petioles"); join(berries, "Berries")
    join(dots, "Stigmas"); join(cals, "Calyces"); join([twig, cut], "Twig")
    rest_and_centre()
