"""Hanging mistletoe bunch — European mistletoe (Viscum album) sprigs tied with a red satin ribbon bow and hanging loop.
Reference: V. album — yellow-green, repeatedly forking (dichotomous) stems with swollen nodes; leaves in opposite pairs at
the shoot tips, sessile, oblong-obovate, blunt, thick and leathery, 2-8 cm x 0.8-2 cm with 3-5 faint longitudinal veins;
berries white, translucent, 6-10 mm, clustered in the forks, with a small dark apex scar. Cut bunches sold for
Christmas are ~25-35 cm long, bound at the cut ends with 25 mm ribbon."""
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

META = dict(name="Mistletoe Bunch", category="Greenery & Plants", real_size="approx. 30 cm tall incl. hanging loop, 25 cm wide; leaves 4-6 cm, berries 8 mm",
            description="Hanging bunch of European mistletoe: forked yellow-green stems with swollen nodes, paired leathery leaves at the tips, translucent white berries in the forks, tied with a red satin ribbon, bow with dovetail tails and a hanging loop.",
            reference="Viscum album (European mistletoe) botanical descriptions; typical florist Christmas mistletoe bunch tied with 25 mm satin ribbon")

def catmull(pts, n):
    P = [Vector(p) for p in pts]
    P = [P[0] * 2 - P[1]] + P + [P[-1] * 2 - P[-2]]
    out = []
    segs = len(P) - 3
    for i in range(n + 1):
        x = i / n * segs; k = min(segs - 1, int(x)); t = x - k
        p0, p1, p2, p3 = P[k], P[k + 1], P[k + 2], P[k + 3]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    return out

def ribbon(name, ctrl, across, width, m, thick=0.0004, n=48, v_cut=0.0, v_cut_start=0.0):
    """Ribbon strip with real thickness along a smooth path. across: per-control-point width directions."""
    pts = catmull(ctrl, n)
    acs = catmull(across, n)
    bm = bmesh.new()
    rows = []
    for i, p in enumerate(pts):
        tg = (pts[min(i + 1, n)] - pts[max(i - 1, 0)]).normalized()
        a = acs[i] - tg * acs[i].dot(tg); a.normalize()
        off = 0.0
        if i == n and v_cut: off = v_cut
        if i == 0 and v_cut_start: off = -v_cut_start
        rows.append([bm.verts.new(p - a * width / 2), bm.verts.new(p - tg * off), bm.verts.new(p + a * width / 2)])
    for r0, r1 in zip(rows, rows[1:]):
        bm.faces.new((r0[0], r1[0], r1[1], r0[1])); bm.faces.new((r0[1], r1[1], r1[2], r0[2]))
    bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=thick)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m)

def mistle_width(t, side):
    if t < 0.62:
        return 0.32 + 0.68 * math.sin(math.pi / 2 * t / 0.62) ** 0.9
    return math.sqrt(max(0.0, 1 - ((t - 0.62) / 0.38) ** 2))

def perp(d):
    a = Vector((0, 0, 1)) if abs(d.z) < 0.9 else Vector((1, 0, 0))
    return d.cross(a).normalized()

def build():
    random.seed(11)
    leaf_m = leaf_tex("Mistletoe leaf", base=(0.16, 0.22, 0.035), vein=(0.22, 0.28, 0.07), n_lat=0,
                      parallel=(-0.55, -0.22, 0.22, 0.55), mid_w=0.035, lat_w=0.03, lat_k=0.35,
                      edge=(0.20, 0.24, 0.05), rough=0.55, seed=5)
    stem_m = xk.mat("Mistletoe stem", (0.14, 0.19, 0.04), rough=0.5)
    berry_m = xk.mat("Mistletoe berry", (0.80, 0.82, 0.72), rough=0.28, sss=0.5, coat=0.3)
    scar_m = xk.mat("Berry apex scar", (0.06, 0.05, 0.03), rough=0.6)
    cut_m = xk.mat("Cut stem end", (0.42, 0.42, 0.25), rough=0.7)
    satin = xk.mat("Red satin ribbon", (0.42, 0.006, 0.012), rough=0.28, sheen=0.4)

    stems, nodes, leaves, berries, scars = [], [], [], [], []
    TOP = Vector((0, 0, 0.0))

    def berry_cluster(p, d, n):
        for b in range(n):
            ax = perp(d); az = 2 * math.pi * b / max(1, n) + random.uniform(-0.4, 0.4)
            side = Matrix.Rotation(az, 3, d) @ ax
            dd = (d * 0.35 + side).normalized()
            r = random.uniform(0.0036, 0.0043)
            c = p + dd * (r + 0.0012)
            s = xk.prim("uv_sphere", "Berry", berry_m, radius=r, segments=18, ring_count=10)
            s.location = c; berries.append(s)
            sc = xk.prim("uv_sphere", "Scar", scar_m, radius=0.0007, segments=8, ring_count=5)
            orient(sc, c + dd * r * 0.95, dd); sc.matrix_world = sc.matrix_world @ Matrix.Diagonal((0.4, 1, 1, 1))
            scars.append(sc)

    def grow(p, d, depth, length, rad, plane):
        # slightly bowed segment (gravity acts on a hanging bunch)
        end = p + d * length
        mid = p.lerp(end, 0.5) + Vector((0, 0, -0.06 * length)) + perp(d) * random.uniform(-0.03, 0.03) * length
        stems.append(xk.tube("Stem", [tuple(p), tuple(mid), tuple(end)], rad, stem_m, res=6, bevel_res=2))
        nd = xk.prim("uv_sphere", "Node", stem_m, radius=rad * 1.35, segments=10, ring_count=6)
        nd.location = end; nodes.append(nd)
        dn = (end - mid).normalized()
        if depth == 0:
            # terminal pair of opposite, sessile leaves
            for sgn in (-1, 1):
                ang = math.radians(random.uniform(24, 38)) * sgn
                ld = (Matrix.Rotation(ang, 3, plane) @ dn).normalized()
                ld = (ld + Vector((0, 0, -0.15))).normalized()
                L = random.uniform(0.042, 0.058); W = L * random.uniform(0.26, 0.32)
                lf = leaf_mesh("Leaf", L, W, mistle_width, nu=22, nv=6, fold=0.12, curl=random.uniform(-0.03, 0.06),
                               thick=0.0007, m=leaf_m)
                orient(lf, end + ld * 0.001, ld, up=plane.cross(ld) if plane.cross(ld).z > 0 else -plane.cross(ld),
                       roll=math.radians(random.uniform(-20, 20)))
                leaves.append(lf)
            if random.random() < 0.55: berry_cluster(end, dn, random.choice((1, 2, 3)))
            return
        nkids = 3 if random.random() < 0.25 else 2
        if random.random() < 0.8: berry_cluster(end, dn, random.choice((2, 3, 3, 4)))
        new_plane = dn.cross(plane).normalized()  # decussate: next fork rotated 90 degrees
        for k in range(nkids):
            if nkids == 2: ang = math.radians(random.uniform(26, 38)) * (1 if k else -1)
            else: ang = math.radians((-34, 2, 34)[k] + random.uniform(-5, 5))
            cd = (Matrix.Rotation(ang, 3, plane) @ dn).normalized()
            grow(end, cd, depth - 1, length * random.uniform(0.8, 0.95), rad * 0.85, new_plane)
        # leaves remain only at the youngest tips; older forks are bare

    n_spr = 6
    for i in range(n_spr):
        az = 2 * math.pi * i / n_spr + random.uniform(-0.2, 0.2)
        base = TOP + Vector((math.cos(az) * 0.004, math.sin(az) * 0.004, 0.022))
        # bound section going down through the tie
        knot = TOP + Vector((math.cos(az) * 0.0055, math.sin(az) * 0.0055, -0.03))
        stems.append(xk.tube("Stem", [tuple(base), tuple(base.lerp(knot, 0.5)), tuple(knot)], 0.0026, stem_m, res=4, bevel_res=2))
        cut = xk.prim("cylinder", "Cut", cut_m, radius=0.0025, depth=0.0005, vertices=12); cut.location = base + Vector((0, 0, 0.0002))
        stems.append(cut)
        el = math.radians(random.uniform(-62, -40))
        d = dirv(az, el)
        plane = Vector((-math.sin(az), math.cos(az), 0))
        grow(knot, d, 3, random.uniform(0.04, 0.05), 0.0024, plane)

    # ribbon: wrapped band, bow with dovetail tails, hanging loop
    rb = 0.0115; zb = TOP.z
    band_pts = [(rb * math.cos(a), rb * math.sin(a), zb) for a in [2 * math.pi * k / 16 for k in range(17)]]
    rib = [ribbon("Band", band_pts, [(0, 0, 1)] * 17, 0.022, satin, n=64)]
    K = Vector((0, -rb - 0.003, zb))
    for sx in (-1, 1):
        loop = [K, K + Vector((0.022 * sx, -0.010, 0.006)), K + Vector((0.050 * sx, -0.006, 0.013)),
                K + Vector((0.058 * sx, 0.004, 0.010)), K + Vector((0.040 * sx, 0.009, 0.004)), K + Vector((0.012 * sx, 0.004, 0.0)),
                K + Vector((0.0, 0.0015, 0))]
        acr = [(0, 0.15, 1), (0, 0.3, 1), (0, 0.4, 1), (0, 0.2, 1), (0, -0.1, 1), (0, 0, 1), (0, 0, 1)]
        rib.append(ribbon("BowLoop", loop, acr, 0.022, satin, n=56))
        tail_len = 0.075 if sx < 0 else 0.09
        tail = [K, K + Vector((0.006 * sx, -0.004, -0.020)), K + Vector((0.014 * sx, -0.006, -tail_len * 0.6)),
                K + Vector((0.022 * sx, -0.003, -tail_len))]
        acr = [(0, 0, 1), (1, -0.2, 0.6), (1, 0, 0.15), (1, 0.1, 0.1)]
        rib.append(ribbon("Tail", tail, acr, 0.022, satin, n=40, v_cut=0.009))
    knot = [K + Vector((0.007 * math.cos(a), 0.004 * math.sin(a) - 0.001, 0)) for a in [2 * math.pi * k / 12 for k in range(13)]]
    rib.append(ribbon("Knot", knot, [(0, 0, 1)] * 13, 0.016, satin, n=36))
    hang = [Vector((0, rb + 0.0005, zb + 0.004)), Vector((0, 0.013, zb + 0.06)), Vector((0, 0.006, zb + 0.105)),
            Vector((0, -0.006, zb + 0.105)), Vector((0, -0.013, zb + 0.06)), Vector((0, -rb - 0.002, zb + 0.006))]
    rib.append(ribbon("HangLoop", hang, [(1, 0, 0)] * 6, 0.012, satin, n=60))

    join(stems + nodes, "Stems"); join(leaves, "Leaves"); join(berries, "Berries"); join(scars, "BerryScars")
    join(rib, "Ribbon")
    rest_and_centre()
