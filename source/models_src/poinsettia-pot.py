"""Poinsettia in a 6-inch pot with pleated foil wrap.
Reference: Euphorbia pulcherrima, standard 6-in (15 cm) pot crop: plant ~40-50 cm tall x 45-55 cm wide, pinched to
5-7 branches, each ending in an inflorescence. Red bracts (modified leaves) in 2-3 whorls: outer 9-14 cm, inner 4-7 cm,
elliptic-lanceolate, acute, pinnately veined. At the centre a cluster of cyathia (~5-6 mm green cups, each with a
yellow two-lipped nectar gland and red-tipped stamens). Dark-green, ovate, sometimes shallowly lobed leaves 10-15 cm on
red-tinged petioles below the bracts. Grower pot 15 cm x 11 cm tall wrapped in crinkled metallic foil."""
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

META = dict(name="Poinsettia in Foil-Wrapped Pot", category="Greenery & Plants", real_size="approx. 48 cm tall x 52 cm wide, 15 cm (6 in) pot",
            description="Potted red poinsettia: six branches ending in layered whorls of pinnately-veined red bracts around clusters of green cyathia with yellow nectar glands, dark-green ovate leaves on red-tinged petioles, soil, plastic grower pot and pleated gold-backed red foil wrap.",
            reference="Euphorbia pulcherrima, standard 6-inch pot crop (extension service selection guides; RHS plant profile)")

def bract_w(t, side):
    return max(0.0, math.sin(math.pi * min(1.0, t) ** 0.72)) ** 0.85 * (1 - 0.15 * t) + (0.05 if t < 0.05 else 0)

def leaf_w(t, side):
    b = max(0.0, math.sin(math.pi * min(1.0, t) ** 0.62)) ** 0.7
    lobe = 0.16 * math.exp(-((t - 0.42) / 0.05) ** 2)          # shallow lateral lobe (common on poinsettia leaves)
    notch = -0.10 * math.exp(-((t - 0.52) / 0.035) ** 2)
    return max(0.0, b * (1 + lobe + notch))

def pot_and_foil():
    pot_m = xk.mat("Grower pot plastic", (0.02, 0.02, 0.022), rough=0.55)
    soil_m = xk.mat("Potting soil", (0.035, 0.022, 0.014), rough=0.95)
    foil_m = xk.mat("Red foil", (0.55, 0.02, 0.03), rough=0.22, metal=1.0)
    gold_m = xk.mat("Gold foil inner", (0.85, 0.62, 0.25), rough=0.25, metal=1.0)
    H, rt, rbm = 0.110, 0.076, 0.056
    # hollow plastic azalea pot with rolled rim (2 mm wall)
    prof = [(0, 0.0), (rbm - 0.004, 0.0), (rbm, 0.004), (rt - 0.002, H - 0.012), (rt + 0.003, H - 0.010), (rt + 0.003, H),
            (rt - 0.002, H), (rt - 0.004, H - 0.010), (rbm - 0.002, 0.006), (0, 0.006)]
    pot = xk.lathe("Pot", prof, pot_m, segments=64)
    soil = xk.lathe("Soil", [(0, H - 0.016), (rt - 0.004, H - 0.016), (rt - 0.006, H - 0.020), (0, H - 0.020)], soil_m, segments=48)
    # bumpy soil top
    for v in soil.data.vertices:
        if v.co.z > H - 0.017:
            v.co.z += 0.002 * math.sin(v.co.x * 300) * math.cos(v.co.y * 260)
    # pleated foil sleeve: crumpled folds grow toward the flared top, uneven top edge, closed under the pot
    bm = bmesh.new()
    na, nh = 144, 22
    rng = random.Random(5)
    ph = [rng.uniform(0, 6.28) for _ in range(4)]
    rows = []
    for j in range(nh + 1):
        h = j / nh
        row = []
        for i in range(na):
            a = 2 * math.pi * i / na
            ztop = 0.150 + 0.012 * math.sin(3 * a + ph[0]) + 0.007 * math.sin(7 * a + ph[1]) + 0.004 * math.sin(13 * a + ph[2])
            z = 0.002 + h * (ztop - 0.002)
            if z < H:
                rb = rbm + 0.003 + (rt + 0.006 - rbm - 0.003) * (z / H)
            else:
                rb = rt + 0.006 + (z - H) * 0.55
            amp = 0.12 + 0.5 * h ** 1.5
            pleat = 0.6 * math.sin(17 * a + ph[3] + 2 * h) + 0.4 * math.sin(29 * a + 1.7 * h + ph[1]) + 0.25 * math.sin(53 * a + ph[2])
            r = rb * (1 + 0.10 * amp * pleat)
            row.append(bm.verts.new((r * math.cos(a), r * math.sin(a), z)))
        rows.append(row)
    for r0, r1 in zip(rows, rows[1:]):
        for i in range(na):
            bm.faces.new((r0[i], r0[(i + 1) % na], r1[(i + 1) % na], r1[i]))
    c = bm.verts.new((0, 0, 0.0005))
    for i in range(na):
        bm.faces.new((rows[0][(i + 1) % na], rows[0][i], c))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=0.0004)
    foil = xk.from_bmesh("FoilWrap", bm, foil_m)
    # inner (gold) face: faces whose normal points inward get the gold material
    foil.data.materials.append(gold_m)
    for p in foil.data.polygons:
        cx, cy = p.center.x, p.center.y
        if p.center.z > 0.003 and (p.normal.x * cx + p.normal.y * cy) < 0: p.material_index = 1
    return pot, soil, foil, H - 0.017

def cyathium(c, d, mats):
    green, gland, stamen = mats
    parts = []
    cup = xk.lathe("Cyathium", [(0, 0), (0.0012, 0.0005), (0.0022, 0.0030), (0.0026, 0.0050), (0.0018, 0.0052), (0.0016, 0.0035), (0, 0.0030)], green, segments=12)
    orient(cup, c, Vector((0, 0, 1)))
    cup.matrix_world = Matrix.Translation(c) @ Vector((0, 0, 1)).rotation_difference(d).to_matrix().to_4x4()
    parts.append(cup)
    # single two-lipped yellow nectar gland on the rim
    up = d
    side = perp_any(up)
    g = xk.prim("uv_sphere", "Gland", gland, radius=0.0016, segments=10, ring_count=6)
    g.location = c + up * 0.0052 + side * 0.0019
    g.scale = (1.0, 1.0, 0.55)
    parts.append(g)
    # a few red-tipped stamens / the stalked female flower
    for k in range(3):
        a = 2 * math.pi * k / 3 + 1.0
        s2 = Matrix.Rotation(a, 3, up) @ side
        p0 = c + up * 0.004; p1 = p0 + up * 0.0028 + s2 * 0.0007
        st = xk.tube("Stamen", [tuple(p0), tuple(p0.lerp(p1, 0.5)), tuple(p1)], 0.00028, stamen, res=3, bevel_res=1)
        parts.append(st)
    return parts

def perp_any(d):
    a = Vector((0, 0, 1)) if abs(d.z) < 0.9 else Vector((1, 0, 0))
    return d.cross(a).normalized()

def build():
    random.seed(21)
    bract_m = leaf_tex("Poinsettia bract", base=(0.30, 0.003, 0.008), vein=(0.15, 0.002, 0.007), n_lat=9, slope=0.62,
                       mid_w=0.03, lat_w=0.045, lat_k=0.55, edge=(0.21, 0.004, 0.009), rough=0.78, seed=2)
    bract_young = leaf_tex("Poinsettia young bract", base=(0.30, 0.012, 0.010), vein=(0.10, 0.06, 0.01), n_lat=8, slope=0.6,
                           mid_w=0.035, lat_w=0.045, lat_k=0.45, edge=(0.16, 0.06, 0.01), rough=0.75, seed=4)
    leaf_m = leaf_tex("Poinsettia leaf", base=(0.012, 0.055, 0.016), vein=(0.10, 0.17, 0.06), n_lat=9, slope=0.6,
                      mid_w=0.03, lat_w=0.04, lat_k=0.5, edge=(0.01, 0.045, 0.012), rough=0.62, seed=6)
    stem_m = xk.mat("Poinsettia stem", (0.06, 0.10, 0.03), rough=0.5)
    pet_m = xk.mat("Red-tinged petiole", (0.22, 0.04, 0.03), rough=0.5)
    cy_mats = (xk.mat("Cyathium green", (0.10, 0.20, 0.04), rough=0.5),
               xk.mat("Nectar gland yellow", (0.85, 0.55, 0.02), rough=0.25, coat=0.5),
               xk.mat("Stamen red", (0.45, 0.05, 0.02), rough=0.5))

    pot, soil, foil, zs = pot_and_foil()

    stems, bracts, ybracts, leaves, pets, cyas = [], [], [], [], [], []
    heads = [(0.0, 0.0, 0.43)]
    for i in range(6):
        az = 2 * math.pi * i / 6 + 0.25 + random.uniform(-0.15, 0.15)
        r = random.uniform(0.11, 0.14)
        heads.append((r * math.cos(az), r * math.sin(az), random.uniform(0.34, 0.39)))
    # main stem splits low (plants are pinched to force 5-7 branches)
    trunk_top = Vector((0.004, -0.003, zs + 0.06))
    stems.append(xk.tube("Trunk", [(0, 0, zs - 0.01), (0.002, 0.0, zs + 0.03), tuple(trunk_top)], 0.0055, stem_m, res=6, bevel_res=3))
    for hi, h in enumerate(heads):
        H = Vector(h)
        p0 = trunk_top
        out = Vector((H.x, H.y, 0))
        p1 = p0 + out * 0.35 + Vector((0, 0, 0.08))
        p2 = Vector((H.x * 0.85, H.y * 0.85, H.z - 0.07))
        stems.append(xk.tube(f"Branch{hi}", [tuple(p0), tuple(p1), tuple(p2), tuple(H - Vector((0, 0, 0.004)))], 0.0035, stem_m, res=8, bevel_res=2))
        # older, lower leaves along the branch (they hide the bare stems as on a real pot crop)
        if hi:
            for k, fr in enumerate((0.45, 0.7)):
                q = p0.lerp(p1, 1.0) if fr < 0.6 else p1.lerp(p2, 0.5)
                az = math.atan2(H.y, H.x) + (0.7 if k else -0.7) + random.uniform(-0.2, 0.2)
                pd = dirv(az, math.radians(20)); pl = 0.04; pe = q + pd * pl
                pets.append(xk.tube("Petiole", [tuple(q), tuple(q.lerp(pe, 0.5) + Vector((0, 0, 0.004))), tuple(pe)], 0.0016, pet_m, res=5, bevel_res=2))
                L = random.uniform(0.12, 0.15)
                lf = leaf_mesh("Leaf", L, L * 0.55, leaf_w, nu=22, nv=6, fold=0.1, curl=random.uniform(0.14, 0.22), thick=0.0004, m=leaf_m)
                orient(lf, pe, dirv(az, math.radians(random.uniform(0, 12))), roll=math.radians(random.uniform(-12, 12)))
                leaves.append(lf)
        # cyathia cluster at the head
        for k in range(7):
            if k == 0: c = H.copy()
            else:
                a = 2 * math.pi * k / 6 + hi
                c = H + Vector((math.cos(a) * 0.0065, math.sin(a) * 0.0065, -0.0015))
            d = (Vector((c.x - H.x, c.y - H.y, 0)) * 25 + Vector((0, 0, 1))).normalized()
            cyas += cyathium(c, d, cy_mats)
        # whorls of bracts (outer largest, nearly horizontal and drooping; inner smaller, more upright)
        outward = Vector((H.x, H.y, 0)).normalized() if out.length > 1e-4 else Vector((1, 0, 0))
        whorls = [(8, 0.125, 0.062, (-4, 8), 0.12, bract_m, -0.006),
                  (6, 0.090, 0.047, (12, 22), 0.07, bract_m, -0.003),
                  (5, 0.055, 0.028, (30, 42), 0.03, bract_young, -0.0005)]
        base_az = math.atan2(outward.y, outward.x)
        for wi, (n, L, W, elr, curl, mm, dz) in enumerate(whorls):
            for k in range(n):
                az = base_az + 2 * math.pi * (k + 0.5 * wi) / n + random.uniform(-0.15, 0.15)
                el = math.radians(random.uniform(*elr))
                if hi > 0:  # side heads tilt outward a little
                    el += 0.12 * math.cos(az - base_az)
                Ls = L * random.uniform(0.88, 1.1)
                b = leaf_mesh("Bract", Ls, W * random.uniform(0.9, 1.1), bract_w, nu=20, nv=6, fold=0.14,
                              curl=curl * random.uniform(0.7, 1.3), thick=0.0004, m=mm)
                orient(b, H + Vector((0, 0, dz)) + dirv(az, 0) * 0.006, dirv(az, el), roll=math.radians(random.uniform(-10, 10)))
                (ybracts if mm is bract_young else bracts).append(b)
        # green leaves on red-tinged petioles 4-7 cm below the head
        for k in range(4 if hi else 5):
            az = base_az + 2 * math.pi * k / (4 if hi else 5) + 0.6 + random.uniform(-0.3, 0.3)
            if hi and math.cos(az - base_az) < -0.3: az += math.pi * 0.5   # avoid pointing back into the plant
            zb = H.z - random.uniform(0.045, 0.07)
            sb = Vector((H.x * 0.95, H.y * 0.95, zb))
            pd = dirv(az, math.radians(25)); pl = random.uniform(0.035, 0.05)
            pe = sb + pd * pl
            pets.append(xk.tube("Petiole", [tuple(sb), tuple(sb.lerp(pe, 0.5) + Vector((0, 0, 0.004))), tuple(pe)], 0.0016, pet_m, res=5, bevel_res=2))
            L = random.uniform(0.11, 0.14)
            lf = leaf_mesh("Leaf", L, L * random.uniform(0.5, 0.58), leaf_w, nu=22, nv=6, fold=0.1,
                           curl=random.uniform(0.1, 0.18), thick=0.0004, m=leaf_m)
            orient(lf, pe, dirv(az, math.radians(random.uniform(-2, 10))), roll=math.radians(random.uniform(-12, 12)))
            leaves.append(lf)

    join(stems, "Stems"); join(bracts, "Bracts"); join(ybracts, "InnerBracts"); join(leaves, "Leaves")
    join(pets, "Petioles"); join(cyas, "Cyathia")
    rest_and_centre()
