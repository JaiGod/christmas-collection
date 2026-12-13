"""Glass water snow globe, 100 mm globe on a turned hardwood base.
Reference: classic 100 mm (approx. 4 in) water snow globe — blown glass sphere with a neck plugged by a
rubber stopper and seated in a turned wooden plinth with a brass trim ring; winter village inside."""
import math, random
import numpy as np
import bmesh
import xk

META = dict(name="Snow Globe", category="Christmas Decor", real_size="100 mm glass globe, 135 mm tall, 96 mm base",
            description="Water-filled glass snow globe with a snowy village (two cottages, fir trees), settled snow, "
                        "drifting flakes, brass trim ring and turned walnut base with felt pad.",
            reference="Standard 100 mm water snow globe (glass sphere with stoppered neck on turned wooden plinth)")


def cyl_uv(o, zmin, zmax, urep=1.0):
    """Cylindrical UVs (angle, height) with seam fix for a lathe mesh."""
    me = o.data
    uv = me.uv_layers.new(name="UVMap")
    for p in me.polygons:
        us = []
        for li in p.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            us.append((math.atan2(co.y, co.x) / (2 * math.pi)) % 1.0)
        if max(us) - min(us) > 0.5:
            us = [u + 1 if u < 0.5 else u for u in us]
        for li, u in zip(p.loop_indices, us):
            co = me.vertices[me.loops[li].vertex_index].co
            uv.data[li].uv = (u * urep, (co.z - zmin) / (zmax - zmin))


def walnut_tex(n=512):
    rng = np.random.default_rng(3)
    x = np.linspace(0, 1, n)[None, :].repeat(n, 0)
    y = np.linspace(0, 1, n)[:, None].repeat(n, 1)
    warp = 0.012 * np.sin(y * 9 + 1.3) + 0.006 * np.sin(y * 23 + x * 5)
    rings = np.sin((x + warp) * 2 * math.pi * 38) * 0.5 + 0.5
    rings = rings ** 3
    fine = rng.random((n, 1)).repeat(n, 1).T * 0.15
    base = np.array([0.20, 0.105, 0.05])
    dark = np.array([0.10, 0.05, 0.022])
    t = np.clip(rings * 0.8 + fine, 0, 1)[..., None]
    rgb = base * (1 - t) + dark * t
    return np.dstack([rgb, np.ones((n, n))]).astype(np.float32)


def bumpy(o, amp, seed, freq=180.0):
    rnd = random.Random(seed)
    waves = [(rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(0, 6.28)) for _ in range(6)]
    for v in o.data.vertices:
        c = v.co
        d = sum(math.sin((c.x * a + c.y * b + c.z * k) * freq + ph) for a, b, k, ph in waves) / 6
        v.co.z += d * amp


def cottage(x, y, rotz, wall_col, scale=1.0):
    import bpy
    s = scale
    W, D, H = 0.0135 * s, 0.0105 * s, 0.0085 * s
    wall = xk.mat("Cottage " + str(wall_col), wall_col, rough=0.7)
    roofm = xk.mat("Roof shingle", (0.18, 0.06, 0.04), rough=0.75)
    snow = xk.mat("Snow", (0.93, 0.95, 0.98), rough=0.55, sss=0.15)
    win = xk.mat("Window glow", (1.0, 0.7, 0.3), rough=0.3, emit=(1.0, 0.62, 0.25), emit_strength=6.0)
    trim = xk.mat("Wood trim", (0.25, 0.14, 0.07), rough=0.6)
    parts = []
    w = xk.prim("cube", "Walls", wall, loc=(0, 0, H / 2), scale=(W / 2, D / 2, H / 2)); xk.bevel(w, 0.0003, 2); parts.append(w)
    # gable ends (triangular prism) via bmesh
    rh = 0.0065 * s
    bm = bmesh.new()
    vs = [bm.verts.new(p) for p in [(-W / 2, -D / 2, H), (W / 2, -D / 2, H), (0, -D / 2, H + rh),
                                    (-W / 2, D / 2, H), (W / 2, D / 2, H), (0, D / 2, H + rh)]]
    bm.faces.new((vs[0], vs[1], vs[2])); bm.faces.new((vs[5], vs[4], vs[3]))
    bm.faces.new((vs[0], vs[3], vs[4], vs[1])); bm.faces.new((vs[1], vs[4], vs[5], vs[2])); bm.faces.new((vs[2], vs[5], vs[3], vs[0]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    parts.append(xk.from_bmesh("Gable", bm, wall, smooth=False))
    # roof slabs with overhang, then a snow layer on each
    slope = math.atan2(rh, W / 2)
    L = math.hypot(W / 2, rh) + 0.0018 * s
    for side in (-1, 1):
        sn_, cs_ = math.sin(slope), math.cos(slope)
        for (nm, mt, t, half, ext) in (("Roof", roofm, 0.0006 * s, 0.0006 * s, 0.0015 * s), ("Roof snow", snow, 0.0017 * s, 0.00055 * s, 0.0011 * s)):
            r = xk.prim("cube", nm, mt, loc=(side * (W / 4 + sn_ * t), 0, H + rh / 2 + cs_ * t),
                        rot=(0, side * slope, 0), scale=(L / 2, D / 2 + ext, half))
            xk.bevel(r, half * 0.8, 2, angle=20); parts.append(r)
    # chimney
    ch = xk.prim("cube", "Chimney", xk.mat("Brick", (0.32, 0.12, 0.08), rough=0.85), loc=(W * 0.22, D * 0.15, H + rh * 0.85), scale=(0.0011 * s, 0.0011 * s, 0.0028 * s))
    parts.append(ch)
    parts.append(xk.prim("cube", "Chimney snow", snow, loc=(W * 0.22, D * 0.15, H + rh * 0.85 + 0.0031 * s), scale=(0.0013 * s, 0.0013 * s, 0.0004 * s)))
    # door + windows on front (-Y)
    parts.append(xk.prim("cube", "Door", trim, loc=(-W * 0.18, -D / 2 - 0.0002, 0.0026 * s), scale=(0.0014 * s, 0.0003, 0.0026 * s)))
    for wx in (W * 0.22,):
        parts.append(xk.prim("cube", "Window", win, loc=(wx, -D / 2 - 0.0002, H * 0.55), scale=(0.0015 * s, 0.0003, 0.0015 * s)))
        parts.append(xk.prim("cube", "Sill", snow, loc=(wx, -D / 2 - 0.0007, H * 0.55 - 0.0018 * s), scale=(0.0019 * s, 0.0006, 0.0003 * s)))
    for wy in (-D * 0.18, D * 0.18):
        parts.append(xk.prim("cube", "Window side", win, loc=(W / 2 + 0.0002, wy, H * 0.55), scale=(0.0003, 0.0012 * s, 0.0014 * s)))
    # pivot around origin, then move
    for p in parts:
        from mathutils import Matrix
        p.matrix_basis = Matrix.Translation((x, y, 0)) @ Matrix.Rotation(rotz, 4, 'Z') @ p.matrix_basis
    return parts


def fir(x, y, z, h):
    needle = xk.mat("Fir needles", (0.03, 0.14, 0.06), rough=0.8)
    snow = xk.mat("Snow", (0.93, 0.95, 0.98), rough=0.55, sss=0.15)
    bark = xk.mat("Bark", (0.16, 0.09, 0.05), rough=0.9)
    xk.prim("cylinder", "Trunk", bark, loc=(x, y, z + h * 0.08), radius=h * 0.05, depth=h * 0.2, vertices=10)
    tiers = 4
    for i in range(tiers):
        t = i / tiers
        zb = z + h * (0.12 + 0.2 * i)
        rr = h * 0.32 * (1 - t * 0.7)
        th = h * 0.36
        xk.prim("cone", "Tier", needle, loc=(x, y, zb + th / 2), radius1=rr, radius2=0, depth=th, vertices=16)
        # snow sitting on top of each tier (thin cap cone)
        xk.prim("cone", "Tier snow", snow, loc=(x, y, zb + th * 0.62), radius1=rr * 0.42, radius2=0, depth=th * 0.42, vertices=16)


def build():
    import bpy
    R = 0.05            # outer globe radius (100 mm globe)
    tg = 0.0028         # glass wall thickness
    neck_r = 0.032
    base_h = 0.042
    cz = base_h + math.sqrt(R * R - neck_r * neck_r) + 0.002
    neck_z0 = base_h - 0.004   # neck sinks into base collar

    # ---------------- wooden base (turned walnut)
    wood = xk.image_mat("Walnut", walnut_tex(), rough=0.35, coat=0.6)
    prof = [(0, 0.0015), (0.046, 0.0015), (0.048, 0.003), (0.048, 0.010), (0.0465, 0.012),
            (0.0445, 0.0135), (0.0445, 0.016), (0.041, 0.020), (0.0385, 0.026), (0.0375, 0.033),
            (0.0385, 0.0375), (0.0385, 0.040), (0.0375, base_h), (0, base_h)]
    b = xk.lathe("Base", prof, wood, segments=96)
    cyl_uv(b, 0, base_h, urep=3)
    felt = xk.mat("Felt pad", (0.03, 0.12, 0.06), rough=1.0, sheen=1.0)
    xk.lathe("Felt", [(0, 0), (0.0455, 0), (0.0455, 0.0015), (0, 0.0015)], felt, segments=96)
    brass = xk.mat("Brass trim", (0.86, 0.66, 0.33), rough=0.25, metal=1.0)
    xk.prim("torus", "Trim ring", brass, loc=(0, 0, base_h + 0.0008), major_radius=0.0352, minor_radius=0.0016,
            major_segments=96, minor_segments=12)

    # ---------------- glass globe: neck + sphere shell (solidified inward)
    glass = xk.mat("Globe glass", (0.97, 0.99, 1.0), rough=0.02, trans=1.0, ior=1.5)
    a0 = math.asin(-(math.sqrt(R * R - neck_r * neck_r)) / R)
    sz = cz - math.sqrt(R * R - neck_r * neck_r)
    gp = [(neck_r, neck_z0), (neck_r, sz)]
    n = 60
    for i in range(1, n + 1):
        a = a0 + (math.pi / 2 - a0) * i / n
        r = R * math.cos(a)
        gp.append((r if i < n else 0, cz + R * math.sin(a)))
    g = xk.lathe("Globe", gp, glass, segments=96, cap=False)
    md = g.modifiers.new("Wall", 'SOLIDIFY'); md.thickness = tg; md.offset = -1; md.use_even_offset = True
    xk.apply_mods(g)

    # ---------------- water fill (slightly inside glass)
    water = xk.mat("Water", (0.93, 0.97, 1.0), rough=0.0, trans=1.0, ior=1.33)
    Ri = R - tg - 0.0003
    wz0 = neck_z0 + 0.006  # top of rubber stopper
    a1 = math.asin(max(-1, (wz0 - cz) / Ri))
    wp = [(0, wz0), (Ri * math.cos(a1), wz0)]
    for i in range(1, n + 1):
        a = a1 + (math.pi / 2 - a1) * i / n
        wp.append((Ri * math.cos(a) if i < n else 0, cz + Ri * math.sin(a)))
    xk.lathe("Water", wp, water, segments=96)
    # rubber stopper visible through the neck
    rubber = xk.mat("Stopper", (0.05, 0.05, 0.05), rough=0.8)
    xk.lathe("Stopper", [(0, neck_z0), (neck_r - tg - 0.0002, neck_z0), (neck_r - tg - 0.0002, wz0 - 0.0002), (0, wz0 - 0.0002)], rubber, segments=64)

    # ---------------- snow ground mound (settled snow)
    snow = xk.mat("Snow", (0.93, 0.95, 0.98), rough=0.55, sss=0.15)
    def inner_r(z):
        return math.sqrt(max(0, Ri * Ri - (z - cz) ** 2)) - 0.0008
    gz = wz0
    mound = [(0, gz + 0.015), (0.012, gz + 0.0145), (0.024, gz + 0.0125), (0.032, gz + 0.0095)]
    mz = gz + 0.0075
    mound += [(inner_r(mz), mz), (inner_r(gz + 0.0045), gz + 0.0045), (inner_r(gz + 0.0005) , gz + 0.0005), (0, gz + 0.0005)]
    mound = list(reversed(mound))
    m = xk.lathe("Snow ground", mound, snow, segments=96)
    # gentle drifts
    me = m.data
    for v in me.vertices:
        if v.co.z > gz + 0.009:
            v.co.z += 0.0012 * math.sin(v.co.x * 260 + 0.7) * math.cos(v.co.y * 210 - 0.3)
    ground_top = lambda rr: gz + 0.015 - 0.0055 * (rr / 0.032) ** 2

    # ---------------- village
    for (x, y, rz, col, sc) in [(-0.009, 0.004, math.radians(-20), (0.55, 0.10, 0.08), 1.0),
                                 (0.012, -0.004, math.radians(25), (0.85, 0.78, 0.62), 0.85)]:
        parts = cottage(x, y, rz, col, sc)
        zz = ground_top(math.hypot(x, y)) - 0.0012
        for p in parts: p.location.z += zz
    for (x, y, h) in [(0.006, 0.016, 0.03), (-0.022, -0.008, 0.022), (0.022, 0.013, 0.018), (-0.003, -0.019, 0.015)]:
        fir(x, y, ground_top(math.hypot(x, y)) - 0.001, h)

    # small snow drifts at house walls
    for (x, y) in [(-0.004, -0.004), (0.016, -0.011), (-0.017, 0.006)]:
        d = xk.prim("uv_sphere", "Drift", snow, loc=(x, y, ground_top(math.hypot(x, y)) - 0.0004), radius=0.004, segments=16, ring_count=8,
                    scale=(1.2, 0.8, 0.28))

    # ---------------- floating flakes in the water
    rnd = random.Random(11)
    flake = xk.prim("ico_sphere", "Flake", snow, loc=(0, 0, 0), radius=0.0007, subdivisions=1, scale=(1, 1, 0.35))
    placed = 0
    while placed < 45:
        x, y, z = rnd.uniform(-0.04, 0.04), rnd.uniform(-0.04, 0.04), rnd.uniform(cz - 0.012, cz + 0.042)
        if (x * x + y * y + (z - cz) ** 2) < (Ri - 0.004) ** 2:
            xk.dup(flake, loc=(x, y, z), rot=(rnd.uniform(0, 3), rnd.uniform(0, 3), rnd.uniform(0, 3)),
                   scale=(rnd.uniform(0.6, 1.3),) * 2 + (0.35,))
            placed += 1
    flake.location = (0.01, -0.02, cz + 0.02)
