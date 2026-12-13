"""Victorian-style garden lamppost dressed for Christmas.
Reference: 1.7-1.8 m 'miniature' Victorian garden lamp posts (English Lampposts 'Countess' 1.7 m,
Black Country Metalworks 1.5 m sets): square plinth, flared cast base with lobes, fluted 75 mm shaft,
moulded capital, round fitter, four-sided tapered lantern (narrow bottom, wide top) with glass panes,
pyramid roof with vent cap and finial. Dressed with a 3-turn pine garland spiral and a red wired-ribbon bow."""
import math, random, bmesh
import xk
from mathutils import Vector, Matrix

META = dict(name="Victorian Lamppost with Garland", category="Outdoor Decor",
            real_size="1.85 m tall, 26 cm square plinth, 75 mm fluted shaft, lantern 30 cm across the roof eave",
            description="Black cast-iron style garden lamppost with tapered four-pane lantern, glowing bulb, spiral pine garland and red ribbon bow.",
            reference="Miniature Victorian garden lamp posts 1.5-1.8 m (English Lampposts 'Countess', Black Country Metalworks) + standard 9 ft pine garland and 2.5 in wired ribbon bow")

S2 = math.sqrt(2)


def sweep_profile(name, pts, profile, m, closed_profile=True, twist=None, scale=None, smooth=True):
    """Sweep 2D profile [(x,y)] along polyline pts with parallel transport frames."""
    pts = [Vector(p) for p in pts]
    n = len(pts)
    tans = [(pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized() for i in range(n)]
    ref = Vector((0, 0, 1)) if abs(tans[0].z) < 0.9 else Vector((1, 0, 0))
    N = tans[0].cross(ref).normalized()
    bm = bmesh.new(); rings = []
    for i in range(n):
        if i: N = (N - tans[i] * N.dot(tans[i])).normalized()
        B = tans[i].cross(N).normalized()
        t = i / (n - 1)
        a = twist(t) if twist else 0.0
        Nn = N * math.cos(a) + B * math.sin(a); Bn = tans[i].cross(Nn)
        sc = scale(t) if scale else 1.0
        rings.append([bm.verts.new(pts[i] + (Nn * x + Bn * y) * sc) for x, y in profile])
    k = len(profile)
    rng = k if closed_profile else k - 1
    for i in range(n - 1):
        for j in range(rng):
            j2 = (j + 1) % k
            bm.faces.new((rings[i][j], rings[i][j2], rings[i + 1][j2], rings[i + 1][j]))
    if closed_profile:
        bm.faces.new(list(reversed(rings[0]))); bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m, smooth), rings


def slab(name, quad, thick, m):
    """Thin solid panel from 4 corner points (thickness along face normal)."""
    q = [Vector(p) for p in quad]
    nrm = (q[1] - q[0]).cross(q[3] - q[0]).normalized()
    bm = bmesh.new()
    a = [bm.verts.new(p - nrm * thick / 2) for p in q]
    b = [bm.verts.new(p + nrm * thick / 2) for p in q]
    bm.faces.new(a[::-1]); bm.faces.new(b)
    for i in range(4):
        i2 = (i + 1) % 4
        bm.faces.new((a[i], a[i2], b[i2], b[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m, smooth=False)


def build():
    random.seed(7)
    iron = xk.mat("Cast iron black paint", (0.014, 0.015, 0.016), rough=0.38, metal=0.25, coat=0.3)
    glass = xk.mat("Lantern glass", (0.95, 0.95, 0.92), rough=0.04, trans=1.0, ior=1.5)
    glow = xk.mat("Bulb glow", (1.0, 0.86, 0.62), rough=0.3, emit=(1.0, 0.78, 0.5), emit_strength=12.0)
    brass = xk.mat("Socket brass", (0.75, 0.58, 0.3), rough=0.35, metal=1.0)
    stem = xk.mat("Garland wire stem", (0.12, 0.07, 0.035), rough=0.8)
    nd1 = xk.mat("Pine needle dark", (0.018, 0.075, 0.03), rough=0.55)
    nd2 = xk.mat("Pine needle light", (0.04, 0.12, 0.045), rough=0.55)
    ribbon = xk.mat("Red velvet ribbon", (0.36, 0.004, 0.01), rough=0.6, sheen=0.15)
    cone_m = xk.mat("Pine cone", (0.16, 0.085, 0.04), rough=0.8)

    # ---------------- plinth (square) + base + shaft
    p = xk.lathe("Plinth", [(0, 0), (0.13 * S2, 0), (0.13 * S2, 0.028), (0.12 * S2, 0.035), (0, 0.035)], iron, segments=4, smooth=False)
    p.rotation_euler = (0, 0, math.pi / 4); xk.bevel(p, 0.003, 2)
    base_prof = [(0, 0.035), (0.112, 0.035), (0.112, 0.05), (0.1, 0.058), (0.104, 0.07), (0.098, 0.082),
                 (0.084, 0.094), (0.072, 0.13), (0.062, 0.18), (0.055, 0.25), (0.05, 0.33), (0.05, 0.37),
                 (0.057, 0.385), (0.059, 0.395), (0.052, 0.408), (0.044, 0.42), (0.044, 0.44), (0, 0.44)]
    base = xk.lathe("Base", base_prof, iron, segments=96)
    for v in base.data.vertices:   # 8 cast lobes on the flare
        if 0.094 < v.co.z < 0.37:
            a = math.atan2(v.co.y, v.co.x); r = math.hypot(v.co.x, v.co.y)
            w = math.sin(math.pi * (v.co.z - 0.094) / 0.276)
            k = 1 + 0.09 * w * max(0.0, math.cos(a * 8)) ** 2
            v.co.x *= k; v.co.y *= k
    shaft = xk.lathe("Fluted shaft", [(0, 0.43), (0.0375, 0.43), (0.0375, 1.30), (0, 1.30)], iron, segments=128)
    for v in shaft.data.vertices:
        r = math.hypot(v.co.x, v.co.y)
        if r > 0.01:
            a = math.atan2(v.co.y, v.co.x)
            k = 1 - 0.05 * max(0.0, math.cos(a * 16)) ** 3
            v.co.x *= k; v.co.y *= k
    xk.lathe("Shaft collar", [(0, 0.425), (0.046, 0.425), (0.048, 0.432), (0.046, 0.44), (0, 0.44)], iron, segments=64)
    cap_prof = [(0, 1.295), (0.044, 1.295), (0.047, 1.305), (0.044, 1.315), (0.04, 1.33), (0.041, 1.345),
                (0.055, 1.365), (0.062, 1.378), (0.06, 1.388), (0.045, 1.398), (0.033, 1.415), (0.031, 1.45), (0, 1.45)]
    xk.lathe("Capital", cap_prof, iron, segments=96)

    # ---------------- lantern
    xk.lathe("Fitter", [(0, 1.445), (0.034, 1.445), (0.05, 1.462), (0.05, 1.47), (0, 1.47)], iron, segments=64)
    tray = xk.lathe("Lantern tray", [(0, 1.468), (0.07 * S2, 1.468), (0.086 * S2, 1.49), (0.086 * S2, 1.5), (0, 1.5)], iron, segments=4, smooth=False)
    tray.rotation_euler = (0, 0, math.pi / 4); xk.bevel(tray, 0.002, 2)
    zb, zt, hb, ht = 1.50, 1.70, 0.078, 0.116
    corners_b = [Vector((sx * hb, sy * hb, zb)) for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    corners_t = [Vector((sx * ht, sy * ht, zt)) for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    for i in range(4):
        cb, ct = corners_b[i], corners_t[i]
        sweep_profile(f"Corner post {i}", [cb, ct], [(-0.006, -0.006), (0.006, -0.006), (0.006, 0.006), (-0.006, 0.006)], iron, smooth=False)
        j = (i + 1) % 4
        inset = 0.004
        q = [corners_b[i], corners_b[j], corners_t[j], corners_t[i]]
        ctr = sum(q, Vector()) / 4
        q = [c + (ctr - c).normalized() * inset for c in q]
        slab(f"Glass pane {i}", q, 0.003, glass)
        # glazing bar across the middle of each pane
        mid_a = (corners_b[i] + corners_t[i]) / 2; mid_b = (corners_b[j] + corners_t[j]) / 2
        sweep_profile(f"Glazing bar {i}", [mid_a, mid_b], [(-0.003, -0.003), (0.003, -0.003), (0.003, 0.003), (-0.003, 0.003)], iron, smooth=False)
    band = xk.lathe("Top band", [(0, zt - 0.004), (0.124 * S2, zt - 0.004), (0.124 * S2, zt + 0.014), (0, zt + 0.014)], iron, segments=4, smooth=False)
    band.rotation_euler = (0, 0, math.pi / 4)
    roof = xk.lathe("Roof", [(0, zt + 0.01), (0.15 * S2, zt + 0.01), (0.152 * S2, zt + 0.018), (0.142 * S2, zt + 0.022),
                             (0.045 * S2, zt + 0.07), (0.04 * S2, zt + 0.074), (0, zt + 0.074)], iron, segments=4, smooth=False)
    roof.rotation_euler = (0, 0, math.pi / 4); xk.bevel(roof, 0.002, 2)
    zr = zt + 0.074
    xk.lathe("Vent cap", [(0, zr), (0.026, zr), (0.026, zr + 0.012), (0.04, zr + 0.016), (0.036, zr + 0.022),
                          (0.012, zr + 0.032), (0, zr + 0.032)], iron, segments=48)
    xk.lathe("Finial", [(0, zr + 0.03), (0.006, zr + 0.03), (0.006, zr + 0.036), (0.011, zr + 0.042), (0.009, zr + 0.05),
                        (0.003, zr + 0.06), (0.0045, zr + 0.065), (0.0, zr + 0.075)], iron, segments=32)
    # bulb + socket
    xk.lathe("Lamp socket", [(0, 1.5), (0.014, 1.5), (0.014, 1.54), (0.011, 1.545), (0, 1.545)], brass, segments=32)
    xk.lathe("Candle bulb", [(0, 1.544), (0.009, 1.546), (0.012, 1.56), (0.014, 1.578), (0.011, 1.595), (0.004, 1.607), (0, 1.61)], glow, segments=32)

    # ---------------- pine garland spiral (3 turns), needles as tapered 3-sided spikes
    turns, z0, z1, rc = 3.0, 0.48, 1.27, 0.082
    path = []
    for i in range(241):
        t = i / 240
        a = 2 * math.pi * turns * t - math.pi / 2
        path.append(Vector((rc * math.cos(a), rc * math.sin(a), z0 + (z1 - z0) * t)))
    xk.tube("Garland stem", [tuple(p) for p in path[::6]], 0.004, stem, res=6, bevel_res=2)
    bms = {nd1: bmesh.new(), nd2: bmesh.new()}
    L = sum((path[i + 1] - path[i]).length for i in range(240))
    count = int(L * 3400)
    for _ in range(count):
        t = random.random()
        fi = t * 240; i0 = min(int(fi), 239); f = fi - i0
        c = path[i0].lerp(path[i0 + 1], f)
        tg = (path[i0 + 1] - path[i0]).normalized()
        nrm = tg.cross(Vector((0, 0, 1))).normalized(); bnr = tg.cross(nrm)
        ang = random.uniform(0, 2 * math.pi)
        radial = nrm * math.cos(ang) + bnr * math.sin(ang)
        d = (radial + tg * random.uniform(0.1, 0.7)).normalized()
        ln = random.uniform(0.045, 0.075)
        base_pt = c + radial * 0.004 + tg * random.uniform(-0.01, 0.0)
        tip = base_pt + d * ln
        # skip needles that would go into the shaft
        if math.hypot(tip.x, tip.y) < 0.04: continue
        side = d.cross(radial if abs(d.dot(radial)) < 0.95 else tg).normalized(); up = d.cross(side)
        w = 0.0014
        bm = bms[nd1 if random.random() < 0.6 else nd2]
        vb = [bm.verts.new(base_pt + (side * math.cos(k * 2.094) + up * math.sin(k * 2.094)) * w) for k in range(3)]
        vt = bm.verts.new(tip)
        for k in range(3):
            bm.faces.new((vb[k], vb[(k + 1) % 3], vt))
        bm.faces.new(vb[::-1])
    for m_, bm in bms.items():
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        xk.from_bmesh("Garland needles " + m_.name, bm, m_, smooth=True)
    # a few pine cones tucked into the garland (real garlands carry them)
    for t in (0.12, 0.38, 0.63, 0.88):
        i0 = int(t * 240); c = path[i0]; out = Vector((c.x, c.y, 0)).normalized()
        pos = c + out * 0.045
        prof = [(0, -0.022)]
        for k in range(1, 12):
            z = -0.022 + 0.044 * k / 12
            prof.append((0.013 * math.sin(math.pi * k / 12) ** 0.7, z))
        prof.append((0, 0.022))
        pc = xk.lathe("Pine cone", prof, cone_m, segments=20)
        for v in pc.data.vertices:  # scale ridges
            a = math.atan2(v.co.y, v.co.x)
            k = 1 + 0.12 * math.cos(a * 8 + v.co.z * 400)
            v.co.x *= k; v.co.y *= k
        pc.location = pos
        pc.rotation_euler = (out.to_track_quat('Z', 'Y').to_euler())
        pc.rotation_euler.x += 0.6

    # ---------------- red bow at the top of the garland (front, -Y), 60 mm wired ribbon
    bz, by = 1.315, -0.066
    W, T = 0.03, 0.0012
    rib_prof = [(-W, -T), (0, -T), (W, -T), (W, T), (0, T), (-W, T)]
    knot_c = Vector((0, by - 0.008, bz))
    # loops: each is a teardrop path leaving the knot sideways and returning; ribbon width along Z
    for side in (-1, 1):
        pts = []
        for i in range(33):
            t = i / 32; a = 2 * math.pi * t
            x = side * (0.085 * (1 - math.cos(a)) / 2 + 0.006)
            y = -0.026 * math.sin(a) - 0.004
            z = 0.012 * math.sin(a) * side * 0.5 + 0.01 * (1 - math.cos(a)) / 2
            pts.append(knot_c + Vector((x, y, z)))
        pts[-1] = pts[0] + Vector((0, 0.0005, 0))
        # profile oriented so ribbon width is roughly vertical
        sweep_profile(f"Bow loop {side}", pts, rib_prof, ribbon,
                      scale=lambda t: 0.85 + 0.15 * math.sin(math.pi * t), twist=lambda t: math.pi / 2)
    # tails with V-notched ends
    for side in (-1, 1):
        pts = [knot_c + Vector((side * (0.006 + 0.01 * t), -0.004 - 0.01 * math.sin(math.pi * t) , -0.16 * t))
               for t in [i / 20 for i in range(21)]]
        o, rings = sweep_profile(f"Bow tail {side}", pts, rib_prof, ribbon,
                                 twist=lambda t: math.pi / 2 + side * 0.25 * t)
        # V-notch: pull the centre profile points of the last ring up
        end = rings[-1]; prev = rings[-2]
        me = o.data
        for idx in (1, 4):
            vi = (len(rings) - 1) * 6 + idx
            vprev = (len(rings) - 2) * 6 + idx
            me.vertices[vi].co = me.vertices[vi].co.lerp(me.vertices[vprev].co, 0.0) + Vector((0, 0, 0.022))
    knot = xk.prim("uv_sphere", "Bow knot", ribbon, loc=knot_c + Vector((0, -0.006, 0.004)),
                   radius=0.016, segments=24, ring_count=12)
    knot.scale = (0.85, 0.6, 1.0)
    # ribbon tie wrapping round the shaft behind the bow
    tie = xk.prim("torus", "Bow tie band", ribbon, loc=(0, 0, bz), major_radius=0.045, minor_radius=0.004,
                  major_segments=48, minor_segments=8)
    tie.scale = (1, 1, 2.2)
