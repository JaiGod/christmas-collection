"""Clip-on blown-glass fly-agaric (toadstool) ornament.
Reference: German / Lauscha-style "Fliegenpilz mit Clip" glass mushrooms (Kaethe Wohlfahrt, Bronner's,
Kurt Adler, vintage 1940s West-German clip mushrooms): a thin blown-glass toadstool ~5-6 cm tall with
a red lacquered domed cap carrying raised white glitter-paint dots, cream underside with moulded gills,
a white bulbous stem with a skirt-like ring; the glass neck under the stem sits in a crimped metal cup
soldered to a stamped tin spring clip (two jaws, toothed tips, coil spring)."""
import math, random, bmesh
from mathutils import Vector, Matrix
import bpy
import xk

META = dict(name="Glass Mushroom Clip Ornament", category="Tree Ornaments",
            real_size="56 mm tall incl. clip (glass toadstool 52 mm), 42 mm cap diameter, clip 40 mm long",
            description="Blown-glass fly-agaric toadstool: red lacquered dome with raised white dots, cream gilled underside, "
                        "white stem with ring and bulb, set in a crimped metal cup on a toothed tin spring clip.",
            reference="Lauscha / German clip-on glass fly agaric ornaments (Kaethe Wohlfahrt, Bronner's, Kurt Adler)")

MX = -0.007   # mushroom axis x (sits on the upper jaw, ahead of the spring)

def strip(name, pts, w, t, m):
    """Rectangular-section strip following a polyline in the XZ plane (stamped tin jaw)."""
    bm = bmesh.new(); rows = []
    P = [Vector(p) for p in pts]
    for i, p in enumerate(P):
        a = P[max(i - 1, 0)]; b = P[min(i + 1, len(P) - 1)]
        T = (b - a).normalized(); N = Vector((-T.z, 0, T.x))
        rows.append([bm.verts.new(p + N * sn * t / 2 + Vector((0, sw * w / 2, 0)))
                     for sn, sw in ((-1, -1), (-1, 1), (1, 1), (1, -1))])
    for r0, r1 in zip(rows, rows[1:]):
        for k in range(4):
            bm.faces.new((r0[k], r0[(k + 1) % 4], r1[(k + 1) % 4], r1[k]))
    bm.faces.new(list(reversed(rows[0]))); bm.faces.new(rows[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, m, smooth=False)
    xk.bevel(o, 0.00015, 2)
    return o

def upper_z(x):   # centre-line of the upper jaw
    return 0.0015 + (x + 0.022) * 0.127

def build():
    random.seed(4)
    red = xk.mat("Lacquer red", (0.66, 0.025, 0.02), rough=0.18, metal=0.35, coat=1.0)
    dot = xk.mat("Glitter white", (0.93, 0.93, 0.9), rough=0.5, metal=0.15, coat=0.4)
    stemm = xk.mat("White glass paint", (0.9, 0.88, 0.82), rough=0.3, metal=0.15, coat=0.8)
    under = xk.mat("Cream underside", (0.86, 0.78, 0.62), rough=0.4, metal=0.12, coat=0.6)
    tin = xk.mat("Tin plate", (0.82, 0.72, 0.48), rough=0.32, metal=1.0)
    steel = xk.mat("Spring steel", (0.66, 0.66, 0.68), rough=0.3, metal=1.0)

    # ---- glass stem (neck, bulb, shaft) ----
    sp = [(0.0, 0.0047), (0.0030, 0.0047), (0.0032, 0.0060), (0.0032, 0.0082), (0.0055, 0.0095), (0.0074, 0.0110),
          (0.0080, 0.0130), (0.0077, 0.0150), (0.0066, 0.0185), (0.0059, 0.0230), (0.0056, 0.0300), (0.0055, 0.0370), (0.0, 0.0370)]
    st = xk.lathe("Stem", sp, stemm, segments=64); st.location.x = MX
    # skirt ring on the stem
    rp = [(0.0057, 0.0318), (0.0072, 0.0313), (0.0084, 0.0296), (0.0088, 0.0286), (0.0084, 0.0284), (0.0070, 0.0300), (0.0056, 0.0305)]
    ring = xk.lathe("Ring", rp, stemm, segments=64, cap=False); ring.location.x = MX
    sol = ring.modifiers.new("s", 'SOLIDIFY'); sol.thickness = 0.0003
    # ---- cap: red dome + gilled underside ----
    R, H, zc = 0.0212, 0.0165, 0.0395
    dome = []
    for i in range(0, 41):
        ph = math.radians(93) * i / 40
        dome.append((R * math.sin(ph), zc + H * math.cos(ph)))
    dome[0] = (0.0, zc + H)
    capo = xk.lathe("CapTop", dome + [(R * 0.985, zc - 0.0012)], red, segments=120, cap=False)
    capo.location.x = MX
    up = [(R * 0.985, zc - 0.0012), (0.0195, zc - 0.0016), (0.0150, zc - 0.0020), (0.0100, zc - 0.0026), (0.0060, zc - 0.0034), (0.0, zc - 0.0034)]
    capu = xk.lathe("CapUnder", up, under, segments=120, cap=False)
    for v in capu.data.vertices:   # moulded radial gills
        r = math.hypot(v.co.x, v.co.y)
        if 0.0068 < r < 0.0190:
            a = math.atan2(v.co.y, v.co.x)
            v.co.z -= 0.00045 * max(0.0, math.cos(a * 30)) ** 2 * math.sin(math.pi * (r - 0.0068) / 0.0122)
    capu.location.x = MX
    # raised glitter dots (painted, slightly domed), golden-angle spread over the cap
    n = 26
    for i in range(n):
        f = (i + 0.5) / n
        ph = math.radians(6 + 74 * math.sqrt(f)) + random.uniform(-0.05, 0.05)
        th = i * 2.39996 + random.uniform(-0.2, 0.2)
        s = random.uniform(0.0011, 0.0024) * (1.0 if ph > 0.4 else 1.2)
        p = Vector((MX + R * math.sin(ph) * math.cos(th), R * math.sin(ph) * math.sin(th), zc + H * math.cos(ph)))
        nrm = Vector((math.sin(ph) * math.cos(th) / R, math.sin(ph) * math.sin(th) / R, math.cos(ph) / H)).normalized()
        o = xk.prim("uv_sphere", "Dot", dot, loc=p, segments=14, ring_count=8, radius=1.0)
        o.scale = (s * random.uniform(0.85, 1.15), s * random.uniform(0.85, 1.15), s * 0.32)
        o.rotation_euler = nrm.to_track_quat('Z', 'Y').to_euler()

    # ---- crimped metal cup holding the glass neck ----
    zt = upper_z(MX) + 0.00025
    cup = xk.lathe("Cup", [(0.0, zt), (0.0040, zt), (0.0043, zt + 0.0006), (0.0042, zt + 0.0032), (0.0036, zt + 0.0042),
                           (0.0033, zt + 0.0042), (0.0034, zt + 0.0012), (0.0, zt + 0.0012)], tin, segments=72)
    for v in cup.data.vertices:
        a = math.atan2(v.co.y, v.co.x); r = math.hypot(v.co.x, v.co.y)
        if r > 0.0035 and v.co.z > zt + 0.001:
            k = 1 + 0.08 * max(0, math.cos(a * 10)) * (v.co.z - zt) / 0.0042
            v.co.x *= k; v.co.y *= k
    cup.location.x = MX

    # ---- stamped tin spring clip (along X) ----
    xs = [-0.0220 + i * 0.0010 for i in range(39)]
    upts = [(x, 0, upper_z(x)) for x in xs]
    upts[0] = (-0.0222, 0, 0.0011); upts[-1] = (0.0172, 0, upper_z(0.0172) + 0.0006)
    strip("UpperJaw", upts, 0.0052, 0.0005, tin)
    lpts = [(-0.0222, 0, 0.0007), (-0.0210, 0, 0.00025)] + [(x, 0, 0.00025) for x in xs[2:]] + [(0.0175, 0, 0.0005)]
    strip("LowerJaw", lpts, 0.0052, 0.0005, tin)
    # gripping teeth near the tips
    for i in range(4):
        x = -0.0205 + i * 0.0011
        t1 = xk.prim("cube", "Tooth", tin, loc=(x, 0, 0.00055), rot=(0, math.radians(45), 0), scale=(0.00022, 0.0024, 0.00022))
        t2 = xk.prim("cube", "Tooth", tin, loc=(x, 0, upper_z(x) - 0.0003), rot=(0, math.radians(45), 0), scale=(0.00022, 0.0024, 0.00022))
    # coil spring between the jaws at the pivot
    zc_s = (0.0005 + upper_z(0.0) - 0.00025) / 2
    rs = (upper_z(0.0) - 0.00025 - 0.0005) / 2 - 0.0002
    pts = []
    turns, steps = 5, 5 * 16
    for k in range(steps + 1):
        a = 2 * math.pi * turns * k / steps
        pts.append((rs * math.cos(a), -0.0022 + 0.0044 * k / steps, zc_s + rs * math.sin(a)))
    # legs running back along the inner faces toward the press end
    leg_lo = [(0.0, -0.0022, zc_s - rs), (0.006, -0.0022, 0.00070), (0.010, -0.0022, 0.00070)]
    leg_hi = [(rs, 0.0022, zc_s), (0.006, 0.0022, upper_z(0.006) - 0.00045), (0.010, 0.0022, upper_z(0.010) - 0.00045)]
    xk.tube("Spring", list(reversed(leg_lo[1:])) + pts + leg_hi[1:], 0.0002, steel, res=6, bevel_res=2)

    # recentre on X/Y
    mn, mx = xk._bounds()
    off = Vector(((mn.x + mx.x) / 2, (mn.y + mx.y) / 2, mn.z))
    for o in bpy.context.scene.objects:
        if o.parent is None: o.location -= off
