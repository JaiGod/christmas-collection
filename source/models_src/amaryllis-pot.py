"""Red amaryllis (Hippeastrum) in a terracotta pot.
Reference: holiday 'Red Lion'-type Hippeastrum grown from a ~30 cm-circumference bulb in a 6-inch (15 cm) pot:
bulb planted with its upper third above the soil, single hollow flower scape ~45 cm tall, an umbel of four
trumpet flowers (~17 cm across, six tepals = 3 outer + 3 inner, greenish throat, six declinate stamens curving
upward and a longer 3-lobed style) on short pedicels above two papery spathe bracts, and distichous (two-ranked)
strap-shaped leaves ~3.5 cm wide."""
import math, random, bmesh
import numpy as np
import bpy
from mathutils import Vector
import xk

META = dict(name="Red Amaryllis in Pot", category="Christmas Plants", real_size="approx. 72 cm tall, 15 cm (6 in) pot",
            description="Hippeastrum bulb in a 15 cm terracotta pot: papery tunic bulb, hollow 45 cm scape, umbel of four "
                        "red six-tepal trumpet flowers with green throats, curved stamens and 3-lobed stigma, two spathe bracts, "
                        "and two-ranked strap leaves.",
            reference="Hippeastrum 'Red Lion'-type holiday amaryllis (UMN / Wisconsin extension growing guides)")

def smooth(a, b, x):
    t = min(1, max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t)

def surface(name, NU, NV, fn, m, thick=0.0, uv=True):
    """Grid surface fn(s, w) -> Vector for s in [0,1], w in [-1,1]; UV = (w01, s). Optional solidify thickness."""
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("UVMap") if uv else None
    vs = [[bm.verts.new(fn(i / NU, -1 + 2 * j / NV)) for j in range(NV + 1)] for i in range(NU + 1)]
    for i in range(NU):
        for j in range(NV):
            f = bm.faces.new((vs[i][j], vs[i][j + 1], vs[i + 1][j + 1], vs[i + 1][j]))
            if uv:
                for lp, (ii, jj) in zip(f.loops, ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j))):
                    lp[uvl].uv = (jj / NV, ii / NU)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    o = xk.from_bmesh(name, bm, m)
    if thick:
        md = o.modifiers.new("Solid", 'SOLIDIFY'); md.thickness = thick; md.offset = 0
    return o

def tepal_texture():
    H, W = 256, 64
    img = np.zeros((H, W, 4), np.float32); img[..., 3] = 1
    s = (np.arange(H) + 0.5) / H
    x = (np.arange(W) + 0.5) / W
    throat = np.array([0.42, 0.55, 0.12]); red = np.array([0.62, 0.0, 0.01])
    for i in range(H):
        k = smooth(0.08, 0.32, s[i])
        row = throat * (1 - k) + red * k
        img[i, :, :3] = row
    # longitudinal veins (darker) and a slightly darker edge
    veins = 0.5 + 0.5 * np.cos(x * 2 * np.pi * 13)
    for i in range(H):
        k = smooth(0.2, 0.4, s[i]) * (1 - smooth(0.85, 1.0, s[i]) * 0.5)
        edge = np.clip((np.abs(x - 0.5) - 0.42) / 0.08, 0, 1)
        img[i, :, :3] = img[i, :, :3] * (1 - 0.08 * k * veins[:, None]) * (1 - edge[:, None] * 0.35 * k)
    return img

def build():
    rnd = random.Random(3)
    clay = xk.mat("Terracotta", (0.42, 0.14, 0.06), rough=0.85)
    soil = xk.mat("Potting soil", (0.045, 0.028, 0.018), rough=0.95)
    tunic = xk.mat("Bulb tunic", (0.42, 0.27, 0.14), rough=0.8)
    scape_m = xk.mat("Scape green", (0.10, 0.24, 0.05), rough=0.42, coat=0.2)
    leaf_m = xk.mat("Leaf green", (0.035, 0.13, 0.025), rough=0.35, coat=0.3)
    ovary_m = xk.mat("Ovary green", (0.12, 0.28, 0.05), rough=0.45)
    bract_m = xk.mat("Spathe bract", (0.45, 0.33, 0.18), rough=0.8)
    fil_m = xk.mat("Filament", (0.60, 0.12, 0.08), rough=0.5)
    anther_m = xk.mat("Anther pollen", (0.80, 0.62, 0.20), rough=0.8)
    stig_m = xk.mat("Stigma", (0.75, 0.55, 0.45), rough=0.6)
    tepal_m = xk.image_mat("Amaryllis tepal", tepal_texture(), rough=0.45)

    # ---------------- pot: 15 cm terracotta standard pot with rolled rim band, hollow walls, drainage saucer
    H = 0.13
    xk.lathe("Pot", [(0.0, 0.004), (0.054, 0.004), (0.056, 0.006), (0.071, 0.100), (0.0745, 0.101), (0.0755, 0.104),
                     (0.0755, 0.127), (0.0745, H), (0.068, H), (0.0672, 0.104), (0.052, 0.012), (0.0, 0.012)],
             clay, segments=72, cap=False)
    xk.lathe("Saucer", [(0.0, 0.0), (0.066, 0.0), (0.071, 0.002), (0.074, 0.010), (0.0712, 0.010), (0.068, 0.004),
                        (0.0, 0.004)], clay, segments=72, cap=False)
    # soil surface with crumbly relief
    bm = bmesh.new()
    zs = 0.116
    rings = [[bm.verts.new((0, 0, zs))]]
    for k in range(1, 11):
        r = 0.0673 * k / 10
        ring = []
        n = 64
        for i in range(n):
            a = 2 * math.pi * i / n
            dz = rnd.uniform(-0.0015, 0.0015) if k < 10 else 0.0
            ring.append(bm.verts.new((r * math.cos(a), r * math.sin(a), zs + dz + 0.002 * (k / 10) ** 3)))
        rings.append(ring)
    for i in range(64):
        bm.faces.new((rings[0][0], rings[1][i], rings[1][(i + 1) % 64]))
    for r0, r1 in zip(rings[1:], rings[2:]):
        for i in range(64):
            bm.faces.new((r0[i], r0[(i + 1) % 64], r1[(i + 1) % 64], r1[i]))
    xk.from_bmesh("Soil", bm, soil)

    # ---------------- bulb: onion-shaped, papery tunic with vertical striations, upper third above soil
    prof = [(0.0, 0.070)]
    for i in range(1, 21):           # body
        a = math.pi * i / 20
        prof.append((0.050 * math.sin(a) ** 0.85, 0.070 + 0.048 * (1 - math.cos(a)) * 0.62))
    prof = [p for p in prof if p[0] > 0.02 or p[1] < 0.09] + [(0.024, 0.142), (0.0175, 0.160), (0.0155, 0.176), (0.0, 0.178)]
    bulb = xk.lathe("Bulb", prof, tunic, segments=64)
    for v in bulb.data.vertices:
        r = math.hypot(v.co.x, v.co.y)
        if r > 1e-5:
            a = math.atan2(v.co.y, v.co.x)
            k = 1 + 0.012 * math.cos(a * 38) + 0.006 * math.cos(a * 11 + v.co.z * 90)
            v.co.x *= k; v.co.y *= k
    # dry papery tunic flakes peeling at the shoulder
    for i in range(5):
        a = rnd.uniform(0, 2 * math.pi); z0 = rnd.uniform(0.125, 0.14)
        c, s_ = math.cos(a), math.sin(a)
        def flake(s, w, a=a, z0=z0, c=c, s_=s_):
            r = 0.040 - 0.012 * s + 0.004 * s * s
            ang = a + w * 0.18 * (1 - 0.5 * s)
            return Vector((math.cos(ang) * (r + 0.003 * s), math.sin(ang) * (r + 0.003 * s), z0 + 0.025 * s))
        surface("Tunic_flake_%d" % i, 6, 4, flake, tunic, thick=0.0004, uv=False)

    # ---------------- scape: hollow, gently tapered tube, 45 cm tall above the bulb neck
    TOP = 0.58
    xk.lathe("Scape", [(0.0105, 0.165), (0.0105, 0.20), (0.0095, 0.40), (0.0085, TOP - 0.005), (0.0078, TOP),
                       (0.0068, TOP), (0.0074, TOP - 0.005), (0.0083, 0.40), (0.0092, 0.20), (0.0092, 0.165)],
             scape_m, segments=32, cap=False)
    U = Vector((0, 0, TOP))
    xk.prim("uv_sphere", "Umbel_node", scape_m, loc=U + Vector((0, 0, 0.002)), radius=0.0085, segments=24, ring_count=12,
            scale=(1, 1, 0.7))

    # spathe bracts: two papery bracts that split and hang down below the umbel
    for k, az in enumerate((0.3, 0.3 + math.pi)):
        ca, sa = math.cos(az), math.sin(az)
        def bract(s, w, ca=ca, sa=sa):
            r = 0.0085 + 0.010 * math.sin(s * math.pi * 0.7) + 0.002
            z = TOP + 0.004 - 0.060 * s
            ang = math.atan2(sa, ca) + w * 0.9 * (1 - s) ** 0.6
            return Vector((math.cos(ang) * r, math.sin(ang) * r, z))
        surface("Spathe_bract_%d" % k, 10, 6, bract, bract_m, thick=0.0005, uv=False)

    # ---------------- four flowers on pedicels
    for k in range(4):
        az = math.radians(45 + 90 * k + rnd.uniform(-8, 8))
        el = math.radians(rnd.uniform(5, 18))
        out = Vector((math.cos(az), math.sin(az), 0))
        D = Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))).normalized()
        # pedicel arcs up then out
        p0 = U + Vector((0, 0, 0.004)); p2 = U + out * 0.040 + Vector((0, 0, 0.022))
        p1 = U + out * 0.012 + Vector((0, 0, 0.024))
        xk.tube("Pedicel_%d" % k, [p0, p1, p2], 0.0032, scape_m, res=8, bevel_res=2)
        # inferior ovary (green, 3-lobed swelling) between pedicel and perianth
        ov = xk.prim("uv_sphere", "Ovary_%d" % k, ovary_m, loc=p2 + D * 0.008, radius=1.0, segments=18, ring_count=10,
                     scale=(0.0105, 0.0062, 0.0062))
        ov.rotation_mode = 'QUATERNION'; ov.rotation_quaternion = D.to_track_quat('X', 'Z')
        B = p2 + D * 0.016                   # base of the perianth tube
        up = Vector((0, 0, 1)); side = D.cross(up).normalized(); upp = side.cross(D).normalized()
        L = 0.115
        for t in range(6):
            outer = t % 2 == 0
            ang = math.radians(90 + 60 * t + rnd.uniform(-4, 4))          # t=0 = uppermost outer tepal
            R = (upp * math.sin(ang) + side * math.cos(ang)).normalized()
            T = D.cross(R).normalized()
            lenk = (1.0 if outer else 0.95) * (1.06 if t == 0 else (0.94 if t == 3 else 1.0)) * rnd.uniform(0.97, 1.03)
            hwmax = (0.041 if outer else 0.036) * (1.08 if t in (0, 1, 5) else 0.94)
            rin = 0.0 if outer else -0.0025
            def tep(s, w, R=R, T=T, lenk=lenk, hwmax=hwmax, rin=rin):
                ax = L * lenk * (0.92 * s - 0.10 * smooth(0.65, 1.0, s) ** 1.5)       # recurving tip
                rad = 0.0055 + 0.070 * lenk * s ** 2.0 + rin + 0.014 * smooth(0.65, 1.0, s)
                hw = hwmax * (0.16 + 0.84 * smooth(0.0, 0.5, s) ** 0.8) * (math.sqrt(max(0.0, 1 - ((s - 0.55) / 0.455) ** 2)) if s > 0.55 else 1.0)
                cup = -0.30 * hw * w * w * (0.4 + 0.6 * (1 - s))                     # edges curl inward (cupped)
                return B + D * ax + R * (rad + cup) + T * (w * hw)
            surface("Tepal_%d_%d" % (k, t), 18, 8, tep, tepal_m, thick=0.0007)
        # six stamens: declinate (lying along lower side) then curving up; style longer with 3-lobed stigma
        for j in range(6):
            sp = (j - 2.5) * 0.0035
            pts = [B + D * 0.004 - upp * 0.003 + side * sp * 0.3,
                   B + D * 0.045 - upp * 0.012 + side * sp,
                   B + D * 0.085 - upp * 0.008 + side * sp * 1.3,
                   B + D * 0.105 + upp * (0.010 + 0.6 * abs(sp)) + D * (0.004 * (j % 2)) + side * sp * 1.4]
            xk.tube("Filament_%d_%d" % (k, j), pts, 0.0007, fil_m, res=6, bevel_res=1)
            an = xk.prim("uv_sphere", "Anther_%d_%d" % (k, j), anther_m, loc=pts[-1] + upp * 0.0015, radius=1.0,
                         segments=10, ring_count=6, scale=(0.0045, 0.0013, 0.0013))
            an.rotation_mode = 'QUATERNION'; an.rotation_quaternion = side.to_track_quat('X', 'Z')
        sty = [B + D * 0.004, B + D * 0.055 - upp * 0.014, B + D * 0.105 - upp * 0.006, B + D * 0.128 + upp * 0.016]
        xk.tube("Style_%d" % k, sty, 0.0008, fil_m, res=6, bevel_res=1)
        tip = Vector(sty[-1])
        for j in range(3):
            a = 2 * math.pi * j / 3
            dvec = (upp * math.cos(a) + side * math.sin(a)) * 0.0045 + D * 0.002
            xk.tube("Stigma_%d_%d" % (k, j), [tip, tip + dvec * 0.5 + D * 0.0015, tip + dvec], 0.0007, stig_m, res=4, bevel_res=1)

    # ---------------- strap leaves: distichous (two opposite ranks), channelled, arching
    leaves = [(0.10, 0.36, 0.20, 1.0), (0.10 + math.pi, 0.32, 0.22, 0.95), (0.25, 0.26, 0.17, 0.85),
              (0.0 + math.pi, 0.22, 0.15, 0.8)]
    for n, (az, rise, reach, wk) in enumerate(leaves):
        out = Vector((math.cos(az), math.sin(az), 0)); sidev = Vector((-math.sin(az), math.cos(az), 0))
        base = Vector((0, 0, 0.165))
        P0 = base; P1 = base + Vector((0, 0, rise)) + out * 0.03; P2 = base + Vector((0, 0, rise * 0.82)) + out * reach
        def bez(s): return P0 * (1 - s) ** 2 + P1 * 2 * s * (1 - s) + P2 * s * s
        def leaf(s, w, out=out, sidev=sidev, wk=wk, bez=bez):
            c = bez(s); tng = (bez(min(1, s + 0.01)) - bez(max(0, s - 0.01))).normalized()
            nrm = tng.cross(sidev).normalized()
            hw = 0.018 * wk * (0.55 + 0.45 * smooth(0.0, 0.25, s)) * (1 - smooth(0.82, 1.0, s) ** 1.3 * 0.92)
            channel = 0.006 * (w * w) * (1 - 0.6 * s)
            return c + sidev * (w * hw) - nrm * channel + out * (0.008 * (1 - s) ** 4)
        surface("Leaf_%d" % n, 30, 6, leaf, leaf_m, thick=0.0012, uv=False)
