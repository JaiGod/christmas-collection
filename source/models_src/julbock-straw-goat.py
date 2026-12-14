"""Scandinavian julbock (Yule goat), tabletop size.
Construction: bundles of whole wheat/rye straw (hollow stalks ~4 mm) — one long body bundle, four leg bundles,
a neck bundle, head bundle, two long horn bundles curving back over the neck and a short tail tuft — each
squeezed tight and bound with red ribbon wraps; a red bow at the neck."""
import math, bmesh
import numpy as np
from mathutils import Vector
import xk

META = dict(name="Julbock Straw Goat", category="Scandinavian Decor", real_size="31 cm tall x 33 cm long x 11 cm wide",
            description="Traditional Swedish Yule goat made of bundled straw stalks, pinched and bound with red ribbon "
                        "wraps, with swept-back horns and a red neck bow.",
            reference="Classic 30 cm tabletop straw julbok (Gävle-goat style) sold in Scandinavian gift shops")

RNG = np.random.default_rng(7)


def _bez(ctrl, n):
    """Catmull-Rom through control points -> n samples."""
    P = [Vector(p) for p in ctrl]
    P = [P[0] * 2 - P[1]] + P + [P[-1] * 2 - P[-2]]
    out = []
    segs = len(P) - 3
    for i in range(n):
        t = i / (n - 1) * segs; k = min(int(t), segs - 1); u = t - k
        p0, p1, p2, p3 = P[k:k + 4]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u +
                          (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3))
    return out


def _frames(pts):
    T = [(pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized() for i in range(len(pts))]
    up = Vector((0, 0, 1)) if abs(T[0].z) < 0.9 else Vector((1, 0, 0))
    N = []; n = (up - T[0] * up.dot(T[0])).normalized()
    for t in T:
        n = (n - t * n.dot(t)).normalized(); N.append(n)
    B = [t.cross(n) for t, n in zip(T, N)]
    return T, N, B


def bundle(bm, ctrl, R, binds, nstraw=34, n=40, sides=5, sr=0.0021, flare=1.25):
    """Straws packed in a bundle along a path; radius pinched to 0.6 at bind params (0..1). Returns ring data."""
    pts = _bez(ctrl, n); T, N, B = _frames(pts)
    def rad(t):
        s = 1.0
        for b in binds:
            s = min(s, 1 - 0.42 * math.exp(-((t - b) / 0.05) ** 2))
        s *= 1 + (flare - 1) * max(0, (t - 0.9) / 0.1) + (flare - 1) * 0.5 * max(0, (0.1 - t) / 0.1)
        return s
    # straw positions: sunflower packing in the unit disc
    ga = math.pi * (3 - math.sqrt(5))
    straws = []
    for k in range(nstraw):
        r = math.sqrt((k + 0.5) / nstraw) * (1 - sr / R)
        a = k * ga
        straws.append((r, a, RNG.uniform(-0.03, 0.03), RNG.integers(0, 3), RNG.uniform(0, 0.04)))
    faces_by_mat = []
    for (r, a, jit, mi, endcut) in straws:
        ring_prev = None
        t0, t1 = endcut * 0.5, 1 - endcut
        for i in range(n):
            t = i / (n - 1)
            tt = t0 + (t1 - t0) * t
            idx = tt * (n - 1); k = min(int(idx), n - 2); u = idx - k
            p = pts[k].lerp(pts[k + 1], u); nn = N[k].lerp(N[k + 1], u).normalized(); bb = B[k].lerp(B[k + 1], u).normalized()
            tg = T[k].lerp(T[k + 1], u).normalized()
            rr = R * rad(tt) * r
            aa = a + jit * math.sin(tt * 9)
            c = p + nn * (rr * math.cos(aa)) + bb * (rr * math.sin(aa))
            ring = []
            for s in range(sides):
                q = 2 * math.pi * s / sides
                ring.append(bm.verts.new(c + nn * (sr * math.cos(q)) + bb * (sr * math.sin(q))))
            if ring_prev:
                for s in range(sides):
                    f = bm.faces.new((ring_prev[s], ring_prev[(s + 1) % sides], ring[(s + 1) % sides], ring[s]))
                    f.material_index = mi
            else:
                f = bm.faces.new(list(reversed(ring))); f.material_index = mi
            ring_prev = ring
        f = bm.faces.new(ring_prev); f.material_index = mi
    return pts, T, N, B, rad


def binding(bm, pts, T, N, B, rad, R, t, width=0.009, th=0.0006, segs=28):
    """Red ribbon wrap: flat band of rectangular section hugging the pinched bundle."""
    idx = t * (len(pts) - 1); k = min(int(idx), len(pts) - 2); u = idx - k
    p = pts[k].lerp(pts[k + 1], u); tg = T[k].lerp(T[k + 1], u).normalized()
    nn = N[k].lerp(N[k + 1], u).normalized(); bb = tg.cross(nn)
    r0 = R * rad(t) + 0.0004
    rings = []
    for (dr, dz) in ((0, -width / 2), (th, -width / 2), (th, width / 2), (0, width / 2)):
        ring = []
        for s in range(segs):
            q = 2 * math.pi * s / segs
            rr = r0 + dr + 0.0008 * (abs(dz) / (width / 2))
            ring.append(bm.verts.new(p + tg * dz + nn * (rr * math.cos(q)) + bb * (rr * math.sin(q))))
        rings.append(ring)
    for a, b in zip(rings, rings[1:] + rings[:1]):
        for s in range(segs):
            bm.faces.new((a[s], a[(s + 1) % segs], b[(s + 1) % segs], b[s]))


def build():
    cm = 0.01
    straw_m = [xk.mat("Straw gold", (0.52, 0.33, 0.1), rough=0.45, sheen=0.08),
               xk.mat("Straw pale", (0.62, 0.43, 0.16), rough=0.42, sheen=0.08),
               xk.mat("Straw tan", (0.42, 0.25, 0.07), rough=0.5, sheen=0.08)]
    ribbon = xk.mat("Red satin ribbon", (0.42, 0.004, 0.008), rough=0.35, sheen=0.1)
    sb = bmesh.new(); rb = bmesh.new()

    def part(ctrl, R, binds, **kw):
        c = [tuple(v * cm for v in p) for p in ctrl]
        pts, T, N, B, rad = bundle(sb, c, R * cm, binds, **kw)
        for b in binds:
            binding(rb, pts, T, N, B, rad, R * cm, b)

    # body: horizontal bundle, slightly arched back
    part([(-11, 0, 15.5), (-4, 0, 16.6), (4, 0, 16.6), (10, 0, 16.0)], 3.0, [0.1, 0.5, 0.9], nstraw=70, n=36)
    # legs: splayed bundles, top end tucked inside the body
    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        x = 6.0 * sx if sx > 0 else -7.5
        part([(x, sy * 1.6, 16.0), (x + 0.6 * sx, sy * 3.2, 8), (x + 1.2 * sx, sy * 4.4, 0.25)], 1.25, [0.32, 0.92],
             nstraw=22, n=26, flare=1.35)
    # neck: from chest up and forward
    part([(7.5, 0, 15.0), (10.5, 0, 19.5), (12.3, 0, 23.8)], 2.0, [0.25, 0.85], nstraw=40, n=28)
    # head: points forward and down, muzzle flared (straw ends)
    part([(10.8, 0, 25.0), (14.0, 0, 23.6), (17.5, 0, 21.4)], 1.45, [0.2, 0.62], nstraw=30, n=24, flare=1.45)
    # horns: long bundles sweeping back over the neck, tips curling out
    for sy in (1, -1):
        part([(11.5, sy * 0.9, 24.8), (11.0, sy * 1.6, 29.0), (7.5, sy * 2.6, 30.3), (5.0, sy * 3.6, 28.0)],
             0.85, [0.08, 0.45], nstraw=16, n=30, flare=1.0)
    # tail: short upturned tuft
    part([(-9.5, 0, 16.0), (-12.0, 0, 18.0), (-13.4, 0, 20.4)], 1.0, [0.2], nstraw=16, n=16, flare=1.6)

    xs = xk.from_bmesh("Straw", sb, None, smooth=True)
    for m in straw_m: xs.data.materials.append(m)
    xk.from_bmesh("RibbonWraps", rb, ribbon, smooth=True)

    # neck bow: two loops and two tails of flat ribbon (solidified strips)
    def strip(name, path_pts, width=0.012, up=Vector((0, 1, 0))):
        bm = bmesh.new(); prev = None
        P = _bez(path_pts, 24)
        for i, p in enumerate(P):
            tg = (P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]).normalized()
            side = up.cross(tg).normalized() if abs(up.dot(tg)) < 0.95 else Vector((1, 0, 0))
            w = side * (width / 2)
            pair = (bm.verts.new(p - w), bm.verts.new(p + w))
            if prev: bm.faces.new((prev[0], prev[1], pair[1], pair[0]))
            prev = pair
        o = xk.from_bmesh(name, bm, ribbon); xk.solidify(o, 0.0006); return o
    k = (12.2 * cm, 0, 21.0 * cm)  # knot on the front of the neck, just below the upper wrap
    kx, ky, kz = k
    fwd = 2.3 * cm  # bow sits on the front (chest-facing) side of the neck
    c = Vector((kx + fwd * 0.6, ky, kz))
    for sy in (1, -1):
        strip("BowLoop", [c, c + Vector((0.6 * cm, sy * 2.2 * cm, 1.4 * cm)), c + Vector((1.0 * cm, sy * 3.6 * cm, 0.0)),
                          c + Vector((0.6 * cm, sy * 2.0 * cm, -1.1 * cm)), c], up=Vector((1, 0, 0)))
        strip("BowTail", [c, c + Vector((0.5 * cm, sy * 1.2 * cm, -2.0 * cm)), c + Vector((0.4 * cm, sy * 2.2 * cm, -5.0 * cm))],
              up=Vector((1, 0, 0)))
    xk.prim("uv_sphere", "BowKnot", ribbon, loc=tuple(c + Vector((0.15 * cm, 0, 0))), radius=0.75 * cm,
            segments=16, ring_count=10, scale=(0.7, 1.0, 1.0))
    # centre the whole goat on X/Y
    import bpy
    xs_all = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    mn = min((o.matrix_world @ Vector(b)).x for o in xs_all for b in o.bound_box)
    mx = max((o.matrix_world @ Vector(b)).x for o in xs_all for b in o.bound_box)
    for o in xs_all: o.location.x -= (mn + mx) / 2
