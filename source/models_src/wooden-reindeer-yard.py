"""Rustic birch-log yard reindeer.
Reference: common handmade / retail birch log reindeer (e.g. 'Dasher' wooden reindeer, B&Q 3pc log reindeer,
eHow 'how to make a birch wood reindeer'): a ~55 cm x 15 cm birch log body, four ~4-5 cm birch branch legs
set in drilled holes, an angled neck log, a smaller head log with a flat saw-cut muzzle, twig antlers
pushed into holes in the head, a twig tail. Overall ~1 m tall at the antler tips."""
import math, random, bmesh
import numpy as np
import xk
from mathutils import Vector

META = dict(name="Rustic Birch Log Yard Reindeer", category="Outdoor Decor",
            real_size="~1.0 m tall to antler tips, 72 cm long, body log 55 cm x 15 cm dia",
            description="Handmade-style reindeer of white birch logs: log body, branch legs, angled neck, saw-cut head, forked twig antlers and tail; end grain shows growth rings.",
            reference="Handmade birch log reindeer yard decorations (retail 'Dasher' log reindeer, B&Q log reindeer, eHow birch reindeer build guide)")


def birch_tex(seed=1, W=512, H=1024):
    rng = np.random.default_rng(seed)
    img = np.ones((H, W, 4), np.float32)
    base = np.array([0.80, 0.78, 0.72])
    img[..., :3] = base
    # gentle mottling (row-wise and column-wise low freq)
    lowv = np.interp(np.arange(H), np.linspace(0, H, 12), rng.uniform(-0.04, 0.03, 12))
    lowu = np.interp(np.arange(W), np.linspace(0, W, 9), rng.uniform(-0.03, 0.03, 9))
    img[..., :3] += (lowv[:, None] + lowu[None, :])[..., None]
    # pale tan peeled patches
    for _ in range(14):
        cy, cx = rng.integers(0, H), rng.integers(0, W)
        h, w = rng.integers(10, 40), rng.integers(40, 160)
        ys = np.arange(cy, cy + h) % H; xs = np.arange(cx, cx + w) % W
        img[np.ix_(ys, xs, [0, 1, 2])] = img[np.ix_(ys, xs, [0, 1, 2])] * 0.85 + np.array([0.68, 0.55, 0.40]) * 0.15
    # horizontal lenticels (dark dashes wrapping around the trunk)
    for _ in range(520):
        cy, cx = rng.integers(0, H), rng.integers(0, W)
        h, w = rng.integers(1, 4), rng.integers(12, 70)
        ys = np.arange(cy, cy + h) % H; xs = np.arange(cx, cx + w) % W
        c = rng.uniform(0.08, 0.3)
        img[np.ix_(ys, xs, [0, 1, 2])] = c
    # black branch-scar blotches (chevron-ish)
    for _ in range(9):
        cy, cx = rng.integers(0, H), rng.integers(0, W)
        for k in range(rng.integers(12, 26)):
            hw = max(2, int(30 - k * 1.1))
            ys = np.arange(cy + k, cy + k + 2) % H
            xs = np.arange(cx - hw - k, cx - hw - k + 2 * hw // 3) % W
            xs2 = np.arange(cx + hw // 3 + k, cx + hw + k) % W
            img[np.ix_(ys, xs, [0, 1, 2])] = 0.05; img[np.ix_(ys, xs2, [0, 1, 2])] = 0.05
            ys2 = np.arange(cy, cy + 6) % H
            xs3 = np.arange(cx - 4, cx + 4) % W
            img[np.ix_(ys2, xs3, [0, 1, 2])] = 0.04
    img[..., :3] = np.clip(img[..., :3], 0, 1)
    img[..., 3] = 1
    return img


def endgrain_tex(N=256, seed=2):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:N, 0:N]
    r = np.hypot(xx - N / 2 + 3, yy - N / 2 - 4) / (N / 2)
    a = np.arctan2(yy - N / 2, xx - N / 2)
    wob = r + 0.015 * np.sin(a * 3 + 1) + 0.01 * np.sin(a * 7)
    rings = 0.5 + 0.5 * np.cos(wob * 2 * math.pi * 14)
    img = np.ones((N, N, 4), np.float32)
    light = np.array([0.80, 0.66, 0.46]); dark = np.array([0.62, 0.45, 0.28])
    img[..., :3] = light * (1 - rings[..., None] * 0.6) + dark * rings[..., None] * 0.6
    # radial drying checks
    for _ in range(3):
        ang = rng.uniform(-math.pi, math.pi)
        m = (np.abs(((a - ang + math.pi) % (2 * math.pi)) - math.pi) < 0.02 * (1 - r)) & (r > 0.1) & (r < 0.8)
        img[m, :3] = 0.22
    pith = r < 0.04
    img[pith, :3] = np.array([0.45, 0.3, 0.17])
    # bark rim: thin inner bark brown then white birch bark
    img[(r > 0.86) & (r <= 0.93), :3] = np.array([0.42, 0.24, 0.12])
    img[r > 0.93, :3] = np.array([0.82, 0.8, 0.74])
    return img


def log(name, pts, radius, bark, grain, nseg=40, vlen=0.6, seed=0, wobble=0.04):
    """Sweep a log along pts; side gets bark UV (u around, v along), end caps get planar end-grain UV."""
    rnd = random.Random(seed)
    pts = [Vector(p) for p in pts]
    n = len(pts)
    tans = [(pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized() for i in range(n)]
    ref = Vector((0, 0, 1)) if abs(tans[0].z) < 0.9 else Vector((1, 0, 0))
    N = tans[0].cross(ref).normalized()
    ph = [rnd.uniform(0, 6.28) for _ in range(3)]
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new()
    rings = []; s = 0.0; sv = []
    for i in range(n):
        if i: s += (pts[i] - pts[i - 1]).length; N = (N - tans[i] * N.dot(tans[i])).normalized()
        sv.append(s)
        B = tans[i].cross(N).normalized()
        t = i / (n - 1)
        r0 = radius(t) if callable(radius) else radius
        ring = []
        for j in range(nseg):
            a = 2 * math.pi * j / nseg
            rr = r0 * (1 + wobble * math.sin(a * 2 + ph[0] + t * 3) + wobble * 0.5 * math.sin(a * 5 + ph[1]))
            ring.append(bm.verts.new(pts[i] + (N * math.cos(a) + B * math.sin(a)) * rr))
        rings.append(ring)
    uoff = rnd.random(); voff = rnd.random()
    for i in range(n - 1):
        for j in range(nseg):
            j2 = (j + 1) % nseg
            f = bm.faces.new((rings[i][j], rings[i][j2], rings[i + 1][j2], rings[i + 1][j]))
            f.material_index = 0
            uv = [(j / nseg + uoff, sv[i] / vlen + voff), ((j + 1) / nseg + uoff, sv[i] / vlen + voff),
                  ((j + 1) / nseg + uoff, sv[i + 1] / vlen + voff), (j / nseg + uoff, sv[i + 1] / vlen + voff)]
            for l, c in zip(f.loops, uv): l[uvl].uv = c
    for idx in (0, n - 1):
        ring = rings[idx] if idx else list(reversed(rings[idx]))
        f = bm.faces.new(ring); f.material_index = 1; f.smooth = False
        c = sum((v.co for v in rings[idx]), Vector()) / nseg
        r0 = max((v.co - c).length for v in rings[idx])
        N0 = (rings[idx][0].co - c).normalized(); B0 = tans[idx].cross(N0)
        for l in f.loops:
            d = l.vert.co - c
            l[uvl].uv = (0.5 + 0.5 * d.dot(N0) / r0, 0.5 + 0.5 * d.dot(B0) / r0)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, None, True)
    o.data.materials.append(bark); o.data.materials.append(grain)
    for p in o.data.polygons:
        if p.material_index == 1: p.use_smooth = False
    return o


def twig(name, pts, r0, r1, m):
    """Tapered branch twig (simple sweep, closed tip)."""
    pts = [Vector(p) for p in pts]
    o = log(name, pts, lambda t: r0 + (r1 - r0) * t, m, m, nseg=10, wobble=0.06)
    return o


def build():
    random.seed(3)
    bark = xk.image_mat("Birch bark", birch_tex(1), rough=0.7)
    bark2 = xk.image_mat("Birch bark B", birch_tex(5), rough=0.7)
    grain = xk.image_mat("Birch end grain", endgrain_tex(), rough=0.8)
    twig_m = xk.mat("Twig bark", (0.075, 0.05, 0.035), rough=0.8)

    # ---- body log: 55 cm, dia ~15 cm, its axis slightly bowed (real log)
    bx0, bx1, bz = -0.29, 0.26, 0.50
    body_pts = [(bx0 + (bx1 - bx0) * t, 0.004 * math.sin(t * 3), bz + 0.008 * math.sin(math.pi * t)) for t in [i / 16 for i in range(17)]]
    log("Body log", body_pts, lambda t: 0.076 - 0.006 * t, bark, grain, nseg=48, seed=1)

    # ---- legs: 4.5 cm birch branches in drilled holes, slight splay, flat saw-cut feet on the ground
    for k, (lx, ly) in enumerate(((0.17, 0.045), (0.17, -0.045), (-0.2, 0.045), (-0.2, -0.045))):
        top = Vector((lx, ly * 0.6, bz - 0.02))
        foot = Vector((lx + (0.03 if lx > 0 else -0.03), ly * 1.9, 0.0))
        pts = [top.lerp(foot, t) for t in (0, 0.3, 0.6, 0.9)]
        pts[1] += Vector((random.uniform(-0.006, 0.006), random.uniform(-0.004, 0.004), 0))
        pts[2] += Vector((random.uniform(-0.006, 0.006), random.uniform(-0.004, 0.004), 0))
        pts.append(foot + Vector((0, 0, 0.012))); pts.append(foot)   # last segment vertical -> flat foot cut
        log(f"Leg {k}", pts, 0.023, bark2, grain, nseg=24, vlen=0.4, seed=10 + k)

    # ---- neck: 10 cm log, rises forward at ~55 deg from the front top of the body
    n0 = Vector((0.20, 0, bz + 0.03)); n1 = Vector((0.33, 0, bz + 0.25))
    log("Neck log", [n0.lerp(n1, t) for t in (0, 0.33, 0.66, 1)], 0.05, bark2, grain, nseg=36, seed=20)

    # ---- head: 9 cm log, near-horizontal, flat saw-cut muzzle facing forward-down
    h0 = Vector((0.27, 0, bz + 0.29)); h1 = Vector((0.47, 0, bz + 0.25))
    log("Head log", [h0.lerp(h1, t) for t in (0, 0.33, 0.66, 1)], lambda t: 0.046 - 0.006 * t, bark, grain, nseg=36, seed=30)
    # wooden dowel nose plug (common detail: a short darker branch slice) -- natural, not a red nose
    hd = (h1 - h0).normalized()
    xk.prim("cylinder", "Nose plug", twig_m, loc=h1 + hd * 0.004, radius=0.012, depth=0.01, vertices=16,
            rot=hd.to_track_quat('Z', 'Y').to_euler())

    # ---- ears: thin saw-cut birch slices (rounds) set into slots
    for side in (-1, 1):
        e = xk.prim("cylinder", f"Ear {side}", twig_m, loc=(0.29, side * 0.05, bz + 0.33), radius=0.022, depth=0.008, vertices=20)
        e.rotation_euler = (math.radians(70) * side, math.radians(-20), 0)
        e.scale = (1.0, 0.65, 1.0)

    # ---- antlers: forked twigs pushed into holes on top of the head
    for side in (-1, 1):
        b = Vector((0.31, side * 0.022, bz + 0.325))
        K = 0.72
        main = [b, b + Vector((-0.02, side * 0.04, 0.08)) * K, b + Vector((-0.05, side * 0.08, 0.16)) * K,
                b + Vector((-0.06, side * 0.13, 0.24)) * K, b + Vector((-0.04, side * 0.17, 0.30)) * K]
        twig(f"Antler {side}", main, 0.011, 0.0035, twig_m)
        # forward tine
        f0 = main[1].lerp(main[2], 0.5)
        twig(f"Antler tine A {side}", [f0, f0 + Vector((0.03, side * 0.015, 0.035)), f0 + Vector((0.045, side * 0.02, 0.08))], 0.007, 0.003, twig_m)
        # rear tine
        f1 = main[2].lerp(main[3], 0.6)
        twig(f"Antler tine B {side}", [f1, f1 + Vector((-0.035, side * 0.015, 0.03)), f1 + Vector((-0.065, side * 0.015, 0.045))], 0.006, 0.0025, twig_m)
        f2 = main[3]
        twig(f"Antler tine C {side}", [f2, f2 + Vector((0.02, side * 0.02, 0.035)), f2 + Vector((0.03, side * 0.03, 0.065))], 0.005, 0.0022, twig_m)

    # ---- tail: short twig up and back
    t0 = Vector((bx0 + 0.01, 0, bz + 0.04))
    twig("Tail", [t0, t0 + Vector((-0.04, 0, 0.03)), t0 + Vector((-0.07, 0, 0.07))], 0.010, 0.004, twig_m)
