"""Pillar candle trio: three 3" ivory pillars (4", 6", 8") on a round walnut tray with fir sprigs and berries.
Each candle has burned down into a tunnel: an irregular raised wax wall, a glossy liquid melt pool,
a curled charred wick with glowing tip and a layered flame."""
import math, random, bmesh
import numpy as np
import bpy
import xk
from mathutils import Vector, Matrix

META = dict(name="Pillar Candle Trio", category="Candles & Lights",
            real_size="Candles 76 mm dia x 102/152/203 mm (3x4, 3x6, 3x8 in); tray 340 mm dia",
            description="Three ivory unscented pillar candles of stepped heights, each burned in with a melt pool, raised wax rim, side drips, curled wick and flame, grouped on a turned walnut tray with Fraser-fir sprigs and red hypericum berries.",
            reference="Standard 3-inch-diameter paraffin pillar candles (3x4, 3x6, 3x8 in) as sold for centrepieces; round wooden serving tray; Fraser fir clippings")

def planar_uv(o, s=0.34):
    me = o.data
    uvl = me.uv_layers.new(name="UV")
    for poly in me.polygons:
        for li in poly.loop_indices:
            v = me.vertices[me.loops[li].vertex_index].co
            uvl.data[li].uv = (v.x / s + 0.5, v.y / s + 0.5 + v.z * 0.6)

def wood_tex(n=512):
    rng = np.random.default_rng(3)
    y = np.linspace(0, 1, n)[:, None]; x = np.linspace(0, 1, n)[None, :]
    warp = 0.02 * np.sin(x * 9 + 1.3) + 0.012 * np.sin(x * 23)
    ring = np.sin((y + warp) * 140 + 3 * np.sin(y * 7)) * 0.5 + 0.5
    fine = rng.random((n, 1)) * 0.5 + rng.random((n, n)) * 0.08
    t = 0.65 * ring ** 3 + 0.35 * fine
    base = np.array([0.26, 0.14, 0.075]); dark = np.array([0.12, 0.06, 0.03])
    col = base[None, None] * (1 - t[..., None]) + dark[None, None] * t[..., None]
    rgba = np.ones((n, n, 4), np.float32); rgba[..., :3] = col
    return rgba

def needles_bm(bm, base, d, side, L=0.017, w=0.0014, th=0.0006):
    """tapered diamond-section needle: 4 base verts + tip."""
    d = d.normalized(); side = (side - d * side.dot(d)).normalized(); up = d.cross(side)
    vs = [bm.verts.new(base + side * w / 2), bm.verts.new(base + up * th / 2),
          bm.verts.new(base - side * w / 2), bm.verts.new(base - up * th / 2)]
    tip = bm.verts.new(base + d * L)
    for i in range(4): bm.faces.new((vs[i], vs[(i + 1) % 4], tip))
    bm.faces.new(list(reversed(vs)))

def sprig(name, start, direction, length, mstem, mneedle, rng):
    bm = bmesh.new()
    d0 = Vector(direction).normalized()
    pts = []
    n = 24
    for i in range(n + 1):
        t = i / n
        bend = Vector((-d0.y, d0.x, 0)) * math.sin(t * 2.2) * 0.02 * rng.uniform(-1, 1)
        pts.append(Vector(start) + d0 * length * t + bend + Vector((0, 0, 0.004 * math.sin(t * math.pi))))
    stems = [(pts, 0.0016)]
    # side branchlets
    for k in range(1, 5):
        i = int(n * k / 5.5)
        p = pts[i]; tang = (pts[i + 1] - pts[i]).normalized()
        sgn = 1 if k % 2 else -1
        sd = (tang + Vector((-tang.y, tang.x, 0)) * sgn * 0.9).normalized()
        L2 = length * rng.uniform(0.3, 0.42) * (1 - k / 7)
        sp = [p + sd * L2 * j / 8 + Vector((0, 0, 0.002 * j / 8)) for j in range(9)]
        stems.append((sp, 0.0009))
    for sp, r in stems:
        for i in range(len(sp) - 1):
            tang = (sp[i + 1] - sp[i]).normalized()
            seg = (sp[i + 1] - sp[i]).length
            m = max(1, int(seg / 0.0024))
            for j in range(m):
                p = sp[i].lerp(sp[i + 1], j / m)
                side = Vector((-tang.y, tang.x, 0)).normalized()
                for sg in (1, -1):
                    # fir: needles in two flattened ranks, angled forward and slightly up
                    dd = (side * sg * 0.85 + tang * 0.45 + Vector((0, 0, rng.uniform(0.05, 0.35)))).normalized()
                    needles_bm(bm, p, dd, tang, L=rng.uniform(0.014, 0.02))
                if rng.random() < 0.6:   # upper rank, shorter
                    dd = (tang * 0.6 + Vector((0, 0, 0.9)) + side * rng.uniform(-0.4, 0.4)).normalized()
                    needles_bm(bm, p, dd, side, L=rng.uniform(0.010, 0.014))
    o = xk.from_bmesh(name + "_needles", bm, mneedle, smooth=False)
    for k, (sp, r) in enumerate(stems):
        xk.tube(f"{name}_stem{k}", [tuple(p) for p in sp], r, mstem, res=4, bevel_res=1)
    return o

def flame(name, x, y, z, mcore, mouter, mblue):
    prof = [(0, 0)]
    H = 0.026; R = 0.0048
    for i in range(1, 25):
        t = i / 24
        r = R * math.sin(math.pi * min(1, t * 1.6) ** 0.7 * 0.5 + 0.0) if t < 0.32 else R * (1 - (t - 0.32) / 0.68) ** 1.3
        prof.append((max(r, 0.0002), t * H))
    prof.append((0, H * 1.02))
    o = xk.lathe(name, prof, mouter, segments=24); o.location = (x, y, z)
    c = xk.lathe(name + "_core", [(0, 0.002), (0.0025, 0.005), (0.0022, 0.011), (0.0008, 0.017), (0, 0.019)], mcore, segments=16)
    c.location = (x, y, z)
    b = xk.lathe(name + "_blue", [(0, -0.0005), (0.0034, 0.0015), (0.0033, 0.004), (0, 0.0045)], mblue, segments=16)
    b.location = (x, y, z)

def candle(name, x, y, H, R, wax, pool, wick, ember, fl, rng):
    # burned-in top: irregular wall rising above the pool, sloping inner wall
    prof = [(0, 0), (R - 0.0025, 0), (R - 0.0004, 0.0008), (R, 0.0025)]
    for z in np.linspace(0.006, H - 0.006, 12): prof.append((R, z))
    prof += [(R - 0.0003, H - 0.0018), (R - 0.0016, H), (R - 0.0033, H - 0.0008), (R - 0.0065, H - 0.0045),
             (R - 0.012, H - 0.0085), (R * 0.45, H - 0.0105), (0, H - 0.011)]
    o = xk.lathe(name, prof, wax, segments=96)
    ph = rng.uniform(0, 6)
    for v in o.data.vertices:
        if v.co.z > H - 0.012 and math.hypot(v.co.x, v.co.y) > R - 0.007:
            a = math.atan2(v.co.y, v.co.x)
            dz = 0.0035 * (0.5 + 0.5 * math.sin(a * 3 + ph)) + 0.0012 * math.sin(a * 7 + ph * 2)
            v.co.z -= dz * (v.co.z - (H - 0.012)) / 0.012
    # subtle surface undulation from pouring
    for v in o.data.vertices:
        if 0.004 < v.co.z < H - 0.012:
            k = 1 + 0.0035 * math.sin(v.co.z * 260 + ph)
            v.co.x *= k; v.co.y *= k
    o.location = (x, y, 0.012)
    # liquid melt pool surface (thin disc, glossy translucent wax)
    pr = R - 0.0095
    p = xk.lathe(name + "_pool", [(0, 0), (pr, 0), (pr + 0.0012, 0.0012), (0, 0.0012)], pool, segments=64)
    p.location = (x, y, 0.012 + H - 0.0108)
    zp = 0.012 + H - 0.0096
    # drips running down the outside from the lowest notch of the rim
    for k in range(rng.integers(1, 3)):
        a = ph + math.pi * 0.5 + k * 1.9 + rng.uniform(-0.3, 0.3)
        ca, sa = math.cos(a), math.sin(a)
        L = rng.uniform(0.012, 0.035)
        pts = []
        for j in range(8):
            t = j / 7
            rr = R + 0.0006 + 0.0007 * math.sin(t * math.pi)
            pts.append((x + ca * rr, y + sa * rr, 0.012 + H - 0.003 - L * t))
        xk.tube(f"{name}_drip{k}", pts, 0.0016, wax, res=6, bevel_res=3)
        xk.prim("uv_sphere", f"{name}_dripend{k}", wax, loc=(x + ca * (R + 0.0009), y + sa * (R + 0.0009), 0.012 + H - 0.003 - L),
                radius=0.0021, segments=12, ring_count=8, scale=(1, 1, 1.4))
    # curled, charred wick (cotton braid, ~10 mm exposed) with glowing tip
    wp = [(x, y, zp - 0.002), (x, y, zp + 0.004), (x + 0.0009, y, zp + 0.008), (x + 0.0022, y + 0.0004, zp + 0.0105)]
    xk.tube(name + "_wick", wp, 0.0007, wick, res=6, bevel_res=2)
    xk.prim("uv_sphere", name + "_ember", ember, loc=(x + 0.0024, y + 0.0004, zp + 0.0108), radius=0.00085, segments=10, ring_count=6)
    return zp

def build():
    rng = np.random.default_rng(7)
    random.seed(7)
    wax = xk.mat("Ivory paraffin", (0.84, 0.74, 0.55), rough=0.42, sss=0.35)
    pool = xk.mat("Melted wax", (0.80, 0.70, 0.48), rough=0.04, coat=0.6, trans=0.25)
    wick = xk.mat("Charred wick", (0.025, 0.02, 0.018), rough=0.8)
    ember = xk.mat("Wick ember", (1, 0.3, 0.05), rough=0.5, emit=(1.0, 0.32, 0.05), emit_strength=6)
    mcore = xk.mat("Flame core", (1, 0.9, 0.6), rough=0.5, emit=(1.0, 0.85, 0.55), emit_strength=18)
    mout = xk.mat("Flame", (1, 0.55, 0.15), rough=0.5, emit=(1.0, 0.55, 0.15), emit_strength=9, alpha=0.75)
    mblue = xk.mat("Flame base", (0.2, 0.35, 1.0), rough=0.5, emit=(0.25, 0.4, 1.0), emit_strength=3, alpha=0.5)
    wood = xk.image_mat("Walnut tray", wood_tex(), rough=0.35, coat=0.4)
    needle = xk.mat("Fir needles", (0.05, 0.17, 0.07), rough=0.5)
    stem = xk.mat("Fir twig", (0.16, 0.10, 0.05), rough=0.8)
    berry = xk.mat("Hypericum berry", (0.55, 0.03, 0.03), rough=0.18, coat=0.8)

    # round walnut tray, 340 mm, 12 mm base, 35 mm rim
    TR, th, h = 0.17, 0.012, 0.035
    tray = xk.lathe("Tray", [(0, 0), (TR - 0.004, 0), (TR, 0.004), (TR, h - 0.004), (TR - 0.003, h),
                             (TR - th + 0.003, h), (TR - th, h - 0.004), (TR - th, th + 0.004), (TR - th - 0.004, th),
                             (0, th)], wood, segments=96)
    planar_uv(tray)
    # three feet-free pillars in a triangle
    R = 0.038
    specs = [(0.0, 0.050, 0.203), (-0.045, -0.028, 0.152), (0.047, -0.026, 0.102)]
    for i, (x, y, H) in enumerate(specs):
        zp = candle(f"Pillar{i}", x, y, H, R, wax, pool, wick, ember, None, rng)
        flame(f"Flame{i}", x + 0.0022, y + 0.0004, zp + 0.0095, mcore, mout, mblue)
    # fir sprigs lying around the candles
    zs = th + 0.004
    for k in range(9):
        a = 2 * math.pi * k / 9 + 0.35
        st = Vector((math.cos(a) * 0.056, math.sin(a) * 0.056, zs))
        dirv = Vector((math.cos(a + 1.0), math.sin(a + 1.0), 0))
        sprig(f"Sprig{k}", st, dirv, rng.uniform(0.095, 0.108), stem, needle, rng)
    # hypericum berry clusters on short stalks
    for k in range(4):
        a = 2 * math.pi * k / 4 + 0.9
        cx, cy = math.cos(a) * 0.118, math.sin(a) * 0.118
        for j in range(5):
            b = j * 2.4
            bx, by = cx + math.cos(b) * 0.009 * (j > 0), cy + math.sin(b) * 0.009 * (j > 0)
            xk.prim("uv_sphere", f"Berry{k}_{j}", berry, loc=(bx, by, zs + 0.012), radius=0.0055,
                    segments=16, ring_count=10, scale=(1, 1, 1.12))
            # dark star-shaped calyx tip
            xk.prim("cone", f"Calyx{k}_{j}", stem, loc=(bx, by, zs + 0.0185), radius1=0.0016, depth=0.0016, vertices=5)
            xk.tube(f"Stalk{k}_{j}", [(bx, by, zs + 0.006), (cx, cy, zs + 0.002), (cx * 0.92, cy * 0.92, zs + 0.0015)], 0.0006, stem, res=4, bevel_res=1)
