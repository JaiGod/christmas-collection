"""Cut-glass punch bowl on a pedestal foot with diamond-cut facets, a silver ladle, red cranberry punch with
floating cranberries and orange wheels, and eight matching cut-glass cups hanging from wire rim hooks.
Proportions follow vintage pressed/cut-glass punch sets (e.g. Wexford-style): ~32 cm bowl, ~7-8 cm cups on rim hooks."""
import math, bmesh, bpy
import numpy as np
import xk

META = dict(name="Crystal Punch Bowl", category="Table & Dining",
            real_size="320 mm bowl diameter x 185 mm tall (about 51 cm across with cups hung); cups 73 mm x 65 mm",
            description="Footed cut-glass punch bowl with diamond facets, filled with red cranberry punch, floating cranberries "
                        "and orange wheels, a silver ladle resting over the rim, and eight faceted punch cups hanging from wire rim hooks.",
            reference="Vintage pressed/cut-glass punch bowl sets (Anchor Hocking Wexford-style): 12-14 in bowl, 6 oz cups hung on clip-on rim hooks")

def facet(o, nprof, outer_idx, zr, n_around, cell_h, depth):
    """Diamond-cut facets: push outer-wall vertices inward with a diamond (|u+v|,|u-v|) pattern."""
    vs = o.data.vertices
    seg = None
    # lathe vertex order: ring by ring; rings with r==0 have one vertex
    return vs

def lathe_cut(name, prof, m, segments, outer_range, zr, n_around, cell_h, depth):
    o = xk.lathe(name, prof, m, segments=segments)
    vi = 0
    for k, (r, z) in enumerate(prof):
        cnt = 1 if r <= 1e-6 else segments
        if r > 1e-6 and outer_range[0] <= k <= outer_range[1] and zr[0] <= z <= zr[1]:
            for i in range(cnt):
                v = o.data.vertices[vi + i]
                a = math.atan2(v.co.y, v.co.x)
                u = a / (2 * math.pi) * n_around
                w = (z - zr[0]) / cell_h
                d1 = abs((u + w) % 1.0 - 0.5); d2 = abs((u - w) % 1.0 - 0.5)
                f = 1.0 - 2 * min(d1, d2)  # 0 at cut groove lines, 1 at diamond centres
                edge = min(1.0, (z - zr[0]) / 0.006, (zr[1] - z) / 0.006)
                s = 1.0 - depth * (1.0 - f) * edge / r
                v.co.x *= s; v.co.y *= s
        vi += cnt
    for p in o.data.polygons: p.use_smooth = False
    return o

def dense(pts, step):
    out = [pts[0]]
    for (r0, z0), (r1, z1) in zip(pts, pts[1:]):
        n = max(1, int(math.hypot(r1 - r0, z1 - z0) / step))
        for i in range(1, n + 1):
            t = i / n; out.append((r0 + (r1 - r0) * t, z0 + (z1 - z0) * t))
    return out

def orange_tex(N=256):
    y, x = np.mgrid[0:N, 0:N] / (N - 1) * 2 - 1
    r = np.hypot(x, y); a = np.arctan2(y, x)
    img = np.zeros((N, N, 4), np.float32); img[..., 3] = 1
    rng = np.random.default_rng(3)
    flesh = np.array([0.9, 0.45, 0.07]); pith = np.array([0.93, 0.83, 0.62]); rind = np.array([0.88, 0.36, 0.02])
    wob = 0.02 * np.sin(a * 3 + 1) + 0.01 * np.sin(a * 7)
    seg = np.abs((((a + wob * 3) / (2 * np.pi) * 11) % 1.0) - 0.5)  # segment membranes
    noise = rng.random((N, N)) * 0.12
    vesicle = 0.82 + 0.12 * np.sin(r * 70 + np.sin(a * 55) * 3) + noise
    c = flesh[None, None, :] * vesicle[..., None]
    c = np.where((seg > 0.485)[..., None] & (r > 0.07)[..., None], pith, c)
    c = np.where((r < 0.07 + wob)[..., None], pith * 0.95, c)
    c = np.where((r > 0.88 + wob)[..., None], pith, c)
    c = np.where((r > 0.95 + wob * 0.5)[..., None], rind, c)
    img[..., :3] = c
    return img

def build():
    glass = xk.mat("Cut glass", (0.97, 0.99, 0.98), rough=0.02, trans=1.0, ior=1.52)
    punch = xk.mat("Cranberry punch", (0.55, 0.02, 0.05), rough=0.02, trans=0.9, ior=1.34)
    silver = xk.mat("Silver plate", (0.93, 0.93, 0.92), rough=0.14, metal=1.0)
    wire = xk.mat("Hook wire", (0.9, 0.9, 0.9), rough=0.25, metal=1.0)
    cran = xk.mat("Cranberry", (0.45, 0.01, 0.025), rough=0.18, coat=0.7)
    orange = xk.image_mat("Orange wheel", orange_tex(), rough=0.35, coat=0.3)

    # ---------------- bowl (single blown/cut piece with pedestal foot)
    outer = dense([(0.0, 0.0), (0.074, 0.0), (0.077, 0.004), (0.072, 0.012), (0.05, 0.02), (0.038, 0.032),
                   (0.045, 0.046), (0.075, 0.056), (0.11, 0.075), (0.138, 0.105), (0.153, 0.14), (0.159, 0.17),
                   (0.160, 0.182)], 0.0035)
    lip = [(0.1575, 0.1855), (0.1545, 0.182)]
    inner = [(0.1535, 0.17), (0.1525, 0.14), (0.1375, 0.108), (0.11, 0.08), (0.075, 0.062), (0.04, 0.054), (0.0, 0.052)]
    prof = outer + lip + inner
    n_out = len(outer) - 1
    lathe_cut("Punch bowl", prof, glass, 216, (6, n_out - 3), (0.048, 0.168), 24, 0.03, 0.0032)
    # star cut under the foot is hidden; add fluted foot rim by faceting foot ring too (cheap)
    # ---------------- punch volume
    def rin(z):
        pts = inner[::-1]
        for (r0, z0), (r1, z1) in zip(pts, pts[1:]):
            if z0 <= z <= z1: return r0 + (r1 - r0) * (z - z0) / (z1 - z0)
        return pts[-1][0]
    zl = 0.142
    pp = [(0, 0.0525)] + [(rin(z) - 0.0004, z) for z in np.linspace(0.0545, zl, 14)] + [(0, zl)]
    xk.lathe("Punch", pp, punch, segments=144)
    # ---------------- floating fruit
    rng = np.random.default_rng(7)
    sl = xk.prim("cylinder", "Orange wheel", orange, vertices=48, radius=0.032, depth=0.006)
    me = sl.data; uv = me.uv_layers.new(name="UVMap") if not me.uv_layers else me.uv_layers[0]
    for poly in me.polygons:
        for li in poly.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            uv.data[li].uv = (co.x / 0.064 + 0.5, co.y / 0.064 + 0.5)
    sl_pos = [(0.03, 0.05), (-0.05, -0.06), (0.075, -0.04), (-0.005, -0.09), (0.09, 0.07)]
    for i, (x, y) in enumerate(sl_pos):
        xk.dup(sl, loc=(x, y, zl + 0.0008), rot=(rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), rng.uniform(0, 6)))
    bpy.data.objects.remove(sl)
    berry = xk.prim("uv_sphere", "Cranberry", cran, segments=16, ring_count=10, radius=1)
    placed = []
    while len(placed) < 26:
        a = rng.uniform(0, 2 * math.pi); r = math.sqrt(rng.uniform(0, 1)) * (rin(zl) - 0.012)
        x, y = r * math.cos(a), r * math.sin(a)
        if x < -0.02 and abs(y - 0.03) < 0.05: continue  # keep clear of the ladle
        if any(math.hypot(x - px, y - py) < 0.036 for (px, py) in sl_pos): continue
        if any(math.hypot(x - px, y - py) < 0.016 for (px, py) in placed): continue
        placed.append((x, y))
        rr = rng.uniform(0.0065, 0.0085)
        xk.dup(berry, loc=(x, y, zl + rr * 0.25), scale=(rr, rr, rr * 0.92), rot=(0, 0, rng.uniform(0, 6)))
    bpy.data.objects.remove(berry)
    # ---------------- silver ladle resting over the rim
    lc = (-0.058, 0.03, 0.098)
    cup = xk.lathe("Ladle bowl", [(0, -0.026), (0.016, -0.0245), (0.028, -0.016), (0.034, -0.005), (0.035, 0.0),
                                   (0.0335, 0.0), (0.0325, -0.005), (0.0268, -0.0148), (0.0155, -0.0231), (0, -0.0245)],
                   silver, segments=64)
    cup.location = (lc[0], lc[1], lc[2] + 0.026)
    hp = [(lc[0] - 0.034, lc[1], lc[2] + 0.027), (lc[0] - 0.048, lc[1], lc[2] + 0.05), (-0.13, lc[1] + 0.003, 0.172),
          (-0.158, lc[1] + 0.004, 0.1905), (-0.178, lc[1] + 0.005, 0.188), (-0.192, lc[1] + 0.005, 0.175), (-0.196, lc[1] + 0.005, 0.163),
          (-0.19, lc[1] + 0.005, 0.157)]
    xk.tube("Ladle handle", hp, 0.0038, silver, res=16)
    # ---------------- rim hooks + hanging cups
    cprof_out = dense([(0, 0.0), (0.026, 0.0), (0.0285, 0.003), (0.031, 0.02), (0.0345, 0.05), (0.0365, 0.065)], 0.003)
    cprof = cprof_out + [(0.0338, 0.0655), (0.0322, 0.05), (0.029, 0.022), (0.025, 0.0065), (0, 0.0055)]
    cupm = xk.lathe("Punch cup", cprof, glass, segments=48)
    # 12 flat cut panels on the outer wall (inner stays round)
    vi = 0
    for k, (r, z) in enumerate(cprof):
        cnt = 1 if r <= 1e-6 else 48
        if r > 1e-6 and 1 <= k <= len(cprof_out) - 1:
            for i in range(cnt):
                v = cupm.data.vertices[vi + i]
                a = math.atan2(v.co.y, v.co.x) % (2 * math.pi / 12)
                sc = math.cos(math.pi / 12) / math.cos(a - math.pi / 12)
                v.co.x *= sc; v.co.y *= sc
        vi += cnt
    for pl in cupm.data.polygons: pl.use_smooth = False
    hpts = [(-0.0345, 0, 0.054), (-0.048, 0, 0.061), (-0.057, 0, 0.045), (-0.052, 0, 0.022), (-0.031, 0, 0.012)]
    hand = xk.tube("Cup handle", hpts, 0.0035, glass, res=14)
    # hook profile in (radial, z)
    hk = [(0.147, 0.168), (0.1485, 0.187), (0.1565, 0.1905), (0.1635, 0.184), (0.1655, 0.165), (0.166, 0.150),
          (0.1705, 0.1435), (0.1765, 0.147), (0.178, 0.152)]
    ncups = 8
    for i in range(ncups):
        a = 2 * math.pi * (i + 0.5) / ncups
        ca, sa = math.cos(a), math.sin(a)
        xk.tube(f"Rim hook {i}", [(r * ca, r * sa, z) for (r, z) in hk], 0.0012, wire, res=8, bevel_res=2)
        rc = 0.1705 + 0.0535
        zc = 0.1435 - 0.0573
        xk.dup(cupm, loc=(rc * ca, rc * sa, zc), rot=(0, 0, a))
        xk.dup(hand, loc=(rc * ca, rc * sa, zc), rot=(0, 0, a))
    bpy.data.objects.remove(cupm); bpy.data.objects.remove(hand)
