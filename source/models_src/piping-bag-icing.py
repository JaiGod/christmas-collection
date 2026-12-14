"""Piping bag with metal open-star tip, bowl of royal icing and sugar cookies being decorated, on parchment.
Reference: 12 in (305 mm) clear disposable piping bag with a standard plastic coupler and an Ateco/Wilton #18
open-star tip (3/4 in base x 1 1/4 in long, nickel-plated, 6 teeth); ~150 mm stoneware prep bowl of stiff royal
icing; 3-3.5 in rolled sugar cookies (6 mm) - one flooded, one being outlined with a #2-size line, one plain."""
import math, bmesh, bpy
import numpy as np
import xk
from skimage import measure
from scipy.ndimage import gaussian_filter

META = dict(name="Piping Bag & Royal Icing", category="Christmas Baking",
            real_size="Parchment 500 x 320 mm sheet; bag 250 mm, #18 tip 19 x 32 mm; bowl 150 mm; cookies 80-90 mm",
            description="Clear piping bag filled with royal icing, white plastic coupler ring and nickel-plated open-star tip, "
                        "lying by a bowl of stiff-peak icing and sugar cookies: a flooded tree, a star mid-outline, a plain bell.",
            reference="12 in disposable decorating bag + standard coupler + #18 open star tip; royal icing; rolled sugar cookies")

MM = 0.001
PZ = 0.12          # parchment thickness (mm)
CT = 6.0           # cookie thickness (mm)


# ---------------------------------------------------------------- 2D SDFs (mm)
def seg_dist(X, Y, ax, ay, bx, by):
    abx, aby = bx - ax, by - ay
    t = np.clip(((X - ax) * abx + (Y - ay) * aby) / (abx * abx + aby * aby), 0, 1)
    return np.hypot(X - ax - t * abx, Y - ay - t * aby)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def sd_poly(X, Y, P):
    P = np.asarray(P, float)
    d = (X - P[0, 0]) ** 2 + (Y - P[0, 1]) ** 2
    s = np.ones_like(X)
    for i in range(len(P)):
        j = i - 1
        ex, ey = P[j, 0] - P[i, 0], P[j, 1] - P[i, 1]
        wx, wy = X - P[i, 0], Y - P[i, 1]
        t = np.clip((wx * ex + wy * ey) / (ex * ex + ey * ey), 0, 1)
        d = np.minimum(d, (wx - ex * t) ** 2 + (wy - ey * t) ** 2)
        c1 = Y >= P[i, 1]; c2 = Y < P[j, 1]; c3 = ex * wy > ey * wx
        s = np.where((c1 & c2 & c3) | (~c1 & ~c2 & ~c3), -s, s)
    return s * np.sqrt(d)


def sdf_star(X, Y):
    pts = []
    for i in range(10):
        a = math.pi / 2 + i * math.pi / 5
        r = 44 if i % 2 == 0 else 20
        pts.append((r * math.cos(a), r * math.sin(a)))
    return sd_poly(X, Y, pts) - 3.0


def sdf_tree(X, Y):
    s = 0.8
    X, Y = X / s, Y / s
    d = sd_poly(X, Y, [(-8, -48), (8, -48), (8, -26), (-8, -26)])
    for t in ([(-46, -28), (46, -28), (0, 8)], [(-37, -6), (37, -6), (0, 30)], [(-27, 16), (27, 16), (0, 56)]):
        d = np.minimum(d, sd_poly(X, Y, t))
    return (d - 2.0) * s


def sdf_bell(X, Y):
    half = [(40, -36), (36, -30), (29, -22), (25, -8), (23, 10), (20, 26), (13, 34), (0, 36)]
    P = half + [(-x, y) for (x, y) in reversed(half[:-1])]
    return smin(sd_poly(X, Y, P) - 2.5, np.hypot(X, Y + 41) - 8, 4)


# ---------------------------------------------------------------- geometry helpers
def grid(ext, h):
    xs = np.arange(-ext, ext + h, h)
    X, Y = np.meshgrid(xs, xs, indexing='ij')
    return xs, X, Y


def slab(name, sdf, ox, oy, rot, z0, top, m, ext=62, h=0.8, RE=2.0, dec=0.3, uv=True):
    xs, X2, Y2 = grid(ext, h)
    d2 = sdf(X2, Y2)
    zs = np.arange(-1.0, top + 1.5, h * 0.4)
    D = d2[:, :, None]; Z = zs[None, None, :]
    wx = D + RE; wy = np.abs(Z - top / 2) - (top / 2 - RE)
    d3 = np.minimum(np.maximum(wx, wy), 0) + np.hypot(np.maximum(wx, 0), np.maximum(wy, 0)) - RE
    v, f, _, _ = measure.marching_cubes(d3, 0.0, spacing=(h, h, h * 0.4))
    v[:, 0] += xs[0]; v[:, 1] += xs[0]; v[:, 2] += zs[0]
    v[:, 2] = np.clip(v[:, 2], 0, top)
    bm = bmesh.new()
    ca, sa = math.cos(rot), math.sin(rot)
    bv = [bm.verts.new(((a * ca - b * sa + ox) * MM, (a * sa + b * ca + oy) * MM, (c + z0) * MM)) for a, b, c in v]
    for a, b, c in f:
        try: bm.faces.new((bv[a], bv[b], bv[c]))
        except ValueError: pass
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, m)
    if dec < 1:
        md = o.modifiers.new("Dec", 'DECIMATE'); md.ratio = dec
        xk.apply_mods(o)
    if uv:
        me = o.data; lay = me.uv_layers.new(name="UVMap")
        for poly in me.polygons:
            for li in poly.loop_indices:
                co = me.vertices[me.loops[li].vertex_index].co
                x, y = co.x / MM - ox, co.y / MM - oy
                lx, ly = x * ca + y * sa, -x * sa + y * ca
                lay.data[li].uv = ((lx + ext) / (2 * ext), (ly + ext) / (2 * ext))
    return o


def contour(sdf, level, ext=62, h=0.4):
    xs, X, Y = grid(ext, h)
    c = max(measure.find_contours(sdf(X, Y), level), key=len) * h - ext
    seg = np.roll(c, -1, 0) - c
    L = np.hypot(seg[:, 0], seg[:, 1]); cum = np.concatenate([[0], np.cumsum(L)])
    n = int(cum[-1] / 0.8)
    out = []
    for t in np.linspace(0, cum[-1], n, endpoint=False):
        i = min(np.searchsorted(cum, t, side="right") - 1, len(L) - 1)
        out.append(c[i] + seg[i] * ((t - cum[i]) / max(L[i], 1e-9)))
    return np.array(out)


def bead(name, pts, ox, oy, rot, z, r, m, closed=True, seg=8):
    """Piped icing line: round bead swept along a 2D path (mm), slightly flattened as it settles."""
    ca, sa = math.cos(rot), math.sin(rot)
    P = np.stack([pts[:, 0] * ca - pts[:, 1] * sa + ox, pts[:, 0] * sa + pts[:, 1] * ca + oy], 1)
    T = (np.roll(P, -1, 0) - np.roll(P, 1, 0)) if closed else np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    N = np.stack([T[:, 1], -T[:, 0]], 1)
    bm = bmesh.new(); rings = []
    n = len(P)
    for i in range(n):
        rr = r
        if not closed:   # tapered tail where the piping stopped
            rr = r * min(1.0, (n - 1 - i) / 6 + 0.35)
        ring = []
        for k in range(seg):
            a = 2 * math.pi * k / seg
            off = N[i] * math.cos(a) * rr * 1.15
            ring.append(bm.verts.new(((P[i, 0] + off[0]) * MM, (P[i, 1] + off[1]) * MM, (z + rr * 0.8 + math.sin(a) * rr * 0.8) * MM)))
        rings.append(ring)
    rng = range(n) if closed else range(n - 1)
    for i in rng:
        a, b = rings[i], rings[(i + 1) % n]
        for k in range(seg):
            bm.faces.new((a[k], a[(k + 1) % seg], b[(k + 1) % seg], b[k]))
    if not closed:
        bm.faces.new(list(reversed(rings[0]))); bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m)


def cookie_tex(sdf, ext=62, W=512):
    rng = np.random.default_rng(4)
    t = np.linspace(-ext, ext, W)
    TX, TY = np.meshgrid(t, t, indexing='xy')
    d = sdf(TX, TY)
    inner = np.array([0.72, 0.50, 0.25]); rim = np.array([0.55, 0.30, 0.10])
    k = np.clip(1 + d / 4.0, 0, 1)[..., None] ** 1.6
    sp = gaussian_filter(rng.standard_normal((W, W)), 1.0); sp /= np.abs(sp).max()
    mo = gaussian_filter(rng.standard_normal((W, W)), 10.0); mo /= np.abs(mo).max()
    col = (inner * (1 - k) + rim * k) * (1 + 0.06 * sp[..., None] + 0.06 * mo[..., None])
    rgba = np.ones((W, W, 4), np.float32); rgba[..., :3] = np.clip(col, 0, 1)
    return rgba


def parchment_tex(W=512):
    rng = np.random.default_rng(9)
    f = gaussian_filter(rng.standard_normal((W, W)), 2.0); f /= np.abs(f).max()
    c = gaussian_filter(rng.standard_normal((W, W)), 30.0); c /= np.abs(c).max()
    col = np.array([0.80, 0.73, 0.60]) * (1 + 0.03 * f[..., None] + 0.04 * c[..., None])
    rgba = np.ones((W, W, 4), np.float32); rgba[..., :3] = col
    return rgba


# ---------------------------------------------------------------- scene parts
def make_bowl(cx, cy, icing):
    cer = xk.mat("Stoneware glaze red", (0.30, 0.02, 0.025), rough=0.18, coat=0.6)
    cin = xk.mat("Stoneware glaze cream", (0.85, 0.82, 0.74), rough=0.15, coat=0.5)
    R = 75.0
    outer = [(0, 0), (40, 0), (42, 1.5), (42, 5), (46, 6), (60, 14), (70, 30), (74, 50), (75, 66), (74.6, 70)]
    o = xk.lathe("BowlOuter", [(r * MM, z * MM) for r, z in outer], cer, segments=96, cap=False)
    # rim and inner glaze (5 mm wall, rounded rim)
    rim = [(74.6, 70)] + [(72.1 + 2.5 * math.cos(a), 70 + 2.5 * math.sin(a) * 0.8) for a in np.linspace(0, math.pi, 8)[1:]]
    inner = rim + [(69.5, 66), (68.5, 48), (64, 28), (54, 15), (38, 9.5), (0, 9.5)]
    xk.lathe("BowlInner", [(r * MM, z * MM) for r, z in inner], cin, segments=96, cap=False)
    for ob in bpy.context.scene.objects:
        if ob.name.startswith("Bowl"):
            ob.location = (cx * MM, cy * MM, PZ * MM + 0.0001)
    # icing surface: inner radius at z=48 is ~68.5; heightfield with stiff peaks and a spoon-swirl groove
    zl = 48.0
    bm = bmesh.new()
    nr, na = 34, 96
    rng = np.random.default_rng(3)
    peaks = [(rng.uniform(0, 2 * math.pi), rng.uniform(0.15, 0.8), rng.uniform(3, 9), rng.uniform(5, 11)) for _ in range(9)]
    verts = []
    for i in range(nr + 1):
        rf = i / nr
        r = rf * 67.6
        ring = []
        for j in range(na if i else 1):
            a = 2 * math.pi * j / na
            x, y = r * math.cos(a), r * math.sin(a)
            h = 6.0 * (1 - rf ** 2) + 1.4 * math.sin(3 * a + rf * 9) * rf * (1 - rf) * 4   # swirl
            for pa, pr, ph, pw in peaks:
                px, py = pr * 67 * math.cos(pa), pr * 67 * math.sin(pa)
                dd = math.hypot(x - px, y - py)
                h += ph * math.exp(-(dd / pw) ** 2)
            h *= (1 - rf ** 8)
            ring.append(bm.verts.new(((x + cx) * MM, (y + cy) * MM, (zl + h + PZ) * MM)))
        verts.append(ring)
    for j in range(na):
        bm.faces.new((verts[0][0], verts[1][j], verts[1][(j + 1) % na]))
    for i in range(1, nr):
        a, b = verts[i], verts[i + 1]
        for j in range(na):
            bm.faces.new((a[j], b[j], b[(j + 1) % na], a[(j + 1) % na]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ic = xk.from_bmesh("IcingInBowl", bm, icing)
    for p in ic.data.polygons:
        if p.normal.z < 0: p.flip()
    # thickness down to the bowl wall (closed body)
    xk.solidify(ic, 0.004); ic.modifiers[-1].offset = -1


def make_bag(tx, ty, yaw, icing):
    """Local axis Z = bag axis, tip end at z=0. Radii in mm."""
    plastic = xk.mat("Bag plastic", (0.96, 0.96, 0.97), rough=0.22, trans=0.85, ior=1.49)
    nut_m = xk.mat("Coupler plastic", (0.93, 0.93, 0.9), rough=0.35)
    nickel = xk.mat("Nickel-plated tip", (0.80, 0.79, 0.76), rough=0.2, metal=1.0)
    objs = []
    # metal open-star tip: shell, rolled base collar, 6 teeth bent inward at the end
    outer = [(3.7, 0.0), (4.0, 3), (4.3, 6), (9.2, 29), (9.6, 30), (9.6, 36)]
    inner = [(9.3, 36), (9.3, 30), (8.9, 29), (4.0, 6), (3.7, 3), (3.4, 0.0)]
    tip = xk.lathe("StarTip", [(r * MM, z * MM) for r, z in outer + inner], nickel, segments=96, cap=False)
    me = tip.data
    for v in me.vertices:
        z = v.co.z / MM
        if z < 7:
            a = math.atan2(v.co.y, v.co.x)
            f = (7 - z) / 7
            k = 1 - 0.30 * f * (0.5 - 0.5 * math.cos(6 * a)) ** 2
            v.co.x *= k; v.co.y *= k
    # close the open lathe ends into a sheet with thickness: bridge end loops
    bm = bmesh.new(); bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bnd = [e for e in bm.edges if e.is_boundary]
    bmesh.ops.bridge_loops(bm, edges=[e for e in bnd if e.verts[0].co.z < 1e-5])
    bmesh.ops.bridge_loops(bm, edges=[e for e in bnd if e.verts[0].co.z > 0.03])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me); bm.free()
    objs.append(tip)
    # icing star peeking out of the tip end
    st = []
    for k in range(48):
        a = 2 * math.pi * k / 48
        r = 3.0 * (1 - 0.32 * (0.5 - 0.5 * math.cos(6 * a)) ** 2)
        st.append((r, a))
    bm = bmesh.new(); rings = []
    for z, s in ((1.5, 1.0), (-1.0, 1.02), (-2.5, 0.9), (-3.3, 0.5)):
        rings.append([bm.verts.new((r * s * math.cos(a) * MM, r * s * math.sin(a) * MM, z * MM)) for r, a in st])
    for a, b in zip(rings, rings[1:]):
        for k in range(48): bm.faces.new((a[k], a[(k + 1) % 48], b[(k + 1) % 48], b[k]))
    bm.faces.new(rings[-1]); bm.faces.new(list(reversed(rings[0])))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    objs.append(xk.from_bmesh("IcingAtTip", bm, icing))
    # coupler ring nut (knurled), 26 mm across, over the bag
    nut = xk.lathe("CouplerNut", [(r * MM, z * MM) for r, z in
                   [(9.7, 28), (12.2, 28), (13.0, 29), (13.0, 39), (12.2, 40), (10.2, 40), (10.2, 41.5), (9.9, 41.5), (9.9, 30), (9.7, 30)]],
                   nut_m, segments=96, cap=False)
    for v in nut.data.vertices:
        r = math.hypot(v.co.x, v.co.y) / MM
        if r > 12.8:
            a = math.atan2(v.co.y, v.co.x)
            k = 1 - 0.035 * (0.5 + 0.5 * math.cos(24 * a))
            v.co.x *= k; v.co.y *= k
    bm = bmesh.new(); bm.from_mesh(nut.data)
    bnd = [e for e in bm.edges if e.is_boundary]
    bmesh.ops.bridge_loops(bm, edges=bnd)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(nut.data); bm.free()
    objs.append(nut)
    # bag body (filled) + icing inside; flatten the belly where it rests
    bagp = [(10.15, 30), (10.6, 41.5), (11.5, 46), (16, 70), (22, 95), (27.5, 120), (30, 140), (30, 158),
            (27, 172), (19, 184), (9, 193), (5, 198), (5.5, 203), (9, 210), (14, 225), (17, 238), (18, 248)]
    icep = [(0, 41.6), (11.0, 46.2), (15.5, 70), (21.5, 95), (27.0, 120), (29.5, 140), (29.5, 157),
            (26.5, 171), (18.5, 183), (8.5, 192), (0, 194)]
    def shape(o, sag=True):
        for v in o.data.vertices:
            z = v.co.z / MM
            flat = 1.0 if z < 50 else max(0.83, 1 - (z - 50) / 60 * 0.17)
            if z > 196: flat = max(0.12, 0.83 - (z - 196) / 14 * 0.71)
            v.co.x *= flat
            if sag and z > 198:
                v.co.x += ((z - 198) / 50) ** 2 * 24 * MM
    bag = xk.lathe("PipingBag", [(r * MM, z * MM) for r, z in bagp], plastic, segments=64, cap=False)
    shape(bag)
    xk.solidify(bag, 0.00012)
    # gather folds at the twist: ripples in radius between z 186-212
    for v in bag.data.vertices:
        z = v.co.z / MM
        if 184 < z < 214:
            a = math.atan2(v.co.y, v.co.x)
            k = 1 + 0.18 * math.sin(10 * a + z * 0.25) * math.sin((z - 184) / 30 * math.pi)
            v.co.x *= k; v.co.y *= k
    ice = xk.lathe("IcingInBag", [(r * MM, z * MM) for r, z in icep], icing, segments=64)
    shape(ice, sag=False)
    objs += [bag, ice]
    # placement: nut and belly both resting on the parchment
    sin_t = (30 * 0.83 - 13.0) / (149 - 34)
    th = math.asin(sin_t)
    for o in objs:
        o.rotation_euler = (0, math.pi / 2 - th, yaw)
    z_tip = 13.0 - 34 * math.sin(th) + PZ + 0.15
    for o in objs:
        o.location = (tx * MM, ty * MM, z_tip * MM)


def build():
    icing = xk.mat("Royal icing white", (0.93, 0.92, 0.89), rough=0.42, sss=0.15)
    green = xk.mat("Royal icing green", (0.05, 0.28, 0.10), rough=0.3, sss=0.1)
    red = xk.mat("Royal icing red", (0.62, 0.03, 0.04), rough=0.3, sss=0.1)

    # parchment sheet
    bpy.ops.mesh.primitive_cube_add(size=1, location=(20 * MM, 0, PZ / 2 * MM))
    pa = bpy.context.active_object; pa.name = "Parchment"
    pa.scale = (500 * MM, 320 * MM, PZ * MM); bpy.ops.object.transform_apply(scale=True)
    me = pa.data; lay = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        for li in poly.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            lay.data[li].uv = ((co.x - 0.02) / 0.5 + 0.5, co.y / 0.32 + 0.5)
    xk.assign(pa, xk.image_mat("Parchment", parchment_tex(), rough=0.8))

    make_bowl(-150, 45, icing)

    z0 = PZ + 0.1
    # tree cookie: flooded green, red dot ornaments, white star outline at top
    tx, ty, tr = -45, 95, 0.12
    slab("CookieTree", sdf_tree, tx, ty, tr, z0, CT, xk.image_mat("Sugar cookie tree", cookie_tex(sdf_tree), rough=0.8))
    flood = lambda X, Y: sdf_tree(X, Y) + 3.0
    slab("FloodGreen", flood, tx, ty, tr, z0 + CT + 0.08, 1.4, green, RE=0.7, h=0.6, dec=0.35, uv=False)
    ca, sa = math.cos(tr), math.sin(tr)
    for (x, y) in ((-20, -15), (14, -10), (-8, 8), (12, 18), (-4, 30), (0, -2), (-26, -16)):
        xk.prim("uv_sphere", "IcingDot", red, loc=((x * ca - y * sa + tx) * MM, (x * sa + y * ca + ty) * MM, (z0 + CT + 1.5) * MM),
                radius=1.9 * MM, segments=16, ring_count=8, scale=(1, 1, 0.55))
    # star cookie mid-outline (the bag lies beside it)
    sx, sy, sr = -55, -60, -0.1
    slab("CookieStar", sdf_star, sx, sy, sr, z0, CT, xk.image_mat("Sugar cookie star", cookie_tex(sdf_star), rough=0.8))
    c = contour(sdf_star, -2.6)
    bead("OutlineInProgress", c[: int(len(c) * 0.72)], sx, sy, sr, z0 + CT - 0.15, 0.95, icing, closed=False)
    # plain bell cookie waiting its turn
    slab("CookieBell", sdf_bell, 95, 70, -0.35, z0, CT, xk.image_mat("Sugar cookie bell", cookie_tex(sdf_bell), rough=0.8))

    make_bag(8, -50, math.radians(-5), icing)
