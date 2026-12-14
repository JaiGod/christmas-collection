"""Wooden rolling pin on rolled-out gingerbread dough with cut-outs, flour-dusted pastry board.
Reference: 18 in (457 mm) American-style maple rolling pin with 2 3/4 in (70 mm) barrel and turned handles
on a steel axle; gingerbread dough rolled to 1/4 in (6 mm); 20 x 16 in (508 x 406 mm), 3/4 in maple pastry board."""
import math, bmesh, bpy
import numpy as np
import xk
from skimage import measure
from scipy.ndimage import gaussian_filter

META = dict(name="Rolling Pin & Gingerbread Dough", category="Christmas Baking",
            real_size="Board 508 x 406 x 19 mm; pin 457 mm long, 70 mm barrel; dough 6 mm thick",
            description="Maple rolling pin with turned handles resting on a sheet of rolled gingerbread dough with "
                        "gingerbread-man, star and tree cut-outs, the raw cut cookies beside it, all on a floured maple board.",
            reference="18 in American rolling pin (2 3/4 in barrel), 1/4 in rolled gingerbread dough, 20x16 in maple pastry board")

MM = 0.001
RNG = np.random.default_rng(21)
BT = 19.0          # board thickness (mm)
DT = 6.0           # dough thickness (mm)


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


def man(X, Y, cx, cy, s=0.7):
    X, Y = (X - cx) / s, (Y - cy) / s
    d = smin(np.hypot(X, Y - 40) - 21, seg_dist(X, Y, 0, 17, 0, -12) - 19.5, 5)
    for k in (-1, 1):
        d = smin(d, seg_dist(X, Y, k * 16, 15, k * 43, 3) - 11, 6)
        d = smin(d, seg_dist(X, Y, k * 9, -14, k * 19, -51) - 12.5, 5)
    return d * s


def star(X, Y, cx, cy, R=34, rot=0.0):
    pts = []
    for i in range(10):
        a = math.pi / 2 + rot + i * math.pi / 5
        r = R if i % 2 == 0 else R * 0.43
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return sd_poly(X, Y, pts) - 1.5


def tree(X, Y, cx, cy, s=0.75):
    X, Y = (X - cx) / s, (Y - cy) / s
    d = sd_poly(X, Y, [(-8, -48), (8, -48), (8, -26), (-8, -26)])
    for t in ([(-46, -28), (46, -28), (0, 8)], [(-37, -6), (37, -6), (0, 30)], [(-27, 16), (27, 16), (0, 56)]):
        d = np.minimum(d, sd_poly(X, Y, t))
    return (d - 1.2) * s


# dough sheet centred at (-20, 0); cut-outs in it; raw cut cookies lifted out to the right
def holes(X, Y):
    d = man(X, Y, -110, -45)
    d = np.minimum(d, man(X, Y, -40, -45))
    d = np.minimum(d, star(X, Y, 30, -50, rot=0.2))
    d = np.minimum(d, tree(X, Y, 85, -40))
    return d


def sheet_sdf(X, Y):
    ang = np.arctan2(Y, X + 20)
    wob = 6 * np.sin(3 * ang + 0.7) + 4 * np.sin(5 * ang + 2.1) + 2.5 * np.sin(9 * ang)
    e = np.hypot((X + 20) / 170, Y / 125)
    d_sheet = (e - 1) * 140 - wob
    return np.maximum(d_sheet, -holes(X, Y))


def cookies_sdf(X, Y):
    d = man(X, Y, 195, -105)
    d = np.minimum(d, star(X, Y, 205, 15, rot=-0.3))
    d = np.minimum(d, man(X, Y, 195, 125))
    return d


def slab(name, sdf, xr, yr, top, h, m, seed):
    """Rounded-edge slab of soft dough from a 2D SDF via marching cubes; planar UVs."""
    xs = np.arange(xr[0], xr[1] + h, h); ys = np.arange(yr[0], yr[1] + h, h)
    zs = np.arange(-1.5, top + 2.5, h * 0.5)
    X2, Y2 = np.meshgrid(xs, ys, indexing='ij')
    d2 = sdf(X2, Y2)
    bump = gaussian_filter(np.random.default_rng(seed).standard_normal(d2.shape), 6.0)
    bump = bump / np.abs(bump).max() * 0.35
    D = d2[:, :, None]; Z = zs[None, None, :]
    tp = top + bump[:, :, None]
    RE = 2.2
    wx = D + RE; wy = np.abs(Z - tp / 2) - (tp / 2 - RE)
    d3 = np.minimum(np.maximum(wx, wy), 0) + np.hypot(np.maximum(wx, 0), np.maximum(wy, 0)) - RE
    v, f, _, _ = measure.marching_cubes(d3, 0.0, spacing=(h, h, h * 0.5))
    v[:, 0] += xs[0]; v[:, 1] += ys[0]; v[:, 2] += zs[0]
    v[:, 2] = np.maximum(v[:, 2], 0.0)
    bm = bmesh.new()
    bv = [bm.verts.new((a * MM, b * MM, (c + BT + 0.08) * MM)) for a, b, c in v]
    for a, b, c in f:
        try: bm.faces.new((bv[a], bv[c], bv[b]))
        except ValueError: pass
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, m)
    md = o.modifiers.new("Dec", 'DECIMATE'); md.ratio = 0.22
    xk.apply_mods(o)
    planar_uv(o, xr, yr)
    return o


def planar_uv(o, xr, yr):
    me = o.data
    uv = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        for li in poly.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            uv.data[li].uv = ((co.x / MM - xr[0]) / (xr[1] - xr[0]), (co.y / MM - yr[0]) / (yr[1] - yr[0]))


def box_uv(o, size):
    me = o.data
    uv = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        n = poly.normal
        ax = max(range(3), key=lambda i: abs(n[i]))
        for li in poly.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            if ax == 2: u, vv = co.x, co.y
            elif ax == 1: u, vv = co.x, co.z
            else: u, vv = co.y, co.z
            uv.data[li].uv = (u / size[0] + 0.5, vv / size[1] + 0.5)


# ---------------------------------------------------------------- textures
def tex_board(W=1024):
    """Maple edge-grain board: fine long grain along X, plus flour dusting (stronger near the dough)."""
    y = np.linspace(0, 1, W)[:, None]; x = np.linspace(0, 1, W)[None, :]
    n1 = gaussian_filter(RNG.standard_normal((W, W)), (0.8, 40))
    n2 = gaussian_filter(RNG.standard_normal((W, W)), (3, 120))
    g = np.sin((y * 90 + n2 * 60) * math.pi) * 0.5 + 0.5
    strip = np.floor(y * 7 + n2 * 0.2) % 2          # glued edge-grain strips, alternating tone
    base = np.array([0.62, 0.43, 0.25])
    col = base * (0.86 + 0.10 * g[..., None] + 0.08 * n1[..., None] / np.abs(n1).max() - 0.05 * strip[..., None])
    # flour: soft clouds + fine grains, denser in the middle where the dough was rolled
    cl = gaussian_filter(RNG.standard_normal((W, W)), 18); cl = (cl - cl.min()) / (cl.max() - cl.min())
    X = (x - 0.5) * 508; Y = (y - 0.5) * 406
    ctr = np.exp(-(((X + 20) / 230) ** 2 + (Y / 170) ** 2))
    grains = (RNG.random((W, W)) < 0.05 + 0.20 * ctr).astype(float)
    grains = gaussian_filter(grains, 0.6)
    fl = np.clip(0.55 * cl * ctr + 0.9 * grains * ctr + 0.15 * grains, 0, 0.9)[..., None]
    flour = np.array([0.88, 0.86, 0.82])
    col = col * (1 - fl) + flour * fl
    rgba = np.ones((W, W, 4), np.float32); rgba[..., :3] = col
    return rgba


def tex_dough(W=1024, light=0.0):
    rng = np.random.default_rng(5)
    base = np.array([0.29, 0.125, 0.045])
    m = gaussian_filter(rng.standard_normal((W, W)), 10); m /= np.abs(m).max()
    sp = gaussian_filter(rng.standard_normal((W, W)), 0.8); sp /= np.abs(sp).max()
    col = base * (1 + 0.10 * m[..., None] + 0.06 * sp[..., None])
    # spice flecks (ground cloves/cinnamon) and a light flour veil
    fleck = (rng.random((W, W)) < 0.004).astype(float)
    col = col * (1 - 0.35 * gaussian_filter(fleck, 0.7)[..., None] * 3)
    cl = gaussian_filter(rng.standard_normal((W, W)), 25); cl = np.clip((cl - cl.mean()) / cl.std(), 0, 3) / 3
    grains = gaussian_filter((rng.random((W, W)) < 0.06).astype(float), 0.5)
    fl = np.clip(0.35 * cl + 0.5 * grains * (0.3 + cl) + light, 0, 0.75)[..., None]
    col = col * (1 - fl) + np.array([0.86, 0.83, 0.78]) * fl
    rgba = np.ones((W, W, 4), np.float32); rgba[..., :3] = np.clip(col, 0, 1)
    return rgba


def tex_pin(W=512):
    u = np.linspace(0, 1, W)[None, :]          # around the barrel (image x); grain runs along the axis (image y)
    n = gaussian_filter(RNG.standard_normal((W, W)), (60, 1.0))
    g = np.sin((u * 30 + n * 3) * math.pi) * 0.5 + 0.5
    base = np.array([0.70, 0.50, 0.30])
    col = base * (0.93 + 0.05 * g[..., None] + 0.04 * n[..., None] / np.abs(n).max())
    rgba = np.ones((W, W, 4), np.float32); rgba[..., :3] = col
    return rgba


def lathe_uv(name, profile, m, seg=72, axis_len=0.46):
    o = xk.lathe(name, profile, m, segments=seg)
    me = o.data; uv = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        for li in poly.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            uv.data[li].uv = ((math.atan2(co.y, co.x) / (2 * math.pi)) % 1.0, co.z / axis_len + 0.5)
    return o


def build():
    # board
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, BT / 2 * MM))
    board = bpy.context.active_object; board.name = "PastryBoard"
    board.scale = (508 * MM, 406 * MM, BT * MM)
    bpy.ops.object.transform_apply(scale=True)
    box_uv(board, (508 * MM, 406 * MM))
    xk.assign(board, xk.image_mat("Maple board floured", tex_board(), rough=0.7))
    xk.bevel(board, 0.002, 3)

    dough_m = xk.image_mat("Gingerbread dough", tex_dough(), rough=0.75)
    slab("DoughSheet", sheet_sdf, (-200, 160), (-140, 140), DT, 1.0, dough_m, 1)
    raw_m = xk.image_mat("Gingerbread dough cut", tex_dough(light=0.05), rough=0.75)
    slab("CutCookies", cookies_sdf, (155, 240), (-160, 175), DT, 0.9, raw_m, 2)

    # rolling pin: maple barrel + turned handles on a steel axle, resting on the dough, angled slightly
    wood = xk.image_mat("Maple pin", tex_pin(), rough=0.45)
    steel = xk.mat("Axle steel", (0.6, 0.6, 0.62), rough=0.3, metal=1.0)
    R = 35.0; L = 260.0
    bar = [(0, -L / 2)] + [(R - 3 + 3 * math.sin(k / 6 * math.pi / 2), -L / 2 + 3 - 3 * math.cos(k / 6 * math.pi / 2)) for k in range(7)]
    bar += [(R - 3 + 3 * math.cos(k / 6 * math.pi / 2), L / 2 - 3 + 3 * math.sin(k / 6 * math.pi / 2)) for k in range(7)] + [(0, L / 2)]
    parts = [lathe_uv("PinBarrel", [(r * MM, z * MM) for r, z in bar], wood, 96)]
    # handles: collar, waist, swelling grip, rounded end (each ~95 mm), 1 mm gap to barrel
    hp = [(7, 0), (11, 1), (12, 6), (9.5, 12), (10.5, 30), (13, 55), (13.5, 72), (12.5, 86), (9, 93), (0, 95)]
    for s in (-1, 1):
        z0 = L / 2 + 1.5
        prof = [(0, z0)] + [(r, z0 + z) for r, z in hp]
        if s < 0: prof = [(r, -z) for r, z in reversed(prof)]
        parts.append(lathe_uv("PinHandle", [(r * MM, z * MM) for r, z in prof], wood, 48))
        a = xk.lathe("Axle", [(0, s * L / 2 * MM), (4 * MM, s * L / 2 * MM), (4 * MM, s * (L / 2 + 2.5) * MM), (0, s * (L / 2 + 2.5) * MM)], steel, 24)
        parts.append(a)
    zc = (BT + DT + R + 0.1) * MM
    for p in parts:
        p.rotation_euler = (0, math.pi / 2, math.radians(-14))
        p.location = (-25 * MM, 62 * MM, zc)
