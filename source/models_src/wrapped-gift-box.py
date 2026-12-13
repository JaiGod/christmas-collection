"""Wrapped gift box: patterned paper with real end folds (side ears + top/bottom trapezoid flaps,
taped), back overlap seam with hemmed edge, 25 mm satin ribbon crossing all six faces, classic
two-loop bow with gathered knot and dovetail-cut tails.
Also provides reusable helpers (wrapped_box, sweep, bow, paper textures) used by present-stack."""
import math, bmesh, bpy
import numpy as np
from mathutils import Vector, Matrix
import xk

META = dict(name="Wrapped Gift Box", category="Gifts & Wrapping",
            real_size="26 x 20 x 14 cm box, 25 mm (1 in) satin ribbon, bow ~16 cm across",
            description="Box wrapped in red snowflake paper with folded and taped end flaps, a hemmed back seam, "
                        "gold satin ribbon crossing on all faces and a hand-tied two-loop bow with V-cut tails.",
            reference="Standard hand gift-wrap method (paper wrapped round the box, overlap seam on the back, "
                      "ends folded as side ears + top/bottom trapezoid flaps and taped); 1-inch double-face satin ribbon")

# ------------------------------------------------------------------ textures
def _snowflake(img, cx, cy, R, col, th=None):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = xx - cx; dy = yy - cy
    dx = (dx + w / 2) % w - w / 2; dy = (dy + h / 2) % h - h / 2   # tileable
    r = np.hypot(dx, dy); a = np.arctan2(dy, dx) % (np.pi / 3)
    a = np.where(a > np.pi / 6, np.pi / 3 - a, a)
    lx = r * np.cos(a); ly = r * np.sin(a)
    th = th or R * 0.055
    d = np.where(lx < R, ly, np.hypot(lx - R, ly))                         # arm
    for b, lb in ((0.45, 0.32), (0.72, 0.22)):                            # branches at 60 deg
        bx, by = b * R, 0.0
        ux, uy = math.cos(math.pi / 3), math.sin(math.pi / 3)
        t = np.clip((lx - bx) * ux + (ly - by) * uy, 0, lb * R)
        d = np.minimum(d, np.hypot(lx - (bx + t * ux), ly - (by + t * uy)))
    d = np.minimum(d, np.abs(r - 0.16 * R))                               # small ring in the centre
    cov = np.clip((th - d) / 1.2 + 0.5, 0, 1)[..., None]
    img[..., :3] = img[..., :3] * (1 - cov) + np.array(col, np.float32) * cov

def _dots(img, cx, cy, R, col):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = (xx - cx + w / 2) % w - w / 2; dy = (yy - cy + h / 2) % h - h / 2
    cov = np.clip(R - np.hypot(dx, dy) + 0.5, 0, 1)[..., None]
    img[..., :3] = img[..., :3] * (1 - cov) + np.array(col, np.float32) * cov

def _grain(img, amt=0.025, seed=1):
    rng = np.random.default_rng(seed)
    n = rng.normal(0, 1, img.shape[:2]).astype(np.float32)
    img[..., :3] *= (1 + amt * n)[..., None]
    np.clip(img, 0, 1, out=img)

def paper_snowflake(bg=(0.60, 0.05, 0.07), fg=(0.96, 0.94, 0.89), dot=(0.86, 0.68, 0.30), n=512, seed=1):
    img = np.zeros((n, n, 4), np.float32); img[..., :3] = bg; img[..., 3] = 1
    _snowflake(img, n * 0.25, n * 0.25, n * 0.17, fg)
    _snowflake(img, n * 0.75, n * 0.75, n * 0.17, fg)
    _snowflake(img, n * 0.75, n * 0.25, n * 0.09, fg)
    _snowflake(img, n * 0.25, n * 0.75, n * 0.09, fg)
    for (u, v) in ((0.5, 0.5), (0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.12), (0.12, 0.5), (0.88, 0.5), (0.5, 0.88)):
        _dots(img, n * u, n * v, n * 0.012, dot)
    _grain(img, 0.02, seed)
    return img

def paper_plaid(n=512, seed=2):
    """Red/green/gold tartan (woven-look printed paper)."""
    x = np.arange(n) / n
    def sett(t):
        c = np.zeros((len(t), 3), np.float32); c[:] = (0.07, 0.30, 0.13)            # green ground
        c[(t % 1 > 0.30) & (t % 1 < 0.70)] = (0.62, 0.06, 0.07)                       # wide red
        c[(t % 1 > 0.47) & (t % 1 < 0.53)] = (0.06, 0.12, 0.08)                       # dark centre line
        c[(t % 1 > 0.12) & (t % 1 < 0.14)] = (0.90, 0.75, 0.32)                       # gold pinstripe
        c[(t % 1 > 0.86) & (t % 1 < 0.88)] = (0.90, 0.75, 0.32)
        return c
    cx = sett(x); cy = sett(x)
    img = np.zeros((n, n, 4), np.float32); img[..., 3] = 1
    yy, xx = np.mgrid[0:n, 0:n]
    twill = (((xx + yy) // 3) % 2).astype(np.float32)[..., None]                     # 2/2 twill look
    img[..., :3] = cx[None, :, :] * twill + cy[:, None, :] * (1 - twill)
    img[..., :3] = img[..., :3] * 0.5 + (cx[None, :, :] + cy[:, None, :]) * 0.25
    _grain(img, 0.03, seed)
    return img

def paper_stripes(n=512, seed=3):
    """Diagonal candy stripes: white with red and thin green."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    t = ((xx + yy) / n * 2) % 1
    img = np.zeros((n, n, 4), np.float32); img[..., 3] = 1; img[..., :3] = (0.95, 0.94, 0.90)
    def band(a, b, col):
        cov = np.clip(np.minimum(t - a, b - t) * n * 0.7 + 0.5, 0, 1)[..., None]
        img[..., :3] = img[..., :3] * (1 - cov) + np.array(col, np.float32) * cov
    band(0.08, 0.38, (0.66, 0.06, 0.08)); band(0.55, 0.60, (0.08, 0.38, 0.18))
    _grain(img, 0.015, seed)
    return img

def paper_navy_dots(n=512, seed=4):
    img = np.zeros((n, n, 4), np.float32); img[..., 3] = 1; img[..., :3] = (0.05, 0.09, 0.24)
    for (u, v) in ((0.25, 0.25), (0.75, 0.75)):
        _dots(img, n * u, n * v, n * 0.06, (0.88, 0.70, 0.30))
    for (u, v) in ((0.75, 0.25), (0.25, 0.75)):
        _snowflake(img, n * u, n * v, n * 0.11, (0.93, 0.93, 0.95))
    _grain(img, 0.02, seed)
    return img

# ------------------------------------------------------------------ geometry helpers
def planar_uv(o, tile, rot=0.0, off=(0.0, 0.0)):
    """Planar UVs chosen per face by dominant normal axis; tile = metres per texture repeat."""
    cr, sr = math.cos(rot), math.sin(rot)
    me = o.data
    uvl = me.uv_layers.new(name="UVMap")
    for p in me.polygons:
        n = p.normal; ax = max(range(3), key=lambda i: abs(n[i]))
        for li in p.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            if ax == 0: u, v = co.y, co.z
            elif ax == 1: u, v = co.x, co.z
            else: u, v = co.x, co.y
            uvl.data[li].uv = ((u * cr - v * sr) / tile + off[0], (u * sr + v * cr) / tile + off[1])

def sweep(name, P, W, width, thick, m, closed=False, nw=4, cup=0.0, wscale=None, notch_end=0.0, notch_start=0.0):
    """Flat strip with real thickness swept along points P; W = width direction per point."""
    P = [Vector(p) for p in P]; W = [Vector(w) for w in W]; n = len(P)
    bm = bmesh.new(); secs = []
    for i in range(n):
        if closed: T = P[(i + 1) % n] - P[i - 1]
        else: T = P[min(i + 1, n - 1)] - P[max(i - 1, 0)]
        T.normalize()
        N = T.cross(W[i]).normalized(); Wd = N.cross(T).normalized()
        ws = width * (wscale[i] if wscale else 1.0)
        top, bot = [], []
        for j in range(nw + 1):
            u = -1 + 2 * j / nw
            c = P[i] + Wd * (u * ws / 2) + N * (cup * ws * (u * u - 0.35))
            if i == n - 1 and notch_end: c = c - T * (notch_end * (1 - abs(u)))
            if i == 0 and notch_start: c = c + T * (notch_start * (1 - abs(u)))
            top.append(bm.verts.new(c + N * thick / 2)); bot.append(bm.verts.new(c - N * thick / 2))
        secs.append((top, bot))
    rng = range(n) if closed else range(n - 1)
    for i in rng:
        (t0, b0), (t1, b1) = secs[i], secs[(i + 1) % n]
        for j in range(nw):
            bm.faces.new((t0[j], t0[j + 1], t1[j + 1], t1[j]))
            bm.faces.new((b0[j], b1[j], b1[j + 1], b0[j + 1]))
        bm.faces.new((t0[0], t1[0], b1[0], b0[0]))
        bm.faces.new((t0[nw], b0[nw], b1[nw], t1[nw]))
    if not closed:
        for k in (0, n - 1):
            t, b = secs[k]
            ring = t + list(reversed(b))
            bm.faces.new(ring if k == n - 1 else list(reversed(ring)))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m)

def rrect_path(x0, x1, z0, z1, r, nside=24, ncorner=6):
    """Rounded rectangle in (a, z) plane, counter-clockwise starting bottom middle. Returns list of (a, z)."""
    pts = []
    def side(p, q):
        for k in range(nside):
            t = k / nside; pts.append((p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t))
    def corner(cx, cz, a0):
        for k in range(ncorner):
            a = a0 + (math.pi / 2) * k / ncorner; pts.append((cx + r * math.cos(a), cz + r * math.sin(a)))
    side(((x0 + x1) / 2, z0), (x1 - r, z0)); corner(x1 - r, z0 + r, -math.pi / 2)
    side((x1, z0 + r), (x1, z1 - r)); corner(x1 - r, z1 - r, 0)
    side((x1 - r, z1), (x0 + r, z1)); corner(x0 + r, z1 - r, math.pi / 2)
    side((x0, z1 - r), (x0, z0 + r)); corner(x0 + r, z0 + r, math.pi)
    side((x0 + r, z0), ((x0 + x1) / 2, z0))
    return pts

def sheet(name, poly2d, plane, off, m, thick=0.00015, tile=0.08, uvrot=0.0, uvoff=(0.0, 0.0)):
    """Thin paper layer: 2D polygon on a box face. plane: ('x', +1) etc; off = distance coordinate of face."""
    ax, sgn = plane
    bm = bmesh.new(); vs = []
    for (a, b) in poly2d:
        if ax == 'x': co = (off * sgn, a, b)
        elif ax == 'y': co = (a, off * sgn, b)
        else: co = (a, b, off)
        vs.append(bm.verts.new(co))
    f = bm.faces.new(vs); f.normal_update()
    want = Vector({'x': (sgn, 0, 0), 'y': (0, sgn, 0), 'z': (0, 0, sgn)}[ax])
    if f.normal.dot(want) < 0: f.normal_flip()
    o = xk.from_bmesh(name, bm, m, smooth=False)
    planar_uv(o, tile, uvrot, uvoff)
    md = o.modifiers.new("Solid", 'SOLIDIFY'); md.thickness = thick; md.offset = -1
    return o

# ------------------------------------------------------------------ bow
def bow(prefix, center, ztop, rib_m, w=0.025, t=0.0003, loop_len=0.07, loop_h=0.032, tail_len=0.10,
        loops=((0, 32), (180, 32)), tails=((-62, 0.10), (-118, 0.095)), support=None, knot_w=None):
    """Hand-tied bow sitting at (center, ztop). loops: (azimuth deg, tilt deg). tails: (azimuth deg, length)."""
    cx, cy = center
    rz = 0.0058; zc = ztop + rz + t
    objs = []
    for k, (az, tilt) in enumerate(loops):
        d = Vector((math.cos(math.radians(az)), math.sin(math.radians(az)), 0))
        side = Vector((-d.y, d.x, 0))
        ta = math.radians(tilt)
        e1 = d * math.cos(ta) + Vector((0, 0, math.sin(ta)))       # along-loop axis (tilted up)
        e2 = Vector((0, 0, 1)) * math.cos(ta) - d * math.sin(ta)   # loop-plane normal-ish 'up'
        P, Wv, S = [], [], []
        N = 64
        L = loop_len * (0.92 + 0.08 * (k % 2)); Hh = loop_h
        for i in range(N):
            th = 2 * math.pi * i / N
            s = L * (1 - math.cos(th)) / 2
            h = Hh * 0.5 * math.sin(th) * (1 + 0.25 * math.cos(th))
            h += 0.006 * (1 - math.cos(th)) / 2                    # upper strand slightly fuller
            p = Vector((cx, cy, zc)) + e1 * s + e2 * h
            P.append(p)
            gather = 0.5 + 0.5 * min(1.0, s / (0.35 * L))           # pleated at the knot
            S.append(gather)
            tw = 0.12 * math.sin(th)                                # slight twist, as a real loop rolls
            Wv.append(side * math.cos(tw) + e1 * math.sin(tw) * 0.0 + e2 * math.sin(tw))
        objs.append(sweep(f"{prefix}BowLoop{k}", P, Wv, w, t, rib_m, closed=True, nw=6, cup=0.05, wscale=S))
    # tails
    for k, (az, ln) in enumerate(tails):
        d = Vector((math.cos(math.radians(az)), math.sin(math.radians(az)), 0))
        side = Vector((-d.y, d.x, 0))
        P, Wv, S = [], [], []
        N = 50
        for i in range(N):
            s = ln * i / (N - 1)
            xy = Vector((cx, cy, 0)) + d * s + side * (0.006 * math.sin(s / ln * math.pi * 1.3 + k))
            base = support(xy.x, xy.y) if support else ztop
            drop = max(0.0, 1 - s / 0.03)
            z = base + t / 2 + 0.0002 + (zc - base) * (drop ** 2) * 0.9 + 0.0035 * math.sin(s / ln * math.pi) ** 2
            P.append(Vector((xy.x, xy.y, z)))
            S.append(0.6 + 0.4 * min(1.0, s / 0.025))
            bank = 0.25 * math.sin(s / ln * math.pi * 1.5 + k)
            Wv.append(side * math.cos(bank) + Vector((0, 0, 1)) * math.sin(bank))
        objs.append(sweep(f"{prefix}BowTail{k}", P, Wv, w, t, rib_m, nw=6, cup=0.03, wscale=S, notch_end=w * 0.45))
    # knot: band wrapped round the gathered centre (axis along the main loop direction)
    d0 = math.radians(loops[0][0]); ax = Vector((math.cos(d0), math.sin(d0), 0)); sd = Vector((-ax.y, ax.x, 0))
    P, Wv = [], []
    ry = w * 0.36
    for i in range(40):
        a = 2 * math.pi * i / 40
        P.append(Vector((cx, cy, zc)) + sd * (ry * math.cos(a)) + Vector((0, 0, rz * math.sin(a))))
        Wv.append(ax)
    objs.append(sweep(f"{prefix}BowKnot", P, Wv, knot_w or w * 0.85, t * 1.2, rib_m, closed=True, nw=6, cup=-0.04))
    return objs

# ------------------------------------------------------------------ the wrapped box
def wrapped_box(prefix, L, D, H, paper, rib_m, w=0.025, t=0.0003, bands=("x", "y"), band_shift=(0.0, 0.0),
                bow_kw=None, tile=0.09, loc=(0, 0, 0), rotz=0.0, tape=True):
    """Builds a wrapped box at origin then moves it. Returns (objects, top_z_world_at_centre)."""
    before = set(bpy.data.objects)
    zb = 0.001                       # box raised by the ribbon passing under it
    pr = 0.0015                      # paper rounding over the carton edges
    # carton + paper skin
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts: v.co = Vector((v.co.x * L, v.co.y * D, v.co.z * H + H / 2 + zb))
    box = xk.from_bmesh(prefix + "Paper", bm, paper, smooth=False)
    planar_uv(box, tile)
    xk.bevel(box, pr, 3, 30)
    for p in box.data.polygons: p.use_smooth = True
    # end folds on +-x: side ears, top flap, bottom flap (last fold, taped)
    d1, d2 = H * 0.62, H * 0.55
    d1 = min(d1, D / 2 - 0.004); d2 = min(d2, D / 2 - 0.004)
    for sgn in (1, -1):
        ex = L / 2
        for s2 in (1, -1):   # ears
            e = 0.48 * H
            poly = [(s2 * (D / 2 - 0.0005), zb + 0.0005), (s2 * (D / 2 - 0.0005), zb + H - 0.0005),
                    (s2 * (D / 2 - e), zb + H - e), (s2 * (D / 2 - e), zb + e)]
            sheet(f"{prefix}Ear{sgn}{s2}", poly, ('x', sgn), ex + 0.00025, paper, tile=tile,
                  uvrot=math.pi / 2, uvoff=(0.31 * s2, 0.17))
        topf = [(-D / 2 + 0.0005, zb + H - 0.0003), (D / 2 - 0.0005, zb + H - 0.0003),
                (D / 2 - d1, zb + H - d1), (-D / 2 + d1, zb + H - d1)]
        sheet(f"{prefix}TopFlap{sgn}", topf, ('x', sgn), ex + 0.0005, paper, tile=tile, uvrot=math.pi, uvoff=(0.23, 0.41))
        botf = [(-D / 2 + 0.0005, zb + 0.0003), (D / 2 - 0.0005, zb + 0.0003),
                (D / 2 - d2, zb + d2), (-D / 2 + d2, zb + d2)]
        sheet(f"{prefix}BotFlap{sgn}", botf, ('x', sgn), ex + 0.00075, paper, thick=0.0003, tile=tile, uvoff=(0.57, 0.12))
        if tape:
            tw, th = 0.045, 0.019
            zt = zb + d2
            tp = [(-tw / 2, zt - th / 2), (tw / 2, zt - th / 2), (tw / 2, zt + th / 2), (-tw / 2, zt + th / 2)]
            sheet(f"{prefix}Tape{sgn}", tp, ('x', sgn), ex + 0.00105, TAPE(), thick=0.00005)
    # overlap seam on the back (+y) with hemmed edge
    zs = zb + H * 0.42
    sheet(prefix + "SeamLayer", [(-L / 2 + 0.0004, zs), (L / 2 - 0.0004, zs), (L / 2 - 0.0004, zb + H - 0.0004),
                                 (-L / 2 + 0.0004, zb + H - 0.0004)], ('y', 1), D / 2 + 0.00025, paper, tile=tile, uvoff=(0.4, 0.3))
    sheet(prefix + "SeamHem", [(-L / 2 + 0.0004, zs), (L / 2 - 0.0004, zs), (L / 2 - 0.0004, zs + 0.009),
                               (-L / 2 + 0.0004, zs + 0.009)], ('y', 1), D / 2 + 0.0005, paper, tile=tile)
    if tape:
        for xs in (-L * 0.3, L * 0.3):
            sheet(prefix + f"SeamTape{xs:.2f}", [(xs - 0.01, zs - 0.012), (xs + 0.01, zs - 0.012),
                                                 (xs + 0.01, zs + 0.03), (xs - 0.01, zs + 0.03)],
                  ('y', 1), D / 2 + 0.00085, TAPE(), thick=0.00005)
    # ribbon bands
    top_paper = zb + H
    tops = []
    sx, sy = band_shift
    if "x" in bands:   # runs along X: over top, down the folded ends, under bottom. width along Y.
        o_end, o_tb = 0.0013, 0.0002
        pts = rrect_path(-L / 2 - o_end - t / 2, L / 2 + o_end + t / 2, zb - o_tb - t / 2, top_paper + o_tb + t / 2, pr + 0.001)
        P = [Vector((a, sy, z)) for a, z in pts]
        sweep(prefix + "BandX", P, [Vector((0, 1, 0))] * len(P), w, t, rib_m, closed=True, nw=1)
    if "y" in bands:   # runs along Y, crosses over band X on the top and bottom
        o_side = 0.0009
        lift = t + 0.0001 if "x" in bands else 0.0
        pts = rrect_path(-D / 2 - o_side - t / 2, D / 2 + o_side + t / 2, zb - 0.0002 - t / 2, top_paper + 0.0002 + t / 2,
                         pr + 0.001, nside=48)
        P = []
        for a, z in pts:
            dd = abs(a - sy) - w / 2
            k = 1.0 if dd < 0 else max(0.0, 1 - dd / 0.004)
            k = k * k * (3 - 2 * k)
            if z > zb + H / 2: z += lift * k
            else: z -= lift * k
            P.append(Vector((sx, a, z)))
        sweep(prefix + "BandY", P, [Vector((1, 0, 0))] * len(P), w, t, rib_m, closed=True, nw=1)
    zcross = top_paper + 0.0002 + t + (t + 0.0001 if len(bands) == 2 else 0)
    if bow_kw is not None:
        def support(x, y):
            z = top_paper + 0.0002
            onx = "x" in bands and abs(y - sy) < w / 2 + 0.002
            ony = "y" in bands and abs(x - sx) < w / 2 + 0.002
            if onx: z += t + 0.00005
            if ony: z += t + 0.00015
            return z
        bow(prefix, (sx, sy), zcross, rib_m, w=w, t=t, support=support, **bow_kw)
    objs = [o for o in bpy.data.objects if o not in before]
    M = Matrix.Translation(Vector(loc)) @ Matrix.Rotation(rotz, 4, 'Z')
    for o in objs: o.matrix_world = M @ o.matrix_world
    return objs, loc[2] + zcross

_tape = {}
def TAPE():
    if "m" not in _tape or _tape["m"].name not in bpy.data.materials:
        _tape["m"] = xk.mat("Clear tape", (0.92, 0.92, 0.88), rough=0.18, alpha=0.12)
    return _tape["m"]

def satin(name, color):
    return xk.mat(name, color, rough=0.3, sheen=0.15, coat=0.1)

# ------------------------------------------------------------------ this model
def build():
    _tape.clear()
    paper = xk.image_mat("Wrapping paper - red snowflake", paper_snowflake(), rough=0.42, coat=0.15)
    rib = satin("Satin ribbon - gold", (0.50, 0.30, 0.05))
    wrapped_box("", 0.26, 0.20, 0.14, paper, rib, w=0.025,
                bow_kw=dict(loop_len=0.075, loop_h=0.034, loops=((0, 30), (180, 30)),
                            tails=((-58, 0.105), (-124, 0.095))))
