"""Set of five tin-plated steel Christmas cookie cutters: tree, star, gingerbread man, bell, stocking.
Reference: classic US tin-plate cutters (Ann Clark / R&M style) - ~0.3-0.4 mm tinned steel strip,
7/8-1 in (22-25 mm) deep, 3.5-4.5 in shapes, top edge curled outward into a ~3 mm rolled bead for
hand comfort and stiffness, sharp plain bottom cutting edge, ends joined with a small lapped, spot-welded seam."""
import math, bmesh
import numpy as np
import xk
from skimage import measure

META = dict(name="Tin Cookie Cutter Set", category="Christmas Baking",
            real_size="5 cutters, 92-115 mm tall shapes, 25 mm deep; set laid out ~330 x 250 mm",
            description="Five tin-plated steel cutters (tree, star, gingerbread man, bell, stocking) with "
                        "outward-rolled top bead, thin cutting edge and lapped spot-welded seam.",
            reference="Classic tin-plate cookie cutters: 0.35 mm tinned steel, 1 in deep, rolled top edge, lap-welded joint")

MM = 0.001
H = 25.0        # cutter depth (mm)
T = 0.35        # strip thickness (mm)
RB = 1.5        # rolled bead radius (mm)


# ---------------------------------------------------------------- 2D SDF helpers (mm)
def sd_poly(X, Y, P):
    P = np.asarray(P, float)
    d = (X - P[0, 0]) ** 2 + (Y - P[0, 1]) ** 2
    s = np.ones_like(X)
    n = len(P)
    for i in range(n):
        j = i - 1
        ex, ey = P[j, 0] - P[i, 0], P[j, 1] - P[i, 1]
        wx, wy = X - P[i, 0], Y - P[i, 1]
        t = np.clip((wx * ex + wy * ey) / (ex * ex + ey * ey), 0, 1)
        bx, by = wx - ex * t, wy - ey * t
        d = np.minimum(d, bx * bx + by * by)
        c1 = Y >= P[i, 1]; c2 = Y < P[j, 1]; c3 = ex * wy > ey * wx
        flip = (c1 & c2 & c3) | (~c1 & ~c2 & ~c3)
        s = np.where(flip, -s, s)
    return s * np.sqrt(d)


def seg_dist(X, Y, ax, ay, bx, by):
    abx, aby = bx - ax, by - ay
    t = np.clip(((X - ax) * abx + (Y - ay) * aby) / (abx * abx + aby * aby), 0, 1)
    return np.hypot(X - ax - t * abx, Y - ay - t * aby)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def sdf_tree(X, Y):
    tiers = [[(-46, -28), (46, -28), (0, 8)], [(-37, -6), (37, -6), (0, 30)], [(-27, 16), (27, 16), (0, 56)]]
    d = sd_poly(X, Y, [(-8, -48), (8, -48), (8, -26), (-8, -26)])
    for t in tiers:
        d = np.minimum(d, sd_poly(X, Y, t))
    return d - 1.2


def sdf_star(X, Y):
    pts = []
    for i in range(10):
        a = math.pi / 2 + i * math.pi / 5
        r = 52 if i % 2 == 0 else 22
        pts.append((r * math.cos(a), r * math.sin(a) - 4))
    return sd_poly(X, Y, pts) - 2.0


def sdf_man(X, Y):
    s = 0.82
    X, Y = X / s, Y / s
    head = np.hypot(X, Y - 40) - 21
    torso = seg_dist(X, Y, 0, 17, 0, -12) - 19.5
    d = smin(head, torso, 5)
    for k in (-1, 1):
        d = smin(d, seg_dist(X, Y, k * 16, 15, k * 43, 3) - 11, 6)
        d = smin(d, seg_dist(X, Y, k * 9, -14, k * 19, -51) - 12.5, 5)
    return d * s


def sdf_bell(X, Y):
    # half profile (x>=0) of a bell from lip to crown, mirrored
    half = [(44, -36), (40, -30), (32, -22), (28, -8), (26, 10), (22, 26), (14, 34), (0, 36)]
    P = half + [(-x, y) for (x, y) in reversed(half[:-1])]
    body = sd_poly(X, Y, P) - 1.5
    clapper = np.hypot(X, Y + 42) - 8
    loop = np.abs(np.hypot(X, Y - 44) - 7) - 3.0
    d = smin(body, clapper, 3)
    return smin(d, loop, 2.5)


def sdf_stocking(X, Y):
    cuff = sd_poly(X, Y, [(-26, 38), (22, 38), (22, 56), (-26, 56)]) - 2
    leg = seg_dist(X, Y, -3, 40, -6, -20) - 19
    foot = seg_dist(X, Y, -8, -28, 26, -34) - 15
    return smin(smin(leg, foot, 10), cuff, 2)


# ---------------------------------------------------------------- outline -> geometry
def outline(sdf, ext=70, h=0.4):
    xs = np.arange(-ext, ext + h, h)
    X, Y = np.meshgrid(xs, xs, indexing='ij')
    D = sdf(X, Y)
    cs = measure.find_contours(D, 0.0)
    c = max(cs, key=len)
    pts = c * h - ext                      # (x, y) in mm
    pts = pts[:-1] if np.allclose(pts[0], pts[-1]) else pts
    # resample uniformly ~1 mm
    seg = np.roll(pts, -1, 0) - pts
    L = np.hypot(seg[:, 0], seg[:, 1]); cum = np.concatenate([[0], np.cumsum(L)])
    n = max(80, int(cum[-1] / 1.0))
    out = []
    for t in np.linspace(0, cum[-1], n, endpoint=False):
        i = min(np.searchsorted(cum, t, side="right") - 1, len(L) - 1)
        out.append(pts[i] + seg[i] * ((t - cum[i]) / max(L[i], 1e-9)))
    p = np.array(out)
    # light smoothing (keeps the sharp folds of a real bent strip mostly)
    p = 0.5 * p + 0.25 * (np.roll(p, 1, 0) + np.roll(p, -1, 0))
    # ensure counter-clockwise
    area = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    if area < 0: p = p[::-1]
    return p


def normals(p):
    tng = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    tng /= np.linalg.norm(tng, axis=1)[:, None]
    return np.stack([tng[:, 1], -tng[:, 0]], 1)    # outward for CCW


def loft(bm, rings):
    """rings: list of (n,3) arrays forming closed loops; quads between consecutive rings."""
    vs = [[bm.verts.new(tuple(v)) for v in r] for r in rings]
    n = len(rings[0])
    for a, b in zip(vs, vs[1:]):
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((a[i], a[j], b[j], b[i]))
    return vs


def make_cutter(name, sdf, ox, oy, rot, metal):
    p = outline(sdf)
    nrm = normals(p)
    ca, sa = math.cos(rot), math.sin(rot)
    def place(xy):
        x = xy[:, 0] * ca - xy[:, 1] * sa + ox
        y = xy[:, 0] * sa + xy[:, 1] * ca + oy
        return x, y
    def ring(off, z):
        x, y = place(p + nrm * off)
        return np.stack([x, y, np.full(len(x), z)], 1) * MM
    bm = bmesh.new()
    zt = H - RB * 1.6
    # wall: outer face up, over the rolled bead (curled outward, ~300 deg), back down the inner face
    rings = [ring(T / 2, 0.15), ring(T / 2, zt)]
    cx, cz = T / 2 + RB, zt                      # curl centre (outward of the wall)
    for k in range(1, 15):
        a = math.pi - k * (math.radians(300) / 14)
        rr = RB + T / 2
        rings.append(ring(cx + rr * math.cos(a), cz + rr * math.sin(a)))
    for k in range(13, -1, -1):
        a = math.pi - k * (math.radians(300) / 14)
        rr = RB - T / 2
        rings.append(ring(cx + rr * math.cos(a), cz + rr * math.sin(a)))
    rings += [ring(-T / 2, zt), ring(-T / 2, 0.15), ring(0.0, 0.0)]   # inner face, then sharp cutting edge
    rings.append(ring(T / 2, 0.15))
    loft(bm, rings)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    xk.from_bmesh(name, bm, metal)
    # lapped seam tab: short doubled strip on the outside, spot-welded
    i0 = int(len(p) * 0.37)
    t = np.roll(p, -1, 0)[i0] - p[i0]; t /= np.linalg.norm(t)
    idx = []
    s = 0.0; i = i0
    while s < 7.0:
        idx.append(i % len(p)); s += np.linalg.norm(p[(i + 1) % len(p)] - p[i % len(p)]); i += 1
    sub = p[idx]; sn = nrm[idx]
    bm3 = bmesh.new()
    def r3(off, z):
        x, y = place(sub + sn * off)
        return [bm3.verts.new((a * MM, b * MM, z * MM)) for a, b in zip(x, y)]
    lo_o, lo_i = r3(T / 2 + 0.05, 0.6), r3(T / 2 + 0.05 + T, 0.6)
    hi_o, hi_i = r3(T / 2 + 0.05, zt - 0.6), r3(T / 2 + 0.05 + T, zt - 0.6)
    m = len(idx)
    for k in range(m - 1):
        bm3.faces.new((lo_i[k], lo_i[k + 1], hi_i[k + 1], hi_i[k]))
        bm3.faces.new((lo_o[k + 1], lo_o[k], hi_o[k], hi_o[k + 1]))
        bm3.faces.new((lo_o[k], lo_o[k + 1], lo_i[k + 1], lo_i[k]))
        bm3.faces.new((hi_o[k + 1], hi_o[k], hi_i[k], hi_i[k + 1]))
    for (a, b, c, d) in ((lo_o[0], lo_i[0], hi_i[0], hi_o[0]), (lo_i[-1], lo_o[-1], hi_o[-1], hi_i[-1])):
        bm3.faces.new((a, b, c, d))
    bmesh.ops.recalc_face_normals(bm3, faces=bm3.faces)
    tab = xk.from_bmesh(name + "_seam", bm3, metal, smooth=False)
    # two spot-weld dimples on the tab
    weld = xk.mat("Spot weld", (0.42, 0.40, 0.38), rough=0.55, metal=1.0)
    mid = sub[m // 2] + sn[m // 2] * (T / 2 + 0.05 + T)
    for z in (zt * 0.3, zt * 0.7):
        x, y = place(mid[None, :])
        xk.prim("uv_sphere", name + "_weld", weld, loc=(x[0] * MM, y[0] * MM, z * MM),
                radius=0.0011, segments=10, ring_count=6, scale=(1, 1, 1.15))


def build():
    tin = xk.mat("Tin-plated steel", (0.78, 0.78, 0.80), rough=0.22, metal=1.0)
    layout = [("Tree", sdf_tree, -105, 55, 0.10), ("Star", sdf_star, 5, 68, -0.18),
              ("GingerbreadMan", sdf_man, 112, 48, 0.12), ("Bell", sdf_bell, -62, -62, -0.08),
              ("Stocking", sdf_stocking, 60, -62, 0.15)]
    for nm, f, x, y, r in layout:
        make_cutter(nm, f, x, y, r, tin)
