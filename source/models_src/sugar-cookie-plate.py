"""Plate of decorated cut-out sugar cookies.
Reference: 10.5 in (267 mm) white stoneware dinner plate; rolled sugar cookies cut with standard 3-3.5 in
(75-90 mm) tree / star / bell cutters, ~6 mm thick, lightly golden edges, flooded royal icing (~1.5 mm)
inset ~2.5 mm from the edge, piped details, nonpareil and jimmy sprinkles."""
import math, bmesh, bpy
import numpy as np
from mathutils import Vector
import xk

META = dict(name="Sugar Cookie Plate", category="Food & Treats",
            real_size="267 mm plate; cookies 75-90 mm, 6 mm thick",
            description="White dinner plate with iced cut-out sugar cookies (trees, stars, bells) with royal icing, piping and sprinkles.",
            reference="Rolled sugar cookies with standard 3-3.5 in Christmas cutters and flood royal icing on a 10.5 in dinner plate")

RNG = np.random.default_rng(12)

# ------------------------------------------------------------ 2D outlines (metres, centred)
def resample(pts, n):
    pts = np.array(pts, float)
    seg = np.roll(pts, -1, 0) - pts
    L = np.hypot(seg[:, 0], seg[:, 1]); cum = np.concatenate([[0], np.cumsum(L)])
    out = []
    for t in np.linspace(0, cum[-1], n, endpoint=False):
        i = np.searchsorted(cum, t, side="right") - 1
        f = (t - cum[i]) / L[i]
        out.append(pts[i] + seg[i] * f)
    return np.array(out)

def smooth_poly(pts, it=2, k=0.25):
    p = np.array(pts, float)
    for _ in range(it):                                         # Chaikin rounding = cutter-softened corners
        q = []
        for a, b in zip(p, np.roll(p, -1, 0)):
            q += [a * (1 - k) + b * k, a * k + b * (1 - k)]
        p = np.array(q)
    return p

def star(size):
    pts = []
    for i in range(10):
        a = math.pi / 2 + i * math.pi / 5
        r = size / 2 if i % 2 == 0 else size / 2 * 0.45
        pts.append((r * math.cos(a), r * math.sin(a)))
    return smooth_poly(pts, 2, 0.12)

def tree(size):
    h = size; w = size * 0.80
    right = [(0.09, -0.50), (0.09, -0.33), (0.50, -0.33), (0.22, -0.05), (0.40, -0.05),
             (0.16, 0.20), (0.30, 0.20), (0.0, 0.50)]
    right = [(x * w, y * h) for x, y in right]
    left = [(-x, y) for x, y in reversed(right[:-1])]
    return smooth_poly(right + left, 2, 0.12)

def bell(size):
    h = size; pts = []
    # right half profile: crown loop -> shoulder -> flared lip -> clapper
    prof = [(0.0, 0.50), (0.07, 0.49), (0.10, 0.43), (0.12, 0.38), (0.20, 0.33), (0.25, 0.22), (0.27, 0.05),
            (0.30, -0.15), (0.38, -0.28), (0.44, -0.36), (0.42, -0.40), (0.14, -0.38), (0.11, -0.45), (0.0, -0.50)]
    right = [(x * h, y * h) for x, y in prof]
    left = [(-x, y) for x, y in reversed(right[1:-1])]
    pts = right + left
    return smooth_poly(pts, 2, 0.2)

def offset(poly, d):
    """Inward miter offset of a CCW polygon (positive d shrinks)."""
    p = np.array(poly)
    n = len(p); out = []
    area = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    s = 1 if area > 0 else -1
    for i in range(n):
        a, b, c = p[i - 1], p[i], p[(i + 1) % n]
        e1 = b - a; e2 = c - b
        n1 = s * np.array([-e1[1], e1[0]]) / (np.hypot(*e1) + 1e-12)
        n2 = s * np.array([-e2[1], e2[0]]) / (np.hypot(*e2) + 1e-12)
        m = n1 + n2; ml = np.hypot(*m)
        if ml < 1e-9: m = n1; ml = 1
        m = m / ml
        cosh = max(0.35, float(np.dot(m, n1)))
        out.append(b + m * d / cosh)
    return np.array(out)

def point_in(poly, x, y):
    inside = False; n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-15) + x1:
            inside = not inside
    return inside

# ------------------------------------------------------------ solids
def slab(name, poly, z0, h, m, dome=0.0, bev=0.0015, seg=3):
    """Extruded outline. Top face is fan-triangulated from an inner grid so it can dome (icing)."""
    bm = bmesh.new()
    rings = []
    loops = 6 if dome else 1
    # bottom
    bot = [bm.verts.new((x, y, z0)) for x, y in poly]
    bm.faces.new(list(reversed(bot)))
    top = [bm.verts.new((x, y, z0 + h)) for x, y in poly]
    n = len(poly)
    for i in range(n):
        bm.faces.new((bot[i], bot[(i + 1) % n], top[(i + 1) % n], top[i]))
    if dome:
        # concentric shrinking rings to let icing surface tension dome the middle
        prev = top
        c = np.mean(poly, 0)
        for k in range(1, loops):
            f = 1 - k / loops
            ring = []
            for (x, y) in poly:
                px, py = c[0] + (x - c[0]) * f, c[1] + (y - c[1]) * f
                ring.append(bm.verts.new((px, py, z0 + h + dome * (1 - f ** 2) ** 0.5)))
            for i in range(n):
                bm.faces.new((prev[i], prev[(i + 1) % n], ring[(i + 1) % n], ring[i]))
            prev = ring
        ctr = bm.verts.new((c[0], c[1], z0 + h + dome))
        for i in range(n):
            bm.faces.new((prev[i], prev[(i + 1) % n], ctr))
    else:
        bm.faces.new(top)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, m)
    if bev:
        xk.bevel(o, bev, seg, 50)
    return o

def sprinkles(name, poly, zfun, count, kind, mats, size):
    bm = bmesh.new()
    minx, miny = poly.min(0); maxx, maxy = poly.max(0)
    placed = 0; tries = 0
    groups = {i: [] for i in range(len(mats))}
    while placed < count and tries < count * 40:
        tries += 1
        x, y = RNG.uniform(minx, maxx), RNG.uniform(miny, maxy)
        if not point_in(poly, x, y): continue
        mi = int(RNG.integers(len(mats)))
        z = zfun(x, y)
        if kind == "nonpareil":
            r = size * RNG.uniform(0.8, 1.1)
            res = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=r)
            vs = res["verts"]
            bmesh.ops.translate(bm, verts=vs, vec=(x, y, z + r * 0.6))
        else:  # jimmy: short rod with rounded ends, lying flat at a random angle
            L = size * RNG.uniform(5, 7); r = size
            res = bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=r, radius2=r, depth=L)
            vs = res["verts"]
            a = RNG.uniform(0, math.pi)
            from mathutils import Matrix
            bmesh.ops.rotate(bm, verts=vs, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, 'Y'))
            bmesh.ops.rotate(bm, verts=vs, cent=(0, 0, 0), matrix=Matrix.Rotation(a, 3, 'Z'))
            bmesh.ops.translate(bm, verts=vs, vec=(x, y, z + r * 0.8))
        groups[mi] += list({f for v in vs for f in v.link_faces})
        placed += 1
    me = bpy.data.meshes.new(name)
    for m in mats: me.materials.append(m)
    for mi, fs in groups.items():
        for f in fs: f.material_index = mi
    bm.to_mesh(me); bm.free()
    o = xk.link(bpy.data.objects.new(name, me)); xk.shade_smooth(o)
    return o

def dots(name, pts, z, r, m):
    bm = bmesh.new()
    for x, y in pts:
        res = bmesh.ops.create_uvsphere(bm, u_segments=8, v_segments=5, radius=r)
        bmesh.ops.scale(bm, verts=res["verts"], vec=(1, 1, 0.6))
        bmesh.ops.translate(bm, verts=res["verts"], vec=(x, y, z + r * 0.25))
    return xk.from_bmesh(name, bm, m)

def piping(name, pts, z, r, m, closed=False):
    p3 = [(x, y, z + r * 0.6) for x, y in pts]
    o = xk.tube(name, p3, r, m, res=3, closed=closed, bevel_res=2)
    o.scale.z = 0.7
    o.location.z = (z + r * 0.6) * 0.3
    return o

# ------------------------------------------------------------ build
def build():
    # ---- plate: 267 mm stoneware with foot ring, well, sloped rim, rolled edge
    R = 0.1335
    prof = [(0.000, 0.0055), (0.070, 0.0055), (0.074, 0.0040), (0.076, 0.0000), (0.080, 0.0000), (0.082, 0.0040),
            (0.100, 0.0080), (0.125, 0.0175), (0.1325, 0.0215), (R, 0.0230), (0.1325, 0.0252), (0.130, 0.0255),
            (0.122, 0.0225), (0.100, 0.0115), (0.096, 0.0093), (0.092, 0.0090), (0.0, 0.0090)]
    glaze = xk.mat("Glazed stoneware", (0.80, 0.79, 0.76), rough=0.18, coat=0.6)
    plate = xk.lathe("Plate", prof, glaze, segments=128)
    floor = 0.0090

    dough = xk.mat("Baked sugar cookie", (0.80, 0.60, 0.34), rough=0.75, sss=0.1)
    edge = xk.mat("Cookie golden edge", (0.68, 0.45, 0.20), rough=0.8)
    white = xk.mat("Royal icing white", (0.92, 0.91, 0.88), rough=0.45)
    green = xk.mat("Royal icing green", (0.08, 0.38, 0.14), rough=0.4)
    red = xk.mat("Royal icing red", (0.62, 0.04, 0.05), rough=0.4)
    yellow = xk.mat("Royal icing yellow", (0.90, 0.68, 0.12), rough=0.4)
    sky = xk.mat("Royal icing pale blue", (0.55, 0.72, 0.85), rough=0.4)
    sp_red = xk.mat("Sprinkle red", (0.75, 0.03, 0.04), rough=0.3, coat=0.5)
    sp_grn = xk.mat("Sprinkle green", (0.05, 0.45, 0.12), rough=0.3, coat=0.5)
    sp_wht = xk.mat("Sprinkle white", (0.95, 0.95, 0.93), rough=0.3, coat=0.5)
    sp_gold = xk.mat("Sugar pearl gold", (0.85, 0.65, 0.30), rough=0.25, metal=0.8)

    CH = 0.0060   # cookie thickness
    IH = 0.0013   # flood icing thickness

    # (shape, size, x, y, rot, z-stack, tilt, style)
    layout = [
        ("tree", 0.086, -0.038, 0.037, 0.20, 0, "green"),
        ("star", 0.080, 0.040, 0.038, -0.25, 0, "yellow"),
        ("bell", 0.076, 0.040, -0.039, 0.30, 0, "red"),
        ("star", 0.078, -0.041, -0.038, 0.45, 0, "white"),
        ("bell", 0.074, -0.004, 0.004, -0.55, 1, "blue"),
    ]
    for idx, (shape, size, cx, cy, rot, lvl, style) in enumerate(layout):
        poly = {"tree": tree, "star": star, "bell": bell}[shape](size)
        poly = resample(poly, 72 if shape != "star" else 80)
        ca, sa = math.cos(rot), math.sin(rot)
        poly = np.array([(x * ca - y * sa + cx, x * sa + y * ca + cy) for x, y in poly])
        z0 = floor + lvl * 0.0094
        tag = f"{shape}{idx}"
        # cookie: golden lower band + paler top (baked cookies brown from the tray up)
        slab(f"Cookie_{tag}_base", poly, z0, CH * 0.35, edge, bev=0.0012, seg=2)
        slab(f"Cookie_{tag}", poly, z0 + CH * 0.30, CH * 0.70, dough, bev=0.0016, seg=3)
        ztop = z0 + CH
        inner = offset(poly, 0.0026)
        col = {"green": green, "yellow": yellow, "red": red, "white": white, "blue": sky}[style]
        slab(f"Icing_{tag}", inner, ztop - 0.0002, IH, col, dome=0.0006, bev=0.0006, seg=2)
        zi = ztop + IH + 0.0002
        if style == "green":
            # piped white garlands across the tree + nonpareils
            for yy, hw in ((-0.20, 0.27), (0.07, 0.18)):
                pts = [(-hw * size + t * 2 * hw * size, yy * size - 0.006 * math.sin(math.pi * t)) for t in np.linspace(0, 1, 9)]
                pts = [(x * ca - y * sa + cx, x * sa + y * ca + cy) for x, y in pts]
                piping(f"Garland_{tag}_{yy}", pts, zi + 0.0001, 0.0007, white)
            sprinkles(f"Sprinkles_{tag}", offset(inner, 0.002), lambda x, y: zi, 34, "nonpareil", [sp_red, sp_wht, sp_gold], 0.0007)
            # star topper dot
            tx, ty = 0, size * 0.40
            dots(f"Topper_{tag}", [(tx * ca - ty * sa + cx, tx * sa + ty * ca + cy)], zi, 0.0028, yellow)
        elif style == "yellow":
            piping(f"Outline_{tag}", [tuple(p) for p in offset(poly, 0.0024)[::2]], ztop, 0.0008, white, closed=True)
            sprinkles(f"Sprinkles_{tag}", offset(inner, 0.002), lambda x, y: zi, 26, "nonpareil", [sp_wht, sp_gold], 0.0007)
        elif style == "red":
            # white piped rim band near the lip + gold pearl clapper
            lip = [(t, -0.30 + 0.06 * (t / 0.36) ** 2) for t in np.linspace(-0.33, 0.33, 11)]
            pts = [(x * size * ca - y * size * sa + cx, x * size * sa + y * size * ca + cy) for x, y in lip]
            piping(f"Band_{tag}", pts, zi, 0.0009, white)
            tx, ty = 0, -size * 0.43
            dots(f"Clapper_{tag}", [(tx * ca - ty * sa + cx, tx * sa + ty * ca + cy)], zi, 0.0030, sp_gold)
            sprinkles(f"Sprinkles_{tag}", offset(inner, 0.003), lambda x, y: zi, 18, "jimmy", [sp_grn, sp_wht], 0.0006)
        elif style == "white":
            sprinkles(f"Sprinkles_{tag}", offset(inner, 0.0015), lambda x, y: zi, 30, "jimmy", [sp_red, sp_grn], 0.0006)
        elif style == "blue":
            piping(f"Outline_{tag}", [tuple(p) for p in offset(poly, 0.0024)[::2]], ztop, 0.0008, white, closed=True)
            sprinkles(f"Sprinkles_{tag}", offset(inner, 0.002), lambda x, y: zi, 30, "nonpareil", [sp_wht], 0.0006)
