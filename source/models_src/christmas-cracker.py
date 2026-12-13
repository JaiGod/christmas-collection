"""British Christmas cracker, 30 cm (12 in). Printed paper over a cardboard body tube, the paper is
crimped and twisted at both necks (radial pleats that tighten to the waist), tied with gold curling
ribbon with curled tails, the open ends flare back out and are pinking-cut. A green-foil band wraps the
middle with a die-cut foil star. Paper modelled with real thickness; ends are open and hollow."""
import math, bmesh
import numpy as np
from mathutils import Vector, Matrix
import xk

META = dict(name="Christmas Cracker", category="Table & Party",
            real_size="300 mm (12 in) long, 45 mm body diameter, 17 mm crimped necks",
            description="Traditional British Christmas cracker: red snowflake-printed paper, crimped and twisted necks tied "
                        "with gold curling ribbon, flared pinked ends and a green-foil band with a gold foil star.",
            reference="Standard 12 in (30 cm) UK Christmas crackers (e.g. Robin Reed / Pudding Lane 12\" crackers): "
                      "cardboard body tube ~45 mm, crimped necks, open flared ends")

L2 = 0.150      # half length
RB = 0.0225     # body radius
RW = 0.0085     # waist radius
RE = 0.0205     # end radius
ZB = 0.073      # end of body tube
ZW0, ZW1 = 0.094, 0.101  # cinched waist (ribbon)
SEG = 120


def radius(z):
    z = abs(z)
    if z <= ZB: return RB
    if z <= ZW0:
        t = (z - ZB) / (ZW0 - ZB)
        return RW + (RB - RW) * (0.5 + 0.5 * math.cos(math.pi * t))
    if z <= ZW1: return RW
    t = (z - ZW1) / (L2 - ZW1)
    return RW + (RE - RW) * (1 - (1 - t) ** 2.6)


def pleat(z):
    z = abs(z)
    if z <= ZB: return 0.0
    if z <= ZW0: t = (z - ZB) / (ZW0 - ZB); return 0.16 * t ** 1.3
    if z <= ZW1: return 0.10
    t = (z - ZW1) / (L2 - ZW1)
    return 0.16 * (1 - t) ** 1.6 + 0.035


def paper_tex():
    n = 512
    img = np.zeros((n, n, 4), np.float32); img[..., :3] = (0.50, 0.025, 0.035); img[..., 3] = 1
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    gold = np.array((0.80, 0.58, 0.22), np.float32)
    cream = np.array((0.93, 0.90, 0.82), np.float32)

    def flake(cx, cy, R, col):
        dx = (xx - cx + n / 2) % n - n / 2; dy = (yy - cy + n / 2) % n - n / 2
        r = np.hypot(dx, dy); a = np.arctan2(dy, dx) % (np.pi / 3)
        a = np.where(a > np.pi / 6, np.pi / 3 - a, a)
        lx = r * np.cos(a); ly = r * np.sin(a)
        d = np.where(lx < R, ly, np.hypot(lx - R, ly))
        ux, uy = math.cos(math.pi / 3), math.sin(math.pi / 3)
        bx = 0.55 * R
        t = np.clip((lx - bx) * ux + ly * uy, 0, 0.3 * R)
        d = np.minimum(d, np.hypot(lx - (bx + t * ux), ly - t * uy))
        cov = np.clip((R * 0.07 - d) / 1.0 + 0.5, 0, 1)[..., None]
        img[..., :3] = img[..., :3] * (1 - cov) + col * cov

    for (u, v, s, c) in ((0.25, 0.25, 0.11, cream), (0.75, 0.75, 0.11, cream), (0.75, 0.25, 0.06, gold), (0.25, 0.75, 0.06, gold)):
        flake(n * u, n * v, n * s, c)
    rng = np.random.default_rng(3)
    img[..., :3] *= (1 + 0.02 * rng.normal(0, 1, (n, n)).astype(np.float32))[..., None]
    np.clip(img, 0, 1, out=img)
    return img


def shell(name, zs, rfun, pfun, m, thick, pink=False, uv_scale=(4, 6)):
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    rows = []
    for zi, z in enumerate(zs):
        row = []
        for i in range(SEG + 1):
            th = 2 * math.pi * i / SEG
            twist = 0.0 if abs(z) < ZB else math.copysign(1, z) * (abs(z) - ZB) * 9.0
            r = rfun(z) * (1 + pfun(z) * math.cos(12 * th + twist))
            zz = z
            if pink and (zi == 0 or zi == len(zs) - 1):
                tooth = abs(((i * 30 / SEG) % 1.0) - 0.5) * 2   # 30 pinking teeth
                zz = z - math.copysign(1, z) * 0.0022 * tooth
            row.append((bm.verts.new((r * math.cos(th), r * math.sin(th), zz)) if i < SEG else None, th))
        row[-1] = (row[0][0], 2 * math.pi)
        rows.append(row)
    for a in range(len(rows) - 1):
        for i in range(SEG):
            f = bm.faces.new((rows[a][i][0], rows[a][i + 1][0], rows[a + 1][i + 1][0], rows[a + 1][i][0]))
            for lp, (ii, aa) in zip(f.loops, ((i, a), (i + 1, a), (i + 1, a + 1), (i, a + 1))):
                lp[uvl].uv = (ii / SEG * uv_scale[0], (zs[aa] + L2) / (2 * L2) * uv_scale[1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, m)
    if thick:
        md = o.modifiers.new("Solid", 'SOLIDIFY'); md.thickness = thick; md.offset = -1
    return o


def flat_strip(name, pts, ups, width, thick, m):
    """Ribbon: rectangular section swept through pts, width along ups."""
    bm = bmesh.new(); rows = []
    for i, p in enumerate(pts):
        p = Vector(p)
        t = (Vector(pts[min(i + 1, len(pts) - 1)]) - Vector(pts[max(i - 1, 0)])).normalized()
        u = Vector(ups[i]); u = (u - t * u.dot(t)).normalized(); nrm = t.cross(u)
        rows.append([bm.verts.new(p + u * (du * width) + nrm * (dn * thick))
                     for (du, dn) in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))])
    for r0, r1 in zip(rows, rows[1:]):
        for k in range(4):
            bm.faces.new((r0[k], r0[(k + 1) % 4], r1[(k + 1) % 4], r1[k]))
    bm.faces.new(list(reversed(rows[0]))); bm.faces.new(rows[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m)


def build():
    paper = xk.image_mat("Cracker paper", paper_tex(), rough=0.55, coat=0.15)
    foil = xk.mat("Gold foil board", (0.88, 0.66, 0.30), rough=0.22, metal=1.0)
    gfoil = xk.mat("Green foil board", (0.05, 0.32, 0.12), rough=0.25, metal=1.0)
    ribbon_m = xk.mat("Gold curling ribbon", (0.90, 0.70, 0.32), rough=0.18, metal=1.0)
    card = xk.mat("Card tube edge", (0.55, 0.42, 0.28), rough=0.85)
    parts = []

    # outer paper: body + crimped necks + flared ends (open, hollow, 0.3 mm)
    zs = []
    z = -L2
    while z < L2 - 1e-9:
        step = 0.006 if abs(z) < ZB - 0.006 else 0.0018
        zs.append(z); z += step
    zs.append(L2)
    parts.append(shell("Cracker paper", zs, radius, pleat, paper, 0.0003, pink=True, uv_scale=(3, 6)))

    # gold foil band (thin board wrapped round the middle, small overlap seam)
    bz = [(-0.031 + 0.062 * i / 20) for i in range(21)]
    band = shell("Foil band", bz, lambda z: RB + 0.0004, lambda z: 0.0, gfoil, 0.00025)
    parts.append(band)
    # band rolled edges (slight bead where foil board is folded over)
    for s in (-1, 1):
        e = xk.prim("torus", "Foil band edge", foil, loc=(0, 0, s * 0.031), major_radius=RB + 0.0004,
                    minor_radius=0.00045, major_segments=SEG, minor_segments=8)
        parts.append(e)

    # die-cut foil star on the band (5-point, 26 mm, embossed thickness 0.5 mm, follows the curve)
    bm = bmesh.new()
    pts2 = []
    for k in range(10):
        a = math.pi / 2 + k * math.pi / 5
        r = 0.013 if k % 2 == 0 else 0.0055
        pts2.append((r * math.cos(a), r * math.sin(a)))
    top, bot = [], []
    for (x, y) in pts2 + [(0, 0)]:
        pass
    c_out = []; c_in = []
    for (x, y) in pts2:
        th = x / (RB + 0.0007)     # wrap round the cylinder
        for rr, lst in ((RB + 0.0007, c_in), (RB + 0.0013, c_out)):
            lst.append(bm.verts.new((rr * math.cos(th - math.pi / 2), rr * math.sin(th - math.pi / 2), y)))
    # put star facing -Y (towards default view); centre verts for fan
    cin = bm.verts.new((0, -(RB + 0.0007), 0)); cout = bm.verts.new((0, -(RB + 0.0016), 0))
    for k in range(10):
        bm.faces.new((cout, c_out[k], c_out[(k + 1) % 10]))
        bm.faces.new((cin, c_in[(k + 1) % 10], c_in[k]))
        bm.faces.new((c_in[k], c_in[(k + 1) % 10], c_out[(k + 1) % 10], c_out[k]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    parts.append(xk.from_bmesh("Foil star", bm, foil, smooth=False))

    # cardboard tube edges visible through the paper at the shoulders are not visible -> none.
    # ribbon ties at both necks: 5 mm curling ribbon wrapped twice + knot + curled tails
    for s in (-1, 1):
        zc = s * (ZW0 + ZW1) / 2
        rr = RW * 1.10 + 0.0004
        for k, dz in enumerate((-0.0012, 0.0012)):
            pts = []; ups = []
            for i in range(49):
                a = 2 * math.pi * i / 48 + k * 0.4
                pts.append((rr * math.cos(a), rr * math.sin(a), zc + dz + 0.0003 * math.sin(a)))
                ups.append((0, 0, 1))
            pts[-1] = (pts[0][0] * 1.001, pts[0][1] * 1.001, pts[0][2] + 0.0004)
            parts.append(flat_strip("Ribbon wrap", pts, ups, 0.005, 0.00012, ribbon_m))
        # knot at the top of the neck
        up = Vector((-1, 0, 0)); front = Vector((0, -1, 0)); along = Vector((0, 0, 1))
        knot = up * (rr + 0.0016) + along * zc
        kn = xk.prim("uv_sphere", "Ribbon knot", ribbon_m, loc=knot, radius=1, segments=16, ring_count=10)
        kn.scale = (0.0028, 0.0034, 0.0030)
        parts.append(kn)
        # two curled tails: tight helical curls (as made by drawing ribbon over a blade) falling over the front
        for side in (-1, 1):
            d = (front * 0.75 - up * 0.45 + along * side * s * 0.0 + along * side * 0.55).normalized()
            ax1 = d.cross(Vector((0, 1, 0)) if abs(d.y) < 0.9 else Vector((1, 0, 0))).normalized()
            ax2 = d.cross(ax1).normalized()
            pts = []; ups = []
            n = 110
            for i in range(n):
                t = i / (n - 1)
                ang = t * 3.2 * 2 * math.pi
                rad = 0.0032 * min(1.0, t * 4)
                c = knot + d * (0.034 * t) + front * 0.004 * math.sin(math.pi * t)
                off = ax1 * math.cos(ang) + ax2 * math.sin(ang)
                pts.append(tuple(c + off * rad)); ups.append(tuple(d))
            parts.append(flat_strip("Ribbon tail", pts, ups, 0.0048, 0.00012, ribbon_m))

    # lay the cracker on its side along X, resting on Z=0
    rot = Matrix.Rotation(math.radians(90), 4, 'Y')
    import bpy
    bpy.context.view_layer.update()
    for o in parts:
        o.matrix_world = rot @ o.matrix_world
    import bpy
    bpy.context.view_layer.update()
    xk.parent_all("ChristmasCracker")
    dg = bpy.context.evaluated_depsgraph_get()
    mn = 1e9
    for o in parts:
        oe = o.evaluated_get(dg)
        for v in oe.to_mesh().vertices:
            mn = min(mn, (o.matrix_world @ v.co).z)
        oe.to_mesh_clear()
    root = bpy.data.objects["ChristmasCracker"]
    root.location.z = -mn
