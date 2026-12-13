"""Scandinavian straw star (halmstjärna) — 8-point star of split, flattened rye straw.
Construction: four bundles of two flat straws each laid as a long + cross and a shorter x cross,
held by red cotton thread woven over/under the arms in two rings round the centre, each arm-pair
whipped near its point, ends cut to V points, red thread hanging loop."""
import math, bmesh
import numpy as np
import xk

META = dict(name="Straw Star Ornament", category="Tree Ornaments", real_size="100 mm point to point, ~3 mm thick",
            description="Swedish 8-point woven straw star: flattened split straws in a long + and short x cross, "
                        "bound with red cotton thread woven round the centre and whipped at each arm, with a red thread hanger.",
            reference="Traditional Swedish halmstjärna / Skansen-style straw star ornaments (typically 8-12 cm, red thread binding)")

mm = 0.001

def straw_texture(w=64, h=512):
    rng = np.random.default_rng(7)
    base = np.array([0.80, 0.60, 0.28])
    # fine longitudinal fibres along v (length)
    cols = rng.normal(0, 1, w)
    cols = np.convolve(cols, np.ones(3) / 3, mode="same")
    shade = 1.0 + 0.09 * cols[None, :] + 0.04 * rng.normal(0, 1, (h, 1))
    # node/joint darkening bands occasionally along length
    v = np.linspace(0, 1, h)[:, None]
    shade *= 1.0 - 0.12 * np.exp(-((v - 0.31) / 0.01) ** 2) - 0.1 * np.exp(-((v - 0.77) / 0.012) ** 2)
    img = np.ones((h, w, 4), np.float32)
    for c in range(3):
        img[..., c] = np.clip(base[c] * shade, 0, 1)
    # glossy centre stripe slightly lighter
    u = np.linspace(-1, 1, w)[None, :]
    img[..., :3] *= (1.0 + 0.08 * np.exp(-(u / 0.35) ** 2))[..., None]
    return np.clip(img, 0, 1)

def strip(name, m, R, tip, y0, y1, W, t, angle, z):
    """Flat straw strip across the full star: x from -R..R, y from 0..side*w, V-cut points meeting
    the bundle centre line. Slight convex crown across width like real flattened straw."""
    bm = bmesh.new()
    nx = 24
    rows = []
    for j, fy in enumerate((0.0, 0.5, 1.0)):
        y = y0 + (y1 - y0) * fy
        crown = 0.25 * t * math.sin(math.pi * fy)
        row_b, row_t = [], []
        for i in range(nx + 1):
            fx = i / nx
            # x shrinks toward outer edge so the end becomes a point
            xr = R - tip * abs(y) / (W / 2)
            x = -xr + 2 * xr * fx
            row_b.append(bm.verts.new((x, y, z + crown * 0.3)))
            row_t.append(bm.verts.new((x, y, z + t + crown)))
        rows.append((row_b, row_t))
    uvl = bm.loops.layers.uv.new("UVMap")
    faces = []
    for j in range(2):
        b0, t0 = rows[j]; b1, t1 = rows[j + 1]
        for i in range(nx):
            faces.append(bm.faces.new((t0[i], t0[i + 1], t1[i + 1], t1[i])))
            faces.append(bm.faces.new((b0[i], b1[i], b1[i + 1], b0[i + 1])))
    # edges
    for (b, tt) in (rows[0], rows[2]):
        for i in range(nx):
            faces.append(bm.faces.new((b[i], b[i + 1], tt[i + 1], tt[i])))
    for i in (0, nx):
        col = [rows[j][0][i] for j in range(3)] + [rows[j][1][i] for j in reversed(range(3))]
        faces.append(bm.faces.new(col))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        for l in f.loops:
            co = l.vert.co
            l[uvl].uv = ((co.y - y0) / (y1 - y0), (co.x + R) / (2 * R))
    bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=__import__("mathutils").Matrix.Rotation(angle, 3, 'Z'))
    o = xk.from_bmesh(name, bm, m, smooth=False)
    return o

def build():
    straw = xk.image_mat("Straw", straw_texture(), rough=0.42, coat=0.15)
    thread = xk.mat("Red cotton thread", (0.42, 0.012, 0.018), rough=0.8, sheen=0.15)
    w, t = 3.3 * mm, 0.45 * mm
    NS = 3  # flattened straws per bundle
    gap = 0.15 * mm
    Rl, Rs = 50 * mm, 37 * mm
    layers = [(0, Rl), (math.pi / 2, Rl), (math.pi / 4, Rs), (3 * math.pi / 4, Rs)]
    # stack: + cross underneath, x cross on top (as laid by hand)
    zs = []
    for k, (ang, R) in enumerate(layers):
        z = k * (t + 0.12 * mm)
        zs.append(z)
        W = NS * w
        for si in range(NS):
            y0 = -W / 2 + si * w + gap / 2
            y1 = y0 + w - gap
            strip(f"Straw_{k}_{si}", straw, R, 9 * mm if R == Rl else 7 * mm, y0, y1, W, t, ang, z)
    ztop = zs[-1] + t + 0.4 * mm
    zbot = -0.4 * mm
    zmid = (ztop + zbot) / 2
    rt = 0.33 * mm
    # woven centre rings: thread passes over one arm, under the next (8 arms per round)
    arm_angles = sorted([a for a, _ in layers] + [a + math.pi for a, _ in layers])
    for ring, (rr, phase) in enumerate(((11.5 * mm, 0), (14.0 * mm, 1), (16.5 * mm, 0))):
        pts = []
        n = 64
        for i in range(n):
            a = 2 * math.pi * i / n
            # arm index nearest
            k = int(round(a / (math.pi / 4))) % 8
            da = (a - k * math.pi / 4 + math.pi) % (2 * math.pi) - math.pi
            over = (k + phase) % 2 == 0
            # height: hugs top or bottom near arm, crosses through gap between arms
            f = max(0.0, 1 - abs(da) / (math.pi / 8))
            f = f * f * (3 - 2 * f)
            zz = zmid + (ztop - zmid if over else zbot - zmid) * f
            # pinch radius slightly onto the arm edge
            pts.append((rr * math.cos(a), rr * math.sin(a), zz))
        xk.tube(f"CentreBinding_{ring}", pts, rt, thread, res=4, closed=True, bevel_res=2)
    # whipping near each point: 3 tight turns round the paired straws
    import mathutils
    for (ang, R) in layers:
        for sgn in (1, -1):
            d = (R - (13 if R == Rl else 11) * mm) * sgn
            k = layers.index((ang, R))
            z0, z1 = zs[k] - 0.35 * mm, zs[k] + t + 0.35 * mm
            hw = NS * w / 2 + 0.35 * mm
            pts = []
            turns = 3
            for i in range(turns * 4 + 1):
                ph = i % 4
                yy = [hw, hw, -hw, -hw][ph]
                zz = [z1, z0, z0, z1][ph]
                pts.append((d + sgn * (i / 4) * 0.75 * mm, yy * (0.92 if ph in (0, 3) else 0.92), zz))
            M = mathutils.Matrix.Rotation(ang, 3, 'Z')
            pts = [tuple(M @ mathutils.Vector(p)) for p in pts]
            xk.tube(f"Whip_{k}_{sgn}", pts, rt, thread, res=3, closed=False, bevel_res=2)
    # hanging loop: tied round the top (+Y) arm whipping, rising ~45 mm
    ty = Rl - 13 * mm
    loop = [(0, ty - 0.5 * mm, ztop - 0.1 * mm), (0, ty + 1.5 * mm, ztop + 1.0 * mm), (-6 * mm, Rl + 8 * mm, zmid + 0.5 * mm),
            (-7 * mm, Rl + 18 * mm, zmid), (0, Rl + 26 * mm, zmid), (7 * mm, Rl + 18 * mm, zmid),
            (6 * mm, Rl + 8 * mm, zmid - 0.5 * mm), (0, ty + 1.5 * mm, zbot - 1.0 * mm), (0, ty - 0.5 * mm, zbot + 0.1 * mm)]
    xk.tube("HangingLoop", loop, rt, thread, res=8, closed=False, bevel_res=2)
    # knot at the arm
    xk.prim("uv_sphere", "Knot", thread, loc=(0, ty + 1.2 * mm, ztop + 0.5 * mm), radius=0.9 * mm, segments=10, ring_count=6)
    # stand the star upright as it hangs: rotate everything so star plane is XZ, bottom point on Z=0
    root = xk.parent_all("StrawStar")
    root.rotation_euler = (math.pi / 2, 0, 0)
    root.location = (0, 0, Rl)
