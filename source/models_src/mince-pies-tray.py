"""Six British mince pies with star-shaped pastry lids, dusted with icing sugar, on a wire cooling rack.
Reference: home-made mince pies baked in a 12-hole shallow bun / jam-tart tin: about 68-72 mm across the
top, 50 mm across the base and 20-25 mm deep. Shortcrust case with a crimped rim, filled with dark mincemeat
(raisins, currants, sultanas, candied peel, suet) and topped with a 5-point star cut from rolled pastry, so
the filling shows between the points. Cooling rack: chromed steel wire, approx. 32 x 22 cm, a 4 mm perimeter
rod, closely spaced 2 mm wires on top, support rods beneath and two bent wire legs giving ~2 cm clearance."""
import math, random
import bpy, bmesh
import numpy as np
from mathutils import Vector, Matrix
from scipy import ndimage
import xk

META = dict(name="Mince Pies on a Cooling Rack", category="Christmas Food",
            real_size="Pies approx. 70 mm across x 24 mm tall; rack 324 x 224 mm, 23 mm high; overall height 48 mm",
            description="Six British mince pies with fluted shortcrust cases, crimped rims and 5-point star "
                        "pastry lids, dark glossy mincemeat showing between the points, all dusted with icing "
                        "sugar and cooling on a chromed wire rack with support rods and bent wire legs.",
            reference="Traditional British star-topped mince pies (12-hole bun tin size) on a 32 x 22 cm cooling rack")

random.seed(5)
rng = np.random.default_rng(5)

# rack
RL, RWD = 0.160, 0.110        # half length / half width of the frame (centre of rod)
FR = 0.002                    # frame rod radius
WR = 0.001                    # top wire radius
SR = 0.0014                   # support rod radius
ZF = 0.0200                   # frame rod centre height
ZW = ZF + FR + WR - 0.0004    # top wires sit on (welded to) the frame
TOP = ZW + WR                 # top of the rack
# pie
RT, RBOT, DEPTH = 0.034, 0.0255, 0.021
RIM_IN = 0.0305
ZFILL = 0.0175                # mincemeat level in the case (relative to pie bottom)


def fbm(h, w, scales, amps, seed=0):
    r = np.random.default_rng(seed); out = np.zeros((h, w), np.float32)
    for s, a in zip(scales, amps):
        g = r.standard_normal((s, max(2, s * w // h + 1))).astype(np.float32)
        out += a * ndimage.zoom(g, (h / g.shape[0], w / g.shape[1]), order=3, mode='grid-wrap')[:h, :w]
    out -= out.min(); out /= out.max(); return out


# ---------------------------------------------------------------- star outline
def star_outline(R=0.0315, ri=0.0140, n=5, iters=2):
    pts = []
    for i in range(2 * n):
        a = math.pi / 2 + math.pi * i / n
        r = R if i % 2 == 0 else ri
        pts.append((r * math.cos(a), r * math.sin(a)))
    for _ in range(iters):          # Chaikin corner cutting: rounded tips like a cut-and-baked pastry star
        new = []
        for i in range(len(pts)):
            p, q = pts[i], pts[(i + 1) % len(pts)]
            new.append((0.8 * p[0] + 0.2 * q[0], 0.8 * p[1] + 0.2 * q[1]))
            new.append((0.2 * p[0] + 0.8 * q[0], 0.2 * p[1] + 0.8 * q[1]))
        pts = new
    return pts


def offset(pts, d):
    """inward offset of a closed CCW outline by d (simple vertex-normal offset, fine for small d)."""
    out = []
    n = len(pts)
    for i in range(n):
        p0, p1, p2 = Vector(pts[i - 1]), Vector(pts[i]), Vector(pts[(i + 1) % n])
        t = (p2 - p0).normalized()
        nrm = Vector((-t.y, t.x))           # left normal = inward for CCW
        out.append(tuple(p1 + nrm * d))
    return out


# ---------------------------------------------------------------- textures
TE = 0.036   # texture half-extent around one pie (metres)

def _grid(N):
    xs = (np.arange(N) + 0.5) / N * 2 * TE - TE
    return np.meshgrid(xs, xs)

def pastry_col(N, seed):
    n = fbm(N, N, (6, 24, 96), (1, .6, .4), seed=seed)
    gold = np.array([0.80, 0.50, 0.17]); brown = np.array([0.60, 0.31, 0.08])
    t = np.clip(n * 1.3 - 0.35, 0, 1)[..., None]
    col = gold * (1 - t) + brown * t
    # tiny darker blisters / flecks from the egg wash
    fl = ndimage.gaussian_filter((np.random.default_rng(seed).random((N, N)) > 0.994).astype(np.float32), 0.8)
    col *= (1 - np.clip(fl * 3, 0, 0.35))[..., None]
    return col

def sugar(col, N, seed, amount):
    rr = np.random.default_rng(seed)
    veil = fbm(N, N, (5, 20), (1, .5), seed=seed + 1)
    dens = np.clip(amount * (0.55 + 0.9 * veil), 0, 1)
    grains = ndimage.gaussian_filter((rr.random((N, N)) < dens * 0.35).astype(np.float32), 0.6)
    w = np.clip(dens * 0.22 + grains * 1.1, 0, 0.9)[..., None]
    return col * (1 - w) + np.array([0.97, 0.96, 0.94]) * w

def lid_texture(name, seed):
    N = 512
    X, Y = _grid(N)
    col = pastry_col(N, seed)
    # browner edges of the star (thin pastry colours faster at the cut edge)
    poly = star_outline()
    inside = np.zeros_like(X, bool)
    for i in range(len(poly)):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % len(poly)]
        c = ((y1 > Y) != (y2 > Y)) & (X < (x2 - x1) * (Y - y1) / (y2 - y1 + 1e-12) + x1)
        inside ^= c
    d = ndimage.distance_transform_edt(inside) * (2 * TE / N)
    edge = np.clip(1 - d / 0.004, 0, 1)[..., None]
    col = col * (1 - 0.45 * edge) + np.array([0.52, 0.27, 0.08]) * 0.45 * edge
    col = sugar(col, N, seed + 7, 0.40)
    rgba = np.concatenate([np.clip(col, 0, 1), np.ones((N, N, 1))], 2).astype(np.float32)
    return xk.image_mat(name, rgba, rough=0.8)

def rim_texture(name, seed):
    N = 512
    col = pastry_col(N, seed)
    col = sugar(col, N, seed + 3, 0.35)
    rgba = np.concatenate([np.clip(col, 0, 1), np.ones((N, N, 1))], 2).astype(np.float32)
    return xk.image_mat(name, rgba, rough=0.82)

def side_texture(name, seed):
    H, W = 128, 512
    n = fbm(H, W, (6, 30), (1, .5), seed=seed)
    v = (np.arange(H) + 0.5)[:, None] / H
    gold = np.array([0.84, 0.57, 0.25]); deep = np.array([0.60, 0.33, 0.10])
    t = np.clip(0.25 + 0.5 * n + 0.35 * (1 - v) ** 3, 0, 1)[..., None]          # base browns more in the tin
    col = gold * (1 - t) + deep * t
    rgba = np.concatenate([np.clip(col, 0, 1), np.ones((H, W, 1))], 2).astype(np.float32)
    return xk.image_mat(name, rgba, rough=0.75)

def filling_texture(name, seed):
    N = 512
    X, Y = _grid(N)
    rr = np.random.default_rng(seed)
    n = fbm(N, N, (10, 40, 120), (1, .7, .5), seed=seed)
    col = np.array([0.20, 0.08, 0.035]) * (0.75 + 0.5 * n[..., None])
    for _ in range(140):
        x, y = rr.uniform(-TE, TE, 2)
        k = rr.random()
        if k < 0.5: c, s = np.array([0.10, 0.035, 0.02]), rr.uniform(0.0015, 0.0025)     # currants / raisins
        elif k < 0.8: c, s = np.array([0.42, 0.20, 0.06]), rr.uniform(0.002, 0.003)       # sultanas
        else: c, s = np.array([0.62, 0.32, 0.06]), rr.uniform(0.0012, 0.002)              # candied peel
        m = ((X - x) ** 2 / s ** 2 + (Y - y) ** 2 / (s * rr.uniform(0.6, 1)) ** 2) < 1
        col[m] = c
    col = sugar(col, N, seed + 5, 0.08)
    rgba = np.concatenate([np.clip(col, 0, 1), np.ones((N, N, 1))], 2).astype(np.float32)
    return xk.image_mat(name, rgba, rough=0.6)


# ---------------------------------------------------------------- pie geometry
def case_mesh(name, m_side, m_rim, seed):
    """Fluted shortcrust case with a crimped rim; flat inner floor at the mincemeat level."""
    rr = random.Random(seed)
    prof = [(0.0, 0.0), (RBOT - 0.004, 0.0)]
    for i in range(1, 6):
        a = -math.pi / 2 + math.pi / 2 * i / 5
        prof.append((RBOT - 0.004 + 0.004 * math.cos(a), 0.004 + 0.004 * math.sin(a)))
    for i in range(1, 9):                                  # tapered fluted wall
        t = i / 8
        prof.append((RBOT + (RT - 0.0012 - RBOT) * t, 0.004 + (DEPTH - 0.0025 - 0.004) * t))
    for i in range(1, 8):                                  # rounded rim lip
        a = math.pi * i / 7
        prof.append((RT - 0.0018 - 0.0018 * math.cos(math.pi - a) * 1.0 + 0.0006 * math.sin(a), DEPTH - 0.0025 + 0.0024 * math.sin(a)))
    prof += [(RIM_IN - 0.0004, DEPTH - 0.0032), (RIM_IN - 0.0012, ZFILL + 0.0004), (RIM_IN - 0.0015, ZFILL), (0.0, ZFILL)]
    seg = 96
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    rings = []
    ph = rr.uniform(0, 6.28)
    for (r, z) in prof:
        if r < 1e-7:
            rings.append([bm.verts.new((0, 0, z))] * seg); continue
        ring = []
        for i in range(seg):
            a = 2 * math.pi * i / seg
            rad = r
            if 0.002 < z < DEPTH - 0.0028 and r > RBOT - 0.001:          # 16 rounded flutes from the tin
                rad = r * (1 + 0.028 * (abs(math.cos(8 * a)) - 0.64))
            zz = z
            if z > DEPTH - 0.0035 and r > RIM_IN - 0.0008:                # hand-crimped rim: 22 pinches
                c = math.cos(11 * a + ph)
                zz = z - 0.0007 * (1 - abs(c)) ** 2 + 0.0002 * rr.uniform(-1, 1)
                rad += 0.0004 * c
            ring.append(bm.verts.new((rad * math.cos(a), rad * math.sin(a), zz)))
        rings.append(ring)
    for k, (a, b) in enumerate(zip(rings, rings[1:])):
        for i in range(seg):
            vs = []
            for v in (a[i], a[(i + 1) % seg], b[(i + 1) % seg], b[i]):
                if v not in vs: vs.append(v)
            if len(vs) < 3: continue
            bm.faces.new(vs)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        top = f.normal.z > 0.55 and f.calc_center_median().z > DEPTH - 0.005
        f.material_index = 1 if top else 0
        for lp in f.loops:
            co = lp.vert.co
            if top: lp[uvl].uv = ((co.x + TE) / (2 * TE), (co.y + TE) / (2 * TE))
            else: lp[uvl].uv = ((math.atan2(co.y, co.x) / (2 * math.pi)) % 1.0, co.z / DEPTH)
    # the floor polygon under the filling is hidden; keep it closed for a watertight case
    o = xk.from_bmesh(name, bm, None)
    o.data.materials.append(m_side); o.data.materials.append(m_rim)
    return o


def filling_mesh(name, m, seed):
    """Mincemeat surface: slightly domed, lumpy with raisins, meeting the case wall below the rim."""
    rr = random.Random(seed)
    lumps = [(rr.uniform(-0.03, 0.03), rr.uniform(-0.03, 0.03), rr.uniform(0.0018, 0.003)) for _ in range(60)]
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    nr, seg = 16, 72
    R = RIM_IN - 0.0011
    rings = [[bm.verts.new((0, 0, ZFILL + 0.0028))] * seg]
    for j in range(1, nr + 1):
        r = R * j / nr
        ring = []
        for i in range(seg):
            a = 2 * math.pi * i / seg
            x, y = r * math.cos(a), r * math.sin(a)
            z = ZFILL + 0.0028 * (1 - (r / R) ** 2) + 0.0008 * (1 - (r / R) ** 4)
            for (lx, ly, ls) in lumps:
                d2 = (x - lx) ** 2 + (y - ly) ** 2
                if d2 < 4 * ls * ls: z += 0.0011 * math.exp(-d2 / (ls * ls)) * (1 - (r / R) ** 6)
            ring.append(bm.verts.new((x, y, z)))
        rings.append(ring)
    # a short skirt down into the case so no gap shows at the wall
    rings.append([bm.verts.new((v.co.x * 0.985, v.co.y * 0.985, ZFILL - 0.002)) for v in rings[-1]])
    for a, b in zip(rings, rings[1:]):
        for i in range(seg):
            vs = []
            for v in (a[i], a[(i + 1) % seg], b[(i + 1) % seg], b[i]):
                if v not in vs: vs.append(v)
            if len(vs) >= 3:
                f = bm.faces.new(vs)
                for lp in f.loops: lp[uvl].uv = ((lp.vert.co.x + TE) / (2 * TE), (lp.vert.co.y + TE) / (2 * TE))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m)


def star_lid(name, m, z0):
    """5-point pastry star, ~3 mm thick with a puffed, rounded edge. Rests on the filling, tips on the rim."""
    out = star_outline()
    layers = [(0.0009, 0.0), (0.0002, 0.0005), (0.0, 0.0012), (0.0003, 0.0022), (0.0011, 0.0029), (0.0022, 0.0032)]
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    rings = []
    for d, z in layers:
        ring = []
        for (x, y) in offset(out, d):
            r = math.hypot(x, y)
            droop = 0.0005 * max(0.0, (r - 0.026) / 0.0055) ** 2       # tips ride up onto the crimped rim
            ring.append(bm.verts.new((x, y, z0 + z + droop)))
        rings.append(ring)
    n = len(out)
    for a, b in zip(rings, rings[1:]):
        for i in range(n):
            bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]))
    top_c = bm.verts.new((0, 0, z0 + 0.0036)); bot_c = bm.verts.new((0, 0, z0))
    # inner top: two more rings towards the centre for a gentle dome
    prev = rings[-1]
    for s, dz in ((0.55, 0.0034), (0.25, 0.0036)):
        ring = [bm.verts.new((v.co.x * s, v.co.y * s, z0 + dz)) for v in rings[-1]]
        for i in range(n): bm.faces.new((prev[i], prev[(i + 1) % n], ring[(i + 1) % n], ring[i]))
        prev = ring
    for i in range(n):
        bm.faces.new((prev[i], prev[(i + 1) % n], top_c))
        bm.faces.new((rings[0][(i + 1) % n], rings[0][i], bot_c))
    for f in bm.faces:
        for lp in f.loops: lp[uvl].uv = ((lp.vert.co.x + TE) / (2 * TE), (lp.vert.co.y + TE) / (2 * TE))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m)


# ---------------------------------------------------------------- rack
def rounded_rect(hx, hy, rc, z, n=6):
    pts = []
    for cx, cy, a0 in ((hx - rc, hy - rc, 0), (-hx + rc, hy - rc, 90), (-hx + rc, -hy + rc, 180), (hx - rc, -hy + rc, 270)):
        for i in range(n + 1):
            a = math.radians(a0 + 90 * i / n)
            pts.append((cx + rc * math.cos(a), cy + rc * math.sin(a), z))
    return pts

def poly_tube(name, pts, radius, m, closed=False):
    """tube along a polyline (no Bezier overshoot), 8-sided round wire."""
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
    cu.bevel_depth = radius; cu.bevel_resolution = 2; cu.use_fill_caps = True
    sp = cu.splines.new('POLY'); sp.points.add(len(pts) - 1)
    for p, c in zip(sp.points, pts): p.co = (c[0], c[1], c[2], 1.0)
    sp.use_cyclic_u = closed
    o = xk.link(bpy.data.objects.new(name, cu)); o.data.materials.append(m)
    return xk.to_mesh(o)

def straight(name, p0, p1, r, m):
    o = poly_tube(name, [p0, p1], r, m)
    return o

def build_rack(m):
    parts = []
    parts.append(poly_tube("Rack frame", rounded_rect(RL, RWD, 0.012, ZF), FR, m, closed=True))
    # top wires across the short side, 11 mm pitch
    nw = int(2 * (RL - 0.006) / 0.011) + 1
    x0 = -(nw - 1) * 0.011 / 2
    for i in range(nw):
        x = x0 + i * 0.011
        parts.append(straight(f"Rack wire {i}", (x, -RWD - 0.0005, ZW), (x, RWD + 0.0005, ZW), WR, m))
    # two support rods along the length, under the wires, welded to the frame ends
    for y in (-0.045, 0.045):
        parts.append(straight("Rack support", (-RL, y, ZW - WR - SR + 0.0003), (RL, y, ZW - WR - SR + 0.0003), SR, m))
    # two bent wire legs (U shape seen from the side) near each end
    for x in (-RL + 0.035, RL - 0.035):
        pts = []
        for i in range(41):
            y = -RWD + 2 * RWD * i / 40
            t = max(0.0, (abs(y) - (RWD - 0.016)) / 0.016)          # bend up over the last 16 mm
            z = SR + (ZF - 0.0005 - SR) * (1 - math.cos(math.pi * t)) / 2
            pts.append((x, y, z))
        parts.append(poly_tube("Rack leg", pts, SR, m))
    for p in parts: xk.shade_smooth(p)
    return parts


def build():
    chrome = xk.mat("Chromed steel wire", (0.80, 0.80, 0.80), rough=0.22, metal=1.0)
    lids = [lid_texture("Star lid pastry A", 31), lid_texture("Star lid pastry B", 47)]
    rims = [rim_texture("Sugared rim pastry A", 52), rim_texture("Sugared rim pastry B", 66)]
    side = side_texture("Case side pastry", 71)
    fills = [filling_texture("Mincemeat A", 81), filling_texture("Mincemeat B", 93)]

    build_rack(chrome)

    k = 0
    for row, y in enumerate((-0.048, 0.048)):
        for col, x in enumerate((-0.098, 0.0, 0.098)):
            s = random.uniform(0.97, 1.03)
            rot = random.uniform(0, 2 * math.pi)
            v = k % 2
            parts = [case_mesh(f"Pie {k + 1} case", side, rims[v], 100 + k),
                     filling_mesh(f"Pie {k + 1} mincemeat", fills[v], 200 + k),
                     star_lid(f"Pie {k + 1} star lid", lids[v], ZFILL + 0.0024)]
            M = (Matrix.Translation((x + random.uniform(-0.003, 0.003), y + random.uniform(-0.003, 0.003), TOP + 0.0001))
                 @ Matrix.Rotation(rot, 4, 'Z') @ Matrix.Diagonal((s, s, s, 1)))
            for p in parts: p.data.transform(M)
            k += 1
