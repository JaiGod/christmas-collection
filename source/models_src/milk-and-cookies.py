"""Milk and cookies for Santa: 8 in ceramic dessert plate with foot ring and rim, a stack of chocolate-chip cookies
(domed, cracked, golden edges, partly-embedded chips) plus one on the side with a bite taken, and a 12 oz tumbler of milk."""
import math, random, bmesh
import numpy as np
from mathutils import Matrix, Vector, noise
import xk

META = dict(name="Milk and Cookies for Santa", category="Food & Drink",
            real_size="203 mm (8 in) plate, 75 mm cookies, 73 mm x 120 mm glass of milk",
            description="A plate of chocolate-chip cookies and a glass of milk left out for Santa on Christmas Eve.",
            reference="8 in porcelain dessert/salad plate (~20 cm, ~2 cm tall, foot ring); drop chocolate-chip cookies ~7-8 cm dia, "
                      "~1.2 cm thick with cracked domed tops and semi-sweet chips; 12 oz tumbler ~120 mm tall, ~73 mm rim, 2.5 mm wall, heavy base")

PR = 0.1015          # plate radius
GH, GRT, GRB, GW, GB = 0.120, 0.0365, 0.0320, 0.0025, 0.009
MILK = 0.098

def plate_profile():
    """Closed lathe profile with real porcelain thickness (~4 mm), foot ring, well and raised rim."""
    t = 0.0042
    top = [(0, 0.0082), (0.060, 0.0082), (0.068, 0.0092), (0.078, 0.0125), (0.092, 0.0165), (PR - 0.002, 0.0195)]
    out = [(0, 0.0040), (0.040, 0.0040), (0.047, 0.0030), (0.049, 0.0), (0.053, 0.0), (0.055, 0.0032), (0.064, 0.0050),
           (0.078, 0.0083), (0.092, 0.0123), (PR - 0.001, 0.0158)]
    prof = out + [(PR, 0.0178), (PR - 0.0006, 0.0194)] + top[::-1]
    return prof

def plate_top_z(r):
    pts = [(0, 0.0082), (0.060, 0.0082), (0.068, 0.0092), (0.078, 0.0125)]
    for (r0, z0), (r1, z1) in zip(pts, pts[1:]):
        if r <= r1: return z0 + (z1 - z0) * (r - r0) / (r1 - r0)
    return 0.0125

def cookie_tex(n=512, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n]
    u = (x + 0.5) / n * 2 - 1; v = (y + 0.5) / n * 2 - 1
    r = np.hypot(u, v)
    base = np.array([0.62, 0.33, 0.08]); edge = np.array([0.36, 0.15, 0.035])
    k = np.clip((r - 0.55) / 0.45, 0, 1)[..., None] ** 1.5
    col = base * (1 - k) + edge * k
    # baked mottling + sugar speckles
    lo = rng.random((n // 16, n // 16)); lo = np.kron(lo, np.ones((16, 16)))
    from_blur = (lo + np.roll(lo, 8, 0) + np.roll(lo, 8, 1) + np.roll(np.roll(lo, 8, 0), 8, 1)) / 4
    col = col * (0.85 + 0.25 * from_blur[..., None])
    spk = rng.random((n, n)) > 0.985
    col[spk] = col[spk] * 1.35
    img = np.ones((n, n, 4), np.float32); img[..., :3] = np.clip(col, 0, 1)
    return img

class Cookie:
    def __init__(self, R=0.0375, T=0.012, seed=0, bite=None):
        self.R, self.T, self.seed, self.bite = R, T, seed, bite
        self.off = Vector((seed * 13.1, seed * 7.7, seed * 3.3))
    def edge_r(self, a):
        return self.R * (1 + 0.035 * noise.noise(Vector((math.cos(a) * 2, math.sin(a) * 2, 0)) + self.off))
    def top_z(self, x, y):
        a = math.atan2(y, x); f = min(math.hypot(x, y) / self.edge_r(a), 1.0)
        z = self.T * (0.35 + 0.65 * (1 - f ** 3) ** 0.5)
        p = Vector((x * 90, y * 90, 0)) + self.off
        z += 0.0009 * noise.noise(p) + 0.0004 * noise.noise(p * 3.1)
        crack = abs(noise.noise(Vector((x * 55, y * 55, 1.7)) + self.off))   # cracked surface valleys
        z -= 0.0011 * max(0, 0.12 - crack) / 0.12 * (1 - f)
        return z
    def build(self, name, m):
        A, NR = 96, 18
        bm = bmesh.new(); uvs = {}
        def v(x, y, z):
            vv = bm.verts.new((x, y, z)); uvs[vv] = (x / (self.R * 1.12) * 0.5 + 0.5, y / (self.R * 1.12) * 0.5 + 0.5); return vv
        top_c = v(0, 0, self.top_z(0, 0)); bot_c = v(0, 0, 0.0)
        cols = []
        for i in range(A):
            a = 2 * math.pi * i / A; re = self.edge_r(a); c, s = math.cos(a), math.sin(a)
            col = []
            for j in range(1, NR + 1):
                rr = re * j / NR * 0.97; col.append(v(rr * c, rr * s, self.top_z(rr * c, rr * s)))
            zt = self.top_z(re * 0.97 * c, re * 0.97 * s)
            for k in range(1, 5):          # rounded, slightly spread edge down to the flat bottom
                t = k / 5; ang = t * math.pi / 2
                rr = re * (0.97 + 0.03 * math.sin(ang)); z = zt * math.cos(ang)
                col.append(v(rr * c, rr * s, max(z, 0.0004)))
            col.append(v(re * c, re * s, 0.0003))
            col.append(v(re * 0.9 * c, re * 0.9 * s, 0.0))
            cols.append(col)
        uv_l = None
        faces = []
        for i in range(A):
            c0, c1 = cols[i], cols[(i + 1) % A]
            faces.append(bm.faces.new((top_c, c0[0], c1[0])))
            for j in range(len(c0) - 1):
                faces.append(bm.faces.new((c0[j], c0[j + 1], c1[j + 1], c1[j])))
            faces.append(bm.faces.new((c0[-1], bot_c, c1[-1])))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        lay = bm.loops.layers.uv.new("UVMap")
        for f in bm.faces:
            for l in f.loops: l[lay].uv = uvs[l.vert]
        if self.bite:                       # a semicircular bite: push verts inside the bite circle to its boundary
            bx, by, br = self.bite
            for vv in bm.verts:
                px, py = vv.co.x, vv.co.y
                if math.hypot(px - bx, py - by) >= br: continue
                # slide the vertex toward the cookie centre until it lies on the bite arc (concave, no flange)
                A = px * px + py * py; B = -2 * (px * bx + py * by); C = bx * bx + by * by - br * br
                s1 = (-B - math.sqrt(max(B * B - 4 * A * C, 0))) / (2 * A)
                s1 *= 1 - 0.03 * abs(noise.noise(Vector((px * 500, py * 500, vv.co.z * 300))))   # torn, crumbly edge
                vv.co.x, vv.co.y = px * s1, py * s1
        return xk.from_bmesh(name, bm, m)
    def chips(self, bm, rnd, count=11):
        """Semi-sweet chips: teardrop-ish blobs half sunk into the dough, slightly melted/flattened."""
        placed = []
        while len(placed) < count:
            rr = self.R * 0.85 * math.sqrt(rnd.random()); a = rnd.uniform(0, 6.28)
            x, y = rr * math.cos(a), rr * math.sin(a)
            if self.bite and math.hypot(x - self.bite[0], y - self.bite[1]) < self.bite[2] + 0.004: continue
            if any(math.hypot(x - px, y - py) < 0.009 for px, py in placed): continue
            placed.append((x, y))
            s = rnd.uniform(0.0036, 0.0052)
            mtx = (Matrix.Translation((x, y, self.top_z(x, y) - s * 0.25)) @ Matrix.Rotation(rnd.uniform(0, 6.28), 4, 'Z')
                   @ Matrix.Rotation(rnd.uniform(-0.3, 0.3), 4, 'X')
                   @ Matrix.Diagonal((s, s * rnd.uniform(0.75, 1.0), s * rnd.uniform(0.55, 0.8), 1)))
            r0 = len(bm.verts)
            bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0, matrix=mtx)
            for vv in list(bm.verts)[r0:]:
                vv.co += Vector((noise.noise(vv.co * 900) * s * 0.12,) * 3)

def place(o, loc, rot):
    o.location = loc; o.rotation_euler = rot

def build():
    porcelain = xk.mat("Porcelain", (0.92, 0.91, 0.88), rough=0.12, coat=0.6)
    porcelain_band = xk.mat("Plate red band", (0.55, 0.03, 0.04), rough=0.15, coat=0.6)
    glass = xk.mat("Glass clear", (0.97, 0.99, 0.98), rough=0.02, trans=1.0, ior=1.5)
    milk = xk.mat("Milk", (0.93, 0.93, 0.90), rough=0.15, sss=0.6)
    choc = xk.mat("Semi-sweet chocolate", (0.07, 0.03, 0.015), rough=0.45)
    crumbm = None

    # ---- plate with a thin glazed red band on the rim (a classic holiday plate, no text/logo)
    xk.lathe("Plate", plate_profile(), porcelain, segments=128)
    band = xk.lathe("Plate band", [(PR - 0.0062, 0.01905), (PR - 0.0040, 0.01935), (PR - 0.0062, 0.01905)], porcelain_band, segments=128, cap=False)
    band.data.polygons  # thin raised enamel band
    xk.solidify(band, 0.0003)

    # ---- cookies
    rnd = random.Random(4)
    cookies = []
    specs = [  # (seed, loc, rot, bite)
        (1, (-0.032, 0.004, 0.0), (0, 0, 0.3), None),
        (2, (-0.027, 0.010, 0.0), (0.04, -0.03, 1.4), None),
        (3, (-0.034, 0.012, 0.0), (-0.03, 0.05, 2.6), None),
        (4, (0.042, -0.022, 0.0), (0, 0, -0.3), (0.026, -0.026, 0.014)),
    ]
    zbase = plate_top_z(0.0) + 0.0001
    stack_z = zbase
    for idx, (sd, loc, rot, bite) in enumerate(specs):
        ck = Cookie(R=0.0375 + 0.0015 * ((sd * 7) % 3 - 1), T=0.0115, seed=sd, bite=bite)
        tex = xk.image_mat(f"Cookie dough {sd}", cookie_tex(seed=sd), rough=0.75)
        o = ck.build(f"Cookie {sd}", tex)
        bm = bmesh.new(); ck.chips(bm, rnd, 10 if bite else 12)
        ch = xk.from_bmesh(f"Cookie {sd} chips", bm, choc); ch.parent = o
        if idx < 3:
            z = stack_z
            stack_z += ck.T * 0.82             # the next cookie sits on this one's dome
        else:
            # inner edge rests on the flat well, outer edge on the sloping rim: tilt about the tangent axis
            phi = math.atan2(loc[1], loc[0]); r_out = math.hypot(loc[0], loc[1]) + ck.R * 0.95
            rise = plate_top_z(r_out) - plate_top_z(0)
            th = math.atan2(rise, 2 * ck.R)
            q = Matrix.Rotation(-th, 4, Vector((-math.sin(phi), math.cos(phi), 0))) @ Matrix.Rotation(rot[2], 4, 'Z')
            o.rotation_mode = 'QUATERNION'; o.rotation_quaternion = q.to_quaternion()
            o.location = (loc[0], loc[1], zbase + rise / 2)
            cookies.append(o); continue
        place(o, (loc[0], loc[1], z), rot)
        cookies.append(o)

    # ---- crumbs on the plate near the bitten cookie
    bm = bmesh.new()
    for i in range(14):
        a = rnd.uniform(-1.2, 0.6); rr = rnd.uniform(0.045, 0.07)
        x, y = rr * math.cos(a), rr * math.sin(a)
        s = rnd.uniform(0.0008, 0.002)
        bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0,
                                   matrix=Matrix.Translation((x, y, plate_top_z(rr) + s * 0.4)) @ Matrix.Rotation(rnd.uniform(0, 6), 4, 'Z')
                                   @ Matrix.Diagonal((s, s * 0.8, s * 0.6, 1)))
    xk.from_bmesh("Crumbs", bm, xk.mat("Crumb", (0.55, 0.32, 0.12), rough=0.8), smooth=False)

    # ---- glass of milk next to the plate
    ro = lambda z: GRB + (GRT - GRB) * z / GH
    ri = lambda z: ro(z) - GW
    gp = [(0, 0.0005), (GRB - 0.003, 0), (GRB - 0.0006, 0.0006), (GRB, 0.003)] + [(ro(z), z) for z in (0.04, 0.08, GH - 0.0012)]
    gp += [(GRT - 0.0004, GH - 0.0002), (GRT - GW / 2, GH), (GRT - GW + 0.0004, GH - 0.0002), (ri(GH - 0.0012), GH - 0.0012)]
    gp += [(ri(z), z) for z in (0.08, 0.04, GB + 0.003)]
    gp += [(ri(GB) - 0.0009, GB + 0.0009), (ri(GB) - 0.003, GB), (0, GB - 0.0006)]
    gx, gy = 0.122, 0.088
    g = xk.lathe("Glass", gp, glass, segments=96); g.location = (gx, gy, 0)
    e = 0.0002
    mp = [(0, GB - 0.0004), (ri(GB) - 0.003, GB + e), (ri(GB) - 0.0009 - e, GB + 0.0009), (ri(GB + 0.003) - e, GB + 0.003),
          (ri(MILK) - e, MILK + 0.0012), (ri(MILK) - 0.0012, MILK + 0.0003), (0, MILK)]
    mk = xk.lathe("Milk", mp, milk, segments=96); mk.location = (gx, gy, 0)
    # thin milk film clinging to the inside wall above the surface (left after pouring)
    fp = [(ri(z) - 0.00005, z) for z in (MILK + 0.0011, MILK + 0.006, MILK + 0.010)]
    film = xk.lathe("Milk film", fp, xk.mat("Milk film", (0.95, 0.95, 0.93), rough=0.2, alpha=0.35), segments=96, cap=False)
    xk.solidify(film, 0.0002); film.location = (gx, gy, 0)

    # ---- centre the whole set on X/Y
    import bpy
    mn = [1e9, 1e9]; mx = [-1e9, -1e9]
    for o in bpy.context.scene.objects:
        if o.type != 'MESH' or o.parent: continue
        for c in o.bound_box:
            w = o.matrix_world @ Vector(c)
            mn = [min(mn[0], w.x), min(mn[1], w.y)]; mx = [max(mx[0], w.x), max(mx[1], w.y)]
    cx, cy = (mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2
    for o in bpy.context.scene.objects:
        if o.parent is None: o.location.x -= cx; o.location.y -= cy
