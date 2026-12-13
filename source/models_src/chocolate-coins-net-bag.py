"""Gold-foil chocolate coins in a red extruded-plastic net bag, aluminium clip at each end, some coins spilled.
Reference: holiday milk-chocolate coin net bags (1.5 oz / ~42 g): 6 foil-wrapped coins ~37 mm across and ~4-5 mm
thick, stacked like leaning dominoes inside tubular diamond-mesh netting that is gathered and closed with crimped
aluminium clips. Coin emboss here is a generic decorative design (faceted star, bead ring, sunburst back) - no
real currency or brand."""
import math, bmesh
import numpy as np
import xk
from mathutils import Matrix, Vector

META = dict(name="Chocolate Coins in Net Bag", category="Sweets",
            real_size="Coins 37 mm diameter x 5 mm; filled net bag ~125 mm long (incl. clips and tails) x 41 mm wide x 38 mm high",
            description="Gold-foil milk-chocolate coins with a generic embossed star design, packed in a red "
                        "diamond-mesh net bag closed with aluminium clips, with a few coins spilled on the table.",
            reference="Typical 1.5 oz holiday chocolate-coin mesh bag (6 x ~37 mm foil-wrapped coins in tubular "
                      "extruded netting with crimped aluminium clips)")

MM = 0.001
RC = 18.5        # coin radius mm
TC = 4.0         # chocolate body thickness (faces at +-2.0) before relief
NSEG = 96


# ------------------------------------------------------------------ coin
def star_radius(th, ro=9.5, ri=4.4, n=8):
    sector = 2 * math.pi / n
    ph = np.abs(((th + sector / 2) % sector) - sector / 2)
    Po = np.array([ro, 0.0]); Pi = ri * np.array([math.cos(sector / 2), math.sin(sector / 2)])
    E = Pi - Po
    cross_PoE = Po[0] * E[1] - Po[1] * E[0]
    cross_dE = np.cos(ph) * E[1] - np.sin(ph) * E[0]
    return cross_PoE / cross_dE


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def relief_front(r, th):
    h = 0.5 * smoothstep(RC - 2.6, RC - 2.0, r) * (1 - smoothstep(RC - 0.9, RC - 0.2, r))   # raised rim
    h += 0.22 * np.exp(-((r - 12.6) / 0.28) ** 2)                                             # fine ring
    rs = star_radius(th)
    rn = r / rs
    h += np.where(rn < 1.0, 0.22 + 0.45 * (1 - rn), 0.22 * np.clip((1.06 - rn) / 0.06, 0, 1))  # faceted star
    # 16 beads at r = 15.0
    bead_th = np.round(th / (2 * math.pi / 16)) * (2 * math.pi / 16)
    dx = r * np.cos(th) - 15.0 * np.cos(bead_th); dy = r * np.sin(th) - 15.0 * np.sin(bead_th)
    d = np.hypot(dx, dy)
    h += 0.35 * np.sqrt(np.clip(1 - (d / 0.8) ** 2, 0, 1))
    return h


def relief_back(r, th):
    h = 0.5 * smoothstep(RC - 2.6, RC - 2.0, r) * (1 - smoothstep(RC - 0.9, RC - 0.2, r))
    ray = np.clip(1 - np.abs(((th * 24 / (2 * math.pi)) % 1.0) - 0.5) * 2 / 0.35, 0, 1)
    h += 0.2 * ray * smoothstep(3.5, 4.5, r) * (1 - smoothstep(12.0, 13.0, r))
    h += 0.3 * (1 - smoothstep(2.4, 2.9, r))
    h += 0.2 * np.exp(-((r - 14.2) / 0.3) ** 2)
    return h


def coin_mesh(name):
    rng = np.random.default_rng(3)
    th = np.arange(NSEG) * 2 * math.pi / NSEG
    rings_f = np.concatenate([np.linspace(0.5, 15.8, 26), np.linspace(16.2, RC - 0.45, 5)])
    rings_b = np.concatenate([np.linspace(0.6, 13.5, 13), np.linspace(14.2, RC - 0.45, 6)])
    # foil crinkle: a few low-order radial creases, strongest near the rim where the foil folds over
    ks = rng.integers(5, 17, 7); ph = rng.uniform(0, 2 * math.pi, 7); am = rng.uniform(0.02, 0.05, 7)

    def crinkle(r, t):
        c = sum(a * np.sin(k * t + p) for k, p, a in zip(ks, ph, am))
        return c * (r / RC) ** 2

    verts = []; rows = []
    def add_ring(pts):
        rows.append(list(range(len(verts), len(verts) + len(pts)))); verts.extend(pts)

    # front centre
    verts.append((0, 0, TC / 2 + relief_front(np.array([0.0]), np.array([0.0]))[0])); front_c = 0
    for r in rings_f:
        z = TC / 2 + relief_front(np.full(NSEG, r), th) + crinkle(r, th)
        add_ring([(r * math.cos(a), r * math.sin(a), zz) for a, zz in zip(th, z)])
    # rounded edge (foil folded over the chocolate)
    for a in np.linspace(math.pi / 2 * 0.8, -math.pi / 2 * 0.8, 7):
        r = RC - 0.45 + 0.45 * math.cos(a)
        rr = r + 0.07 * np.sin(ks[0] * th + ph[1]) + 0.05 * np.sin(ks[2] * th + ph[3])
        z = (TC / 2 + 0.05) * math.sin(a)
        add_ring([(q * math.cos(b), q * math.sin(b), z) for q, b in zip(rr, th)])
    for r in rings_b[::-1]:
        z = -TC / 2 - relief_back(np.full(NSEG, r), th) - crinkle(r, th + 1.0)
        add_ring([(r * math.cos(a), r * math.sin(a), zz) for a, zz in zip(th, z)])
    verts.append((0, 0, -TC / 2 - relief_back(np.array([0.0]), np.array([0.0]))[0])); back_c = len(verts) - 1
    faces = []
    for i in range(NSEG):
        faces.append((front_c, rows[0][i], rows[0][(i + 1) % NSEG]))
    for ra, rb in zip(rows, rows[1:]):
        for i in range(NSEG):
            i1 = (i + 1) % NSEG
            faces.append((ra[i], rb[i], rb[i1], ra[i1]))
    for i in range(NSEG):
        faces.append((back_c, rows[-1][(i + 1) % NSEG], rows[-1][i]))
    me = xk.bpy.data.meshes.new(name)
    me.from_pydata([tuple(np.array(v) * MM) for v in verts], [], faces)
    me.update()
    for p in me.polygons: p.use_smooth = True
    return me


# ------------------------------------------------------------------ net
def sweep_tube(pts, rad, sides=6):
    """returns verts, faces for a polyline tube (parallel transport frames), capped."""
    P = np.asarray(pts)
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
    ref = np.array([0, 0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0, 0])
    Nv = np.cross(T[0], ref); Nv /= np.linalg.norm(Nv)
    V = []; F = []
    for i in range(len(P)):
        if i > 0:
            Nv = Nv - T[i] * np.dot(Nv, T[i]); Nv /= np.linalg.norm(Nv)
        B = np.cross(T[i], Nv)
        for k in range(sides):
            a = 2 * math.pi * k / sides
            V.append(P[i] + rad * (math.cos(a) * Nv + math.sin(a) * B))
    n = len(P)
    for i in range(n - 1):
        for k in range(sides):
            k1 = (k + 1) % sides
            F.append((i * sides + k, i * sides + k1, (i + 1) * sides + k1, (i + 1) * sides + k))
    F.append(tuple(range(sides))[::-1]); F.append(tuple((n - 1) * sides + k for k in range(sides)))
    return V, F


def build():
    import bpy
    xk.bpy = bpy
    gold = xk.mat("Gold foil", (0.92, 0.72, 0.38), rough=0.24, metal=1.0)
    red_net = xk.mat("Red PE netting", (0.42, 0.008, 0.012), rough=0.42, coat=0.2)
    alu = xk.mat("Aluminium clip", (0.80, 0.81, 0.83), rough=0.32, metal=1.0)
    coin = coin_mesh("ChocCoin")

    # ---- coins inside the bag: leaning dominoes along +X, bag axis at height ZA
    clear = 1.4                 # coin edge -> net centreline
    srad = 0.55                 # strand radius
    ZA = RC + clear + srad      # bottom strand just touches the table
    lean = math.radians(38)     # tilt from vertical
    n_in = 6
    dx = (TC + 1.0 + 0.3) / math.cos(lean)
    xs = [(i - (n_in - 1) / 2) * dx for i in range(n_in)]
    coin_pts = []
    rim = np.array([(RC * math.cos(a), RC * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 72, endpoint=False)])
    for i, x in enumerate(xs):
        # disc normal tilted from +X towards +Z by 'lean'; small random spin about the normal
        Mr = Matrix.Rotation(-(math.pi / 2 - lean), 4, 'Y') @ Matrix.Rotation(i * 0.9, 4, 'Z')
        o = xk.link(bpy.data.objects.new(f"Coin_bag_{i}", coin)); xk.assign(o, gold)
        o.matrix_world = Matrix.Translation((x * MM, 0, ZA * MM)) @ Mr
        for zf in (-TC / 2 - 0.5, TC / 2 + 0.5):
            for (px, py) in rim:
                w = Mr @ Vector((px, py, zf))
                coin_pts.append((w.x + x, w.y, w.z + ZA))
    coin_pts = np.array(coin_pts)

    # ---- shrink-wrapped radius field rho(x, theta) around the bag axis
    nth = 64
    xg = np.arange(-110, 111, 1.0)
    rho = np.zeros((len(xg), nth))
    cy, cz = coin_pts[:, 1], coin_pts[:, 2] - ZA
    cth = np.arctan2(cz, cy) % (2 * math.pi)
    cr = np.hypot(cy, cz)
    xi = np.clip(np.round(coin_pts[:, 0] - xg[0]).astype(int), 0, len(xg) - 1)
    ti = (np.round(cth / (2 * math.pi) * nth).astype(int)) % nth
    np.maximum.at(rho, (xi, ti), cr + clear)
    # fill angular gaps then cone envelope towards the gathered ends (Lipschitz max-convolution)
    for _ in range(3):
        rho = np.maximum(rho, np.maximum(np.roll(rho, 1, 1), np.roll(rho, -1, 1)) - 0.3)
    slope = 0.62
    env = rho.copy()
    for s in range(1, 60):
        env[s:] = np.maximum(env[s:], rho[:-s] - slope * s)
        env[:-s] = np.maximum(env[:-s], rho[s:] - slope * s)
    rho = env
    # angular smoothing
    for _ in range(4):
        rho = 0.5 * rho + 0.25 * (np.roll(rho, 1, 1) + np.roll(rho, -1, 1))
    r_clip = 2.0
    ZCLIP = 4.0
    x_coin_lo, x_coin_hi = coin_pts[:, 0].min(), coin_pts[:, 0].max()
    has = rho.max(1) > r_clip + 0.4
    x_lo = xg[has].min() - 1.5; x_hi = xg[has].max() + 1.5

    def rho_at(x, t):
        t = t % (2 * math.pi)
        fi = np.clip(x - xg[0], 0, len(xg) - 1.001)
        i0 = int(fi); fx = fi - i0
        ft = t / (2 * math.pi) * nth; j0 = int(ft) % nth; j1 = (j0 + 1) % nth; ftt = ft - int(ft)
        a = rho[i0, j0] * (1 - ftt) + rho[i0, j1] * ftt
        b = rho[i0 + 1, j0] * (1 - ftt) + rho[i0 + 1, j1] * ftt
        return a * (1 - fx) + b * fx

    # ---- strands: two families of helices (diamond mesh), gathered at the clips, flared cut tails
    rng = np.random.default_rng(11)
    nst = 16
    K = 0.034                                     # rad per mm of axial travel
    tail_lo, tail_hi = 9.0, 13.0
    allV = []; allF = []
    for fam in (1, -1):
        for s in range(nst):
            th0 = 2 * math.pi * s / nst + (math.pi / nst if fam < 0 else 0)
            jit = rng.uniform(-1, 1, 3)
            pts = []
            for x in np.arange(x_lo - tail_lo, x_hi + tail_hi + 0.01, 1.6):
                th = th0 + fam * K * x
                if x < x_lo:
                    k = (x_lo - x) / tail_lo
                    r = r_clip + (4.5 + 1.5 * jit[0]) * k ** 0.8
                    th += 0.25 * jit[1] * k
                elif x > x_hi:
                    k = (x - x_hi) / tail_hi
                    r = r_clip + (7.0 + 2.0 * jit[0]) * k ** 0.8
                    th += 0.3 * jit[2] * k
                else:
                    r = max(rho_at(x, th), r_clip)
                y = r * math.cos(th); z = ZA + r * math.sin(th)
                # gravity: the gathered ends droop to the clips, which lie on the table
                if x < x_coin_lo:
                    z -= (ZA - ZCLIP) * float(smoothstep(x_coin_lo, x_lo, x))
                elif x > x_coin_hi:
                    z -= (ZA - ZCLIP) * float(smoothstep(x_coin_hi, x_hi, x))
                z = max(z, srad + 0.05)            # rests on the table
                pts.append((x, y, z))
            V, F = sweep_tube(pts, srad)
            base = len(allV)
            allV += V; allF += [tuple(i + base for i in f) for f in F]
    me = bpy.data.meshes.new("NetBag")
    me.from_pydata([tuple(np.array(v) * MM) for v in allV], [], allF); me.update()
    for p in me.polygons: p.use_smooth = True
    net = xk.link(bpy.data.objects.new("NetBag", me)); xk.assign(net, red_net)

    # ---- crimped aluminium clips around the gathered necks (flattened rounded band)
    for xc in (x_lo - 3.0, x_hi + 3.0):
        prof = [(3.6, -3.0), (4.2, -2.6), (4.4, 0.0), (4.2, 2.6), (3.6, 3.0)]
        bm = bmesh.new()
        seg = 32
        rings = []
        for (r, u) in prof:
            ring = []
            for k in range(seg):
                a = 2 * math.pi * k / seg
                yy = r * math.cos(a) * 1.1; zz = r * math.sin(a) * 0.9      # crimped slightly flat
                ring.append(bm.verts.new(((xc + u) * MM, yy * MM, (ZCLIP + zz) * MM)))
            rings.append(ring)
        inner = []
        for (r, u) in prof[::-1]:
            ring = []
            for k in range(seg):
                a = 2 * math.pi * k / seg
                rr = r - 0.6
                ring.append(bm.verts.new(((xc + u) * MM, rr * math.cos(a) * 1.1 * MM, (ZCLIP + rr * math.sin(a) * 0.9) * MM)))
            inner.append(ring)
        allr = rings + inner + [rings[0]]
        for ra, rb in zip(allr, allr[1:]):
            for k in range(seg):
                k1 = (k + 1) % seg
                bm.faces.new((ra[k], ra[k1], rb[k1], rb[k]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        xk.from_bmesh("AluClip", bm, alu)

    # ---- spilled coins on the table, in front of the bag (-Y)
    cz_all = np.array([v.co.z for v in coin.vertices]) / MM
    h_back, h_front = -cz_all.min(), cz_all.max()      # resting heights (back face down / front face down)
    h_top = TC / 2 + 0.5

    def place(name, x, y, rotz, flip=False, tilt=None):
        o = xk.link(bpy.data.objects.new(name, coin)); xk.assign(o, gold)
        M = Matrix.Rotation(rotz, 4, 'Z')
        if flip:
            M = M @ Matrix.Rotation(math.pi, 4, 'X')
        if tilt is None:
            o.matrix_world = Matrix.Translation((x * MM, y * MM, (h_front if flip else h_back) * MM)) @ M
        else:
            ang, ux, uy = tilt
            axis = Vector((uy, -ux, 0))        # u x z  -> raises the side facing u
            Rt = Matrix.Rotation(ang, 4, axis)
            zc = RC * math.sin(ang) + h_top * math.cos(ang)
            o.matrix_world = Matrix.Translation((x * MM, y * MM, zc * MM)) @ Rt @ M
        return o

    place("Coin_spill_0", 24, -46, 0.4)
    c2 = (-14, -50)
    place("Coin_spill_1", c2[0], c2[1], 1.3, flip=True)
    # third coin resting on the second coin's rim and on the table
    s = 21.0
    u = np.array([0.6, 0.8]); u /= np.linalg.norm(u)
    c3 = (c2[0] - s * u[0], c2[1] - s * u[1])
    ang = math.atan((2 * h_top) / s)
    place("Coin_spill_2", c3[0], c3[1], 2.2, tilt=(ang, u[0], u[1]))
