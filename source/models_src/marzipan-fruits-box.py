"""Open gift box of 16 marzipan fruits in pleated paper cups, its printed lid stood on edge behind it.
Reference: 16-piece marzipan fruit boxes (e.g. ~14 x 14 cm, ~240 g, ~15 g per piece) - hand-shaped, food-coloured
almond paste: strawberries with pricked seed dimples and a green calyx, pears with a clove stalk and red blush,
oranges with dimpled peel and a clove at the stem end, bananas with brown cocoa-painted ridges and tips.
Each fruit sits in a crimped brown glassine candy cup in a gold-lined paperboard tray."""
import math, bmesh
import numpy as np
import xk

META = dict(name="Box of Marzipan Fruits", category="Sweets",
            real_size="Box tray 140 x 140 x 30 mm, lid 143 x 143 x 31 mm (set 143 x 178 x 147 mm with lid propped); fruits 22-33 mm in 32 mm paper cups",
            description="Gift box of 16 hand-shaped marzipan fruits - strawberries with seeds, blushed pears, dimpled "
                        "oranges and bananas - each in a pleated paper cup, with the gold-printed lid propped behind the tray.",
            reference="Classic 16-piece marzipan fruit gift box (approx. 14 x 14 cm tray, ~15 g pieces, 4 x 4 grid)")

MM = 0.001
BOX = 140.0; BOX_H = 30.0; WALL = 1.8; FLOOR = 2.0
CELL = 34.0
CUP_RB, CUP_RT, CUP_H = 12.5, 15.6, 14.0
PLEAT = 0.45
FLOOR_Z = FLOOR + 0.06          # cup underside
CUP_T = 0.16


# ------------------------------------------------------------------ generic param surface
def param_mesh(name, nu, nv, fn, m, offset=(0, 0, 0), smooth=True):
    """fn(U, V) -> X, Y, Z arrays (mm) for U in [0,1) around, V in [0,1] bottom pole..top pole.
    Builds a closed mesh with single pole vertices and UVs (u, v)."""
    us = np.arange(nu) / nu
    vs = np.linspace(0, 1, nv + 1)[1:-1]
    U, Vv = np.meshgrid(us, vs)
    X, Y, Z = fn(U, Vv)
    p0 = np.array(fn(np.array([0.0]), np.array([0.0]))).ravel()
    p1 = np.array(fn(np.array([0.0]), np.array([1.0]))).ravel()
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    ox, oy, oz = offset
    vb = bm.verts.new(((p0[0] + ox) * MM, (p0[1] + oy) * MM, (p0[2] + oz) * MM))
    vt = bm.verts.new(((p1[0] + ox) * MM, (p1[1] + oy) * MM, (p1[2] + oz) * MM))
    grid = [[bm.verts.new(((X[j, i] + ox) * MM, (Y[j, i] + oy) * MM, (Z[j, i] + oz) * MM)) for i in range(nu)]
            for j in range(len(vs))]
    def uvset(f, coords):
        for lp, c in zip(f.loops, coords): lp[uvl].uv = c
    for i in range(nu):
        i1 = (i + 1) % nu; u0, u1 = i / nu, (i + 1) / nu
        f = bm.faces.new((vb, grid[0][i1], grid[0][i])); uvset(f, [((u0 + u1) / 2, 0), (u1, vs[0]), (u0, vs[0])])
        f = bm.faces.new((vt, grid[-1][i], grid[-1][i1])); uvset(f, [((u0 + u1) / 2, 1), (u0, vs[-1]), (u1, vs[-1])])
        for j in range(len(vs) - 1):
            f = bm.faces.new((grid[j][i], grid[j][i1], grid[j + 1][i1], grid[j + 1][i]))
            uvset(f, [(u0, vs[j]), (u1, vs[j]), (u1, vs[j + 1]), (u0, vs[j + 1])])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m, smooth)


def interp_profile(prof, v):
    """prof: list of (r, z) from bottom pole to top pole; returns r(v), z(v) by arc-length param + Catmull smoothing."""
    P = np.array(prof, float)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)]); s /= s[-1]
    # densify with Catmull-Rom for smoothness
    dense = []
    for k in range(len(P) - 1):
        p0 = P[max(k - 1, 0)]; p1 = P[k]; p2 = P[k + 1]; p3 = P[min(k + 2, len(P) - 1)]
        for t in np.linspace(0, 1, 12, endpoint=False):
            t2, t3 = t * t, t * t * t
            dense.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    dense.append(P[-1])
    D = np.array(dense)
    sd = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(D, axis=0), axis=1))]); sd /= sd[-1]
    return np.interp(v, sd, D[:, 0]), np.interp(v, sd, D[:, 1])


def tex(h, w, fn):
    v, u = np.meshgrid((np.arange(h) + 0.5) / h, (np.arange(w) + 0.5) / w, indexing='ij')
    rgb = fn(u, v)
    img = np.ones((h, w, 4), np.float32); img[..., :3] = np.clip(rgb, 0, 1)
    return img


def noise2(h, w, seed, scale=8):
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(scale + 1, scale + 1))
    yi = np.linspace(0, scale, h); xi = np.linspace(0, scale, w)
    y0 = np.floor(yi).astype(int).clip(0, scale - 1); x0 = np.floor(xi).astype(int).clip(0, scale - 1)
    fy = (yi - y0)[:, None]; fx = (xi - x0)[None, :]
    fy = fy * fy * (3 - 2 * fy); fx = fx * fx * (3 - 2 * fx)
    a = g[y0][:, x0]; b = g[y0][:, x0 + 1]; c = g[y0 + 1][:, x0]; d = g[y0 + 1][:, x0 + 1]
    return a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy


def mix(a, b, t):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return a * (1 - t[..., None]) + b * t[..., None]


# ------------------------------------------------------------------ fruits (local mm, resting on z=0, centred)
def make_strawberry(k, mats, rng):
    Hs, Rm = 23.0, 10.2
    prof = [(0.0, 0.0), (1.6, 0.25), (3.6, 1.6), (5.8, 4.6), (8.0, 9.0), (9.6, 13.5), (10.2, 17.0),
            (9.6, 19.8), (7.2, 21.9), (3.5, 22.9), (0.0, 23.1)]
    # seed positions (phyllotaxis) on the side of the berry
    nseed = 30
    seeds = []
    ga = math.pi * (3 - math.sqrt(5))
    for i in range(nseed):
        v = 0.12 + 0.68 * (i + 0.5) / nseed
        seeds.append((v, (i * ga / (2 * math.pi)) % 1.0))
    lump = rng.uniform(0, 2 * math.pi, 2)

    def base_pt(U, V):
        r, z = interp_profile(prof, V)
        th = 2 * math.pi * U
        r = r * (1 + 0.035 * np.sin(3 * th + lump[0]) * np.sin(math.pi * V) + 0.02 * np.sin(5 * th + lump[1]))
        return r * np.cos(th), r * np.sin(th), z

    sp = [np.array(base_pt(np.array([u]), np.array([v]))).ravel() for v, u in seeds]
    sp = np.array(sp)

    def fn(U, V):
        X, Y, Z = base_pt(U, V)
        P = np.stack([X, Y, Z], -1)
        d = np.linalg.norm(P[..., None, :] - sp[None, None, :, :] if P.ndim == 3 else P[:, None, :] - sp[None], axis=-1)
        dmin = d.min(-1)
        dent = 0.45 * np.exp(-(dmin / 0.85) ** 2)
        r = np.hypot(X, Y) + 1e-9
        k_ = (r - dent) / r
        return X * k_, Y * k_, Z

    o = param_mesh(f"Strawberry_{k}", 56, 44, fn, mats["straw"])
    parts = [o]
    # seeds sitting in the dimples
    for (px, py, pz), (v, u) in zip(sp, seeds):
        r = math.hypot(px, py)
        nx, ny = px / r, py / r
        s = xk.prim("ico_sphere", "seed", mats["seed"], loc=((px - nx * 0.25) * MM, (py - ny * 0.25) * MM, pz * MM),
                    radius=1.0 * MM, subdivisions=1)
        s.scale = (0.42, 0.42, 0.6)
        s.rotation_euler = (0, math.radians(15), math.atan2(ny, nx))
        parts.append(s)
    # calyx: 6 pointed green marzipan sepals lying over the shoulders + stalk
    r_top, z_top = interp_profile(prof, np.linspace(0.78, 1.0, 60))
    for i in range(6):
        a = 2 * math.pi * i / 6 + rng.uniform(-0.15, 0.15)
        L = rng.uniform(7.5, 9.0)
        nl, nw = 12, 5
        bm = bmesh.new()
        top, bot = [], []
        for li in range(nl + 1):
            l = li / nl
            s_ = l * L
            zs = float(np.interp(s_, r_top[::-1], z_top[::-1])) + 0.35 + 1.4 * l ** 3
            w = 1.9 * math.sin(math.pi * min(l * 1.15, 1.0)) ** 0.8 * (1 - l) ** 0.15 + 0.6 * (1 - l) * (l < 0.2)
            rowt, rowb = [], []
            for wi in range(nw):
                q = (wi / (nw - 1) - 0.5) * 2
                ox = s_ * math.cos(a) - q * w * math.sin(a)
                oy = s_ * math.sin(a) + q * w * math.cos(a)
                zc = zs + 0.25 * (1 - q * q)
                rowt.append(bm.verts.new((ox * MM, oy * MM, (zc + 0.35) * MM)))
                rowb.append(bm.verts.new((ox * MM, oy * MM, (zc - 0.25) * MM)))
            top.append(rowt); bot.append(rowb)
        for li in range(nl):
            for wi in range(nw - 1):
                bm.faces.new((top[li][wi], top[li][wi + 1], top[li + 1][wi + 1], top[li + 1][wi]))
                bm.faces.new((bot[li][wi], bot[li + 1][wi], bot[li + 1][wi + 1], bot[li][wi + 1]))
            bm.faces.new((top[li][0], top[li + 1][0], bot[li + 1][0], bot[li][0]))
            bm.faces.new((top[li][-1], bot[li][-1], bot[li + 1][-1], top[li + 1][-1]))
        bm.faces.new([top[0][w] for w in range(nw)] + [bot[0][w] for w in range(nw)][::-1])
        bm.faces.new([top[-1][w] for w in range(nw)][::-1] + [bot[-1][w] for w in range(nw)])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        parts.append(xk.from_bmesh("Sepal", bm, mats["leaf"]))
    st = xk.prim("cylinder", "Stalk", mats["leaf"], loc=(0, 0, (z_top.max() + 1.8) * MM), radius=0.8 * MM,
                 depth=4.0 * MM, vertices=10)
    st.rotation_euler = (math.radians(12), 0, 0)
    parts.append(st)
    return parts


def make_pear(k, mats, rng):
    prof = [(0.0, 0.0), (4.5, 0.35), (8.0, 2.0), (10.3, 5.0), (10.9, 8.2), (10.2, 11.6), (8.4, 14.6),
            (6.4, 17.4), (5.2, 20.2), (4.4, 22.6), (3.3, 24.6), (1.6, 25.8), (0.0, 26.1)]
    ph = rng.uniform(0, 2 * math.pi)
    lean = rng.uniform(0.6, 1.4)

    def fn(U, V):
        r, z = interp_profile(prof, V)
        th = 2 * math.pi * U
        r = r * (1 + 0.03 * np.sin(2 * th + ph) + 0.02 * np.sin(3 * th))
        X = r * np.cos(th) + lean * (z / 26.0) ** 2
        return X, r * np.sin(th), z

    o = param_mesh(f"Pear_{k}", 52, 40, fn, mats["pear"])
    # clove stalk at the top (dried flower stem)
    st = xk.tube("CloveStalk", [((lean - 0.1) * MM, 0, 25.4 * MM), ((lean + 0.4) * MM, 0, 28.5 * MM),
                                ((lean + 1.3) * MM, 0.2 * MM, 31.0 * MM)], 0.55 * MM, mats["clove"], res=4, bevel_res=1)
    return [o, st]


def make_orange(k, mats, rng):
    R = 11.0
    n = 280
    ga = math.pi * (3 - math.sqrt(5))
    pts = []
    for i in range(n):
        zz = 1 - 2 * (i + 0.5) / n
        rr = math.sqrt(1 - zz * zz)
        a = i * ga + rng.uniform(-0.15, 0.15)
        pts.append((rr * math.cos(a), rr * math.sin(a), zz))
    pts = np.array(pts)

    def fn(U, V):
        th = 2 * math.pi * U
        ph = math.pi * V - math.pi / 2
        D = np.stack([np.cos(ph) * np.cos(th), np.cos(ph) * np.sin(th), np.sin(ph)], -1)
        dots = D @ pts.T
        ang = np.arccos(np.clip(dots.max(-1), -1, 1)) * R
        dent = 0.3 * np.exp(-(ang / 0.62) ** 2)
        rr = R - dent
        # stem-end and blossom-end slight flattening
        rz = 0.94
        X = rr * D[..., 0]; Y = rr * D[..., 1]; Z = rr * D[..., 2] * rz + R * rz
        return X, Y, Z

    o = param_mesh(f"Orange_{k}", 72, 46, fn, mats["orange"])
    top = 2 * R * 0.94
    clove = xk.prim("uv_sphere", "CloveBud", mats["clove"], loc=(0, 0, (top + 0.3) * MM), radius=1.2 * MM,
                    segments=12, ring_count=8)
    clove.scale = (1, 1, 0.7)
    parts = [o, clove]
    # four little clove sepals
    for i in range(4):
        a = math.pi / 2 * i + 0.4
        sp = xk.prim("cone", "CloveSepal", mats["clove"], loc=(1.3 * math.cos(a) * MM, 1.3 * math.sin(a) * MM, (top + 0.2) * MM),
                     radius1=0.6 * MM, radius2=0.05 * MM, depth=1.6 * MM, vertices=6)
        sp.rotation_euler = (0, math.radians(70), a)
        parts.append(sp)
    return parts


def make_banana(k, mats, rng):
    L = 33.0
    Rarc = 22.0
    half = L / 2 / Rarc

    def centre(t):
        a = -half + 2 * half * t
        return Rarc * np.sin(a), Rarc * (1 - np.cos(a))      # x, z (smile: ends up)

    def fn(U, V):
        t = V
        cx, cz = centre(t)
        a = -half + 2 * half * t
        tx, tz = np.cos(a), np.sin(a)
        nx_, nz_ = -tz, tx                                       # in-plane normal (up)
        rb = 5.6 * np.sin(np.pi * np.clip(t, 0, 1)) ** 0.42
        rb = np.where(t > 0.90, 5.6 * np.sin(np.pi * 0.90) ** 0.42 * (1 - (t - 0.90) / 0.10 * 0.45), rb)
        rb = rb * np.sqrt(np.clip((1 - t) / 0.025, 0, 1))         # blunt cut stalk end closes to the pole
        th = 2 * math.pi * U
        r = rb * (1 + 0.07 * np.cos(5 * th))                     # five ridges
        by = r * np.cos(th); bn = r * np.sin(th) * 0.95
        X = cx + nx_ * bn; Z = cz + nz_ * bn; Y = by
        return X, Y, Z

    o = param_mesh(f"Banana_{k}", 40, 44, fn, mats["banana"])
    # dark stalk end
    cx, cz = centre(1.0)
    a = half
    st = xk.prim("cylinder", "BananaStalk", mats["stalk"], loc=((cx + 1.2 * math.cos(a)) * MM, 0, (cz + 1.2 * math.sin(a)) * MM),
                 radius=1.4 * MM, depth=3.0 * MM, vertices=10)
    st.rotation_euler = (0, math.pi / 2 - a, 0)
    # lift so the lowest point is z=0 (done by caller via bounds)
    return [o, st]


# ------------------------------------------------------------------ cups and box
def make_cup(name, cx, cy, m, rng):
    nseg = 60
    bm = bmesh.new()
    rows = []
    ctr = bm.verts.new((cx * MM, cy * MM, (FLOOR_Z + CUP_T / 2) * MM))
    for r in (5.0, 9.5, CUP_RB - 0.9):
        rows.append([bm.verts.new(((cx + r * math.cos(2 * math.pi * i / nseg)) * MM,
                                   (cy + r * math.sin(2 * math.pi * i / nseg)) * MM, (FLOOR_Z + CUP_T / 2) * MM))
                     for i in range(nseg)])
    tw = rng.uniform(0, 1)
    for j in range(0, 8):
        f = j / 7
        z = FLOOR_Z + CUP_T / 2 + (0.0 if j == 0 else 0.6 + (CUP_H - 0.6) * (j - 1) / 6)
        rb = CUP_RB if j == 0 else CUP_RB + 0.25 + (CUP_RT - CUP_RB) * (j - 1) / 6
        amp = PLEAT * (0.35 + 0.65 * f)
        ring = []
        for i in range(nseg):
            a = 2 * math.pi * (i + 0.15 * tw * f) / nseg
            r = rb + (amp if i % 2 == 0 else -amp)
            ring.append(bm.verts.new(((cx + r * math.cos(a)) * MM, (cy + r * math.sin(a)) * MM, z * MM)))
        rows.append(ring)
    for i in range(nseg):
        bm.faces.new((ctr, rows[0][i], rows[0][(i + 1) % nseg]))
    for ra, rb_ in zip(rows, rows[1:]):
        for i in range(nseg):
            i1 = (i + 1) % nseg
            bm.faces.new((ra[i], rb_[i], rb_[i1], ra[i1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, m, smooth=False)
    md = o.modifiers.new("Solid", 'SOLIDIFY'); md.thickness = CUP_T * MM; md.offset = 0.0
    return o


def cup_inner_r(z_rel):
    """inner clear radius of the cup wall at height z_rel above the cup floor (pleat valleys)."""
    return CUP_RB + 0.25 + (CUP_RT - CUP_RB) * np.clip((z_rel - 0.6) / (CUP_H - 0.6), 0, 1) - PLEAT - 0.35


def tray(name, w, h, t, tf, m_out, m_in, flip=False):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= w * MM; v.co.y *= w * MM; v.co.z = (v.co.z + 0.5) * h * MM
    top = [f for f in bm.faces if f.normal.z > 0.9][0]
    ins = bmesh.ops.inset_region(bm, faces=[top], thickness=t * MM, depth=0)
    ret = bmesh.ops.extrude_face_region(bm, geom=[top])
    nv = [e for e in ret['geom'] if isinstance(e, bmesh.types.BMVert)]
    for v in nv: v.co.z -= (h - tf) * MM
    bmesh.ops.delete(bm, geom=[top], context='FACES')
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    hw = (w / 2 - t) * MM - 1e-6
    for f in bm.faces:
        c = f.calc_center_median()
        inside = abs(c.x) < hw + 1e-5 and abs(c.y) < hw + 1e-5 and c.z > (tf - 0.01) * MM and c.z < (h - 0.01) * MM
        f.material_index = 1 if inside else 0
    if flip:
        for v in bm.verts:
            v.co.y = -v.co.y; v.co.z = h * MM - v.co.z      # 180 deg about X (orientation preserved)
    uvl = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for lp in f.loops:
            lp[uvl].uv = (lp.vert.co.x / (w * MM) + 0.5, lp.vert.co.y / (w * MM) + 0.5)
    me = xk.bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    o = xk.link(xk.bpy.data.objects.new(name, me))
    o.data.materials.append(m_out); o.data.materials.append(m_in)
    xk.bevel(o, width=0.5 * MM, segments=2, angle=40)
    return o


def lid_texture():
    S = 1024
    y, x = np.meshgrid((np.arange(S) + 0.5) / S, (np.arange(S) + 0.5) / S, indexing='ij')
    red = np.array([0.382, 0.051, 0.086]); gold = np.array([0.86, 0.66, 0.30])   # sRGB texture values (tray red = linear 0.12)
    n = noise2(S, S, 5, 40) * 0.03
    base = red[None, None, :] * (1 + n[..., None])
    ink = np.zeros((S, S))
    px = 1.0 / S

    def box_line(inset, wdt):
        d = np.minimum(np.minimum(x - inset, 1 - inset - x), np.minimum(y - inset, 1 - inset - y))
        return np.clip(1 - np.abs(d) / wdt, 0, 1) * ((d > -wdt))
    # lid top spans u,v 0.012..0.988 (sides wrap around the edge in the planar projection)
    ink = np.maximum(ink, box_line(0.07, 0.004))
    ink = np.maximum(ink, box_line(0.085, 0.0015))
    # central snowflake: 6 arms with side branches
    cx, cy = 0.5, 0.5
    segs = []
    for i in range(6):
        a = math.pi / 6 + i * math.pi / 3
        ca, sa = math.cos(a), math.sin(a)
        segs.append((cx, cy, cx + 0.2 * ca, cy + 0.2 * sa))
        for dpos, bl in ((0.08, 0.05), (0.14, 0.035)):
            bx, by = cx + dpos * ca, cy + dpos * sa
            for sgn in (1, -1):
                b = a + sgn * math.pi / 4
                segs.append((bx, by, bx + bl * math.cos(b), by + bl * math.sin(b)))
    for (x0, y0, x1, y1) in segs:
        dx, dy = x1 - x0, y1 - y0
        t = np.clip(((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy), 0, 1)
        d = np.hypot(x - (x0 + t * dx), y - (y0 + t * dy))
        ink = np.maximum(ink, np.clip(1 - (d - 0.004) / (2 * px), 0, 1))
    # ring of small dots around the snowflake
    r = np.hypot(x - cx, y - cy); th = np.arctan2(y - cy, x - cx)
    dth = (th % (2 * math.pi / 36)) - math.pi / 36
    d = np.hypot(r - 0.27, r * dth)
    ink = np.maximum(ink, np.clip(1 - (d - 0.006) / (2 * px), 0, 1))
    # holly-berry clusters in the four corners
    for (ux, uy) in ((0.14, 0.14), (0.86, 0.14), (0.14, 0.86), (0.86, 0.86)):
        for k in range(3):
            a = k * 2 * math.pi / 3 + 0.5
            d = np.hypot(x - ux - 0.012 * math.cos(a), y - uy - 0.012 * math.sin(a))
            ink = np.maximum(ink, np.clip(1 - (d - 0.01) / (2 * px), 0, 1))
    col = base * (1 - ink[..., None]) + gold[None, None, :] * ink[..., None]
    img = np.ones((S, S, 4), np.float32); img[..., :3] = col
    return img


def build():
    import bpy
    xk.bpy = bpy
    rng = np.random.default_rng(21)
    # ---- materials
    red_paper = xk.mat("Red paperboard", (0.12, 0.004, 0.008), rough=0.55, coat=0.15)
    gold_liner = xk.mat("Gold foil liner", (0.80, 0.60, 0.26), rough=0.35, metal=0.85)
    lid_print = xk.image_mat("Lid print", lid_texture(), rough=0.5, coat=0.2)
    cup_paper = xk.mat("Brown glassine cup", (0.16, 0.075, 0.03), rough=0.42, coat=0.3)
    H = 256
    straw = xk.image_mat("Marzipan strawberry", tex(H, H, lambda u, v: mix((0.62, 0.035, 0.035), (0.45, 0.02, 0.03),
                                                                     np.clip(1 - v * 1.6, 0, 1) * 0.6 + 0.08 * noise2(H, H, 1, 12))), rough=0.55)
    pear_n = noise2(H, H, 2, 10)

    def pear_tex(u, v):
        blush = np.clip(np.cos(2 * math.pi * (u - 0.25)) * 1.2 - 0.25 + 0.3 * pear_n, 0, 1) * np.clip(np.sin(math.pi * v) * 1.4, 0, 1)
        c = mix((0.62, 0.62, 0.13), (0.58, 0.12, 0.05), blush * 0.85)
        rs = np.random.default_rng(4).random(u.shape)
        speck = (rs > 0.993).astype(float)
        return c * (1 - speck[..., None] * 0.55)
    pear = xk.image_mat("Marzipan pear", tex(H, H, pear_tex), rough=0.6)
    orange = xk.image_mat("Marzipan orange", tex(H, H, lambda u, v: mix((0.86, 0.30, 0.015), (0.72, 0.22, 0.01),
                                                                    np.clip(0.5 + 0.5 * noise2(H, H, 3, 14), 0, 1) * 0.6)), rough=0.5)
    ban_n = noise2(H, H, 6, 16)

    def ban_tex(u, v):
        c = mix((0.86, 0.66, 0.13), (0.78, 0.56, 0.10), np.clip(0.5 + ban_n, 0, 1) * 0.5)
        ridge = np.clip(1 - np.abs(((u * 5) % 1.0) - 0.0) / 0.03, 0, 1) + np.clip(1 - np.abs(((u * 5) % 1.0) - 1.0) / 0.03, 0, 1)
        ridge *= np.clip(np.sin(math.pi * v) * 2 - 0.2, 0, 1) * 0.55
        tips = np.clip((0.07 - v) / 0.04, 0, 1) + np.clip((v - 0.9) / 0.05, 0, 1)
        rs = np.random.default_rng(8).random(u.shape)
        spots = (rs > 0.996).astype(float) * 0.8
        t = np.clip(ridge + tips + spots, 0, 1)
        return mix(c, (0.20, 0.09, 0.03), t)
    banana = xk.image_mat("Marzipan banana", tex(H, H, ban_tex), rough=0.55)
    mats = dict(straw=straw, pear=pear, orange=orange, banana=banana,
                seed=xk.mat("Seed (marzipan, yellow)", (0.75, 0.52, 0.12), rough=0.5),
                leaf=xk.mat("Green marzipan", (0.10, 0.32, 0.05), rough=0.55),
                clove=xk.mat("Clove", (0.09, 0.045, 0.02), rough=0.75),
                stalk=xk.mat("Banana stalk", (0.16, 0.08, 0.03), rough=0.7))

    # ---- box tray, with its lid stood on edge behind it, printed face forward, leaning on the tray's back rim
    BX = 0.0
    base = tray("BoxTray", BOX, BOX_H, WALL, FLOOR, red_paper, gold_liner)
    LID = BOX + 3.4; LID_H = 31.0
    lid = tray("BoxLid", LID, LID_H, 1.4, 1.4, lid_print, gold_liner, flip=True)
    beta = math.radians(13)
    Ey, Ez = BOX / 2 + 0.25, BOX_H - 0.25            # tray back top edge (bevelled corner)
    tz = (LID / 2) * math.cos(beta) + LID_H * math.sin(beta)
    ty = Ey + (LID_H + 0.3 + math.sin(beta) * (Ez - tz)) / math.cos(beta)
    from mathutils import Matrix
    lid.matrix_world = Matrix.Translation((0, ty * MM, tz * MM)) @ Matrix.Rotation(math.pi / 2 + beta, 4, 'X')

    # ---- 4x4 fruits in cups (Latin square so every row and column has one of each)
    order = [(0, 1, 2, 3), (2, 3, 0, 1), (1, 0, 3, 2), (3, 2, 1, 0)]
    makers = [make_strawberry, make_pear, make_orange, make_banana]
    for i in range(4):
        for j in range(4):
            cx = BX + (j - 1.5) * CELL; cy = (1.5 - i) * CELL
            make_cup(f"Cup_{i}{j}", cx, cy, cup_paper, rng)
            kind = order[i][j]
            parts = makers[kind](i * 4 + j, mats, rng)
            bpy.context.view_layer.update()
            # gather all vertices of the fruit (mm, local), apply yaw, fit it into the cup
            yaw = rng.uniform(0, 2 * math.pi) if kind != 3 else math.radians(45 + 90 * rng.integers(0, 4)) + rng.uniform(-0.2, 0.2)
            dg = bpy.context.evaluated_depsgraph_get()
            allv = []
            for p in parts:
                for v in p.data.vertices:
                    allv.append(tuple(p.matrix_world @ v.co))
            V = np.array(allv) / MM
            c, s_ = math.cos(yaw), math.sin(yaw)
            Vr = V.copy(); Vr[:, 0] = c * V[:, 0] - s_ * V[:, 1]; Vr[:, 1] = s_ * V[:, 0] + c * V[:, 1]
            Vr[:, 2] -= Vr[:, 2].min()
            rad = np.hypot(Vr[:, 0], Vr[:, 1])
            floor_top = FLOOR_Z + CUP_T + 0.08
            lift = 0.0
            for _ in range(200):
                zr = Vr[:, 2] + lift
                ok = (rad <= cup_inner_r(zr)) | (zr > CUP_H + 0.5)
                if ok.all():
                    break
                lift += 0.2
            for p in parts:
                p.matrix_world = __import__("mathutils").Matrix.Translation((cx * MM, cy * MM, (floor_top + lift - V[:, 2].min()) * MM)) \
                    @ __import__("mathutils").Matrix.Rotation(yaw, 4, 'Z') @ p.matrix_world
    # ---- centre the whole set on X/Y
    bpy.context.view_layer.update()
    from mathutils import Vector, Matrix as _M
    mn = Vector((1e9, 1e9, 1e9)); mx = Vector((-1e9, -1e9, -1e9))
    for o in bpy.context.scene.objects:
        if o.type == 'MESH':
            for v in o.data.vertices:
                w = o.matrix_world @ v.co
                mn = Vector(map(min, mn, w)); mx = Vector(map(max, mx, w))
    sh = _M.Translation((-(mn.x + mx.x) / 2, -(mn.y + mx.y) / 2, -mn.z))
    for o in bpy.context.scene.objects:
        if o.parent is None:
            o.matrix_world = sh @ o.matrix_world
