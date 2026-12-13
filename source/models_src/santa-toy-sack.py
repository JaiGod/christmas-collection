"""Santa's toy sack: a filled burlap (jute hessian) sack, gathered at the neck and tied with a red velvet ribbon
bow, the frilled mouth overflowing with wrapped presents, a teddy bear and a toy drum; one present has tumbled out.
Reference: burlap 'Santa sack' / drawstring gift sack, flat size about 70 x 90 cm (27 x 36 in), sewn from two panels
with side seams (which give the filled sack its 'dog-ear' bottom corners). Filled and standing it is ~55 cm across
and ~62 cm to the frilled mouth. Burlap: open plain weave of ~4 mm jute yarns. Presents sized like real boxes
(shirt box 20 x 15 x 14 cm etc.), 30 cm teddy bear (head ~11 cm wide), 12 cm toy drum."""
import math, bmesh, bpy
import numpy as np
from mathutils import Vector, Matrix, Euler
import xk

META = dict(name="Santa's Toy Sack", category="Santa & Clothing",
            real_size="sack about 55 x 50 cm, 63 cm to the frilled mouth; 77 cm tall with the presents (made from a 70 x 90 cm flat sack)",
            description="Burlap sack gathered with a red velvet ribbon bow, its frilled mouth overflowing with wrapped presents, a peeking teddy bear and a toy drum, one gift tumbled out on the floor.",
            reference="Two-panel burlap drawstring Santa sack (70 x 90 cm flat), real gift-box sizes, 30 cm teddy bear, 12 cm toy drum")

Z_TIE = 0.505
TH0 = math.radians(-58)          # direction facing the viewer (front)


# ------------------------------------------------------------------ helpers
def smooth(t):
    t = min(1.0, max(0.0, t)); return t * t * (3 - 2 * t)


def blur(a, k, ax):
    return np.apply_along_axis(lambda c: np.convolve(np.r_[c[-k:], c, c[:k]], np.ones(k) / k, 'same')[k:-k], ax, a)


def catmull(pts, n):
    P = [Vector(p) for p in pts]
    P = [P[0] * 2 - P[1]] + P + [P[-1] * 2 - P[-2]]
    out = []
    for s in range(len(P) - 3):
        p0, p1, p2, p3 = P[s:s + 4]
        for k in range(n):
            t = k / n
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2])
    return out


def strip(name, pts, wdirs, width, thick, m, per=6, taper_end=None, closed=False):
    """Flat ribbon with real thickness along a smooth path; wdirs = width direction per control point.
    taper_end='v' cuts a dovetail (V) notch into the free end, as ribbon ends are trimmed."""
    if closed:
        pts = list(pts) + [pts[0], pts[1]]; wdirs = list(wdirs) + [wdirs[0], wdirs[1]]
    C = catmull(pts, per); Wd = catmull(wdirs, per)
    if closed:
        C = C[per:-per]; Wd = Wd[per:-per]
    bm = bmesh.new(); rows = []
    L = len(C)
    for i, c in enumerate(C):
        if closed:
            t = (C[(i + 1) % L] - C[(i - 1) % L]).normalized()
        else:
            t = (C[min(i + 1, L - 1)] - C[max(i - 1, 0)]).normalized()
        w = Wd[i] - t * Wd[i].dot(t); w.normalize()
        n = t.cross(w).normalized()
        hw, ht = w * width / 2, n * thick / 2
        back = (-t * width * 0.45) if (taper_end == 'v' and i == L - 1) else Vector()
        row = [c - hw - ht, c - ht + back, c + hw - ht, c + hw + ht, c + ht + back, c - hw + ht]
        rows.append([bm.verts.new(p) for p in row])
    nr = len(rows)
    for i in range(nr - 1 + (1 if closed else 0)):
        r0, r1 = rows[i], rows[(i + 1) % nr]
        for j in range(6):
            bm.faces.new((r0[j], r0[(j + 1) % 6], r1[(j + 1) % 6], r1[j]))
    if not closed:
        for r in (rows[0], rows[-1]):
            bm.faces.new((r[0], r[1], r[4], r[5])); bm.faces.new((r[1], r[2], r[3], r[4]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m)


def box_uv(o, tile):
    """Box-projected UVs in object space so patterns keep real size on every face."""
    me = o.data
    if not me.uv_layers: me.uv_layers.new(name="UVMap")
    uv = me.uv_layers.active.data
    for p in me.polygons:
        nx, ny, nz = (abs(c) for c in p.normal)
        for li in p.loop_indices:
            v = me.vertices[me.loops[li].vertex_index].co
            if nz >= nx and nz >= ny: u, w = v.x, v.y
            elif nx >= ny: u, w = v.y, v.z
            else: u, w = v.x, v.z
            uv[li].uv = (u / tile + 0.5, w / tile + 0.5)


def rbox(name, sx, sy, sz, m, bev=0.002):
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts: v.co = Vector((v.co.x * sx, v.co.y * sy, v.co.z * sz))
    o = xk.from_bmesh(name, bm, m, smooth=False)
    if bev: xk.bevel(o, bev, 2)
    return o


def ellipsoid(name, r, m, seg=40, rings=24):
    o = xk.prim("uv_sphere", name, m, segments=seg, ring_count=rings, radius=1.0)
    for v in o.data.vertices: v.co = Vector((v.co.x * r[0], v.co.y * r[1], v.co.z * r[2]))
    return o


def group(name, objs, loc, rot):
    e = xk.link(bpy.data.objects.new(name, None))
    for o in objs: o.parent = e
    e.location = loc; e.rotation_euler = Euler(rot)
    return e


# ------------------------------------------------------------------ textures
def burlap_tex(n=256, threads=24, seed=1):
    rng = np.random.default_rng(seed)
    p = n / threads
    x = np.arange(n)
    ix, fx = (x // p).astype(int), (x % p) / p
    tw = rng.uniform(0.80, 1.12, threads); tf = rng.uniform(0.80, 1.12, threads)
    # yarn cross-section profile; a little hairiness noise
    prof = lambda f: np.clip(np.sin(np.pi * np.clip((f - 0.08) / 0.84, 0, 1)), 0, 1) ** 0.6
    warp = prof(fx)[None, :] * tw[ix][None, :]           # vertical yarns (vary along x)
    weft = prof(fx)[:, None] * tf[ix][:, None]           # horizontal yarns
    over = ((ix[:, None] + ix[None, :]) % 2 == 0)        # plain weave over/under
    v = np.where(over, np.maximum(warp * 1.0, weft * 0.75), np.maximum(weft * 1.0, warp * 0.75))
    gap = (warp < 0.05) & (weft < 0.05)
    v = np.where(gap, 0.18, 0.45 + 0.55 * v)
    hair = blur(rng.normal(0, 1, (n, n)), 2, 1) * 0.06
    v = np.clip(v + hair, 0.1, 1.15)
    img = np.ones((n, n, 4), np.float32)
    base = np.array([0.37, 0.25, 0.125])
    for c in range(3): img[..., c] = np.clip(base[c] * v * (1 + 0.04 * (c == 0)), 0, 1)
    return img


def paper_tex(kind, n=256):
    img = np.ones((n, n, 4), np.float32)
    yy, xx = np.mgrid[0:n, 0:n]
    if kind == 'red':        # red with thin gold diagonal pinstripes
        img[..., :3] = (0.52, 0.03, 0.04)
        s = ((xx + yy) % 64) < 5
        img[s, 0], img[s, 1], img[s, 2] = 0.85, 0.65, 0.28
    elif kind == 'green':    # green with white polka dots
        img[..., :3] = (0.03, 0.22, 0.10)
        for ox, oy in ((0, 0), (32, 32)):
            d = np.hypot(((xx - ox) % 64) - 32, ((yy - oy) % 64) - 32)
            img[d < 9, 0], img[d < 9, 1], img[d < 9, 2] = 0.92, 0.92, 0.88
    elif kind == 'stripe':   # white with red candy stripes
        img[..., :3] = (0.90, 0.88, 0.84)
        s = (xx % 64) < 22
        img[s, 0], img[s, 1], img[s, 2] = 0.60, 0.04, 0.05
    elif kind == 'kraft':    # kraft paper with small white snowflake dots
        rng = np.random.default_rng(3)
        img[..., :3] = np.array((0.42, 0.27, 0.14)) * (1 + rng.normal(0, 0.03, (n, n)))[..., None]
        d = np.hypot(((xx) % 43) - 21, ((yy) % 43) - 21)
        img[d < 4, 0], img[d < 4, 1], img[d < 4, 2] = 0.9, 0.9, 0.88
    return np.clip(img, 0, 1)


def mohair_tex(n=256, seed=5):
    rng = np.random.default_rng(seed)
    a = blur(blur(rng.normal(0, 1, (n, n)), 9, 0), 2, 1); a /= a.std()
    v = np.clip(1 + 0.13 * a, 0.7, 1.3)
    img = np.ones((n, n, 4), np.float32)
    base = (0.50, 0.30, 0.12)
    for c in range(3): img[..., c] = np.clip(base[c] * v ** (1 + 0.2 * c), 0, 1)
    return img


# ------------------------------------------------------------------ the sack surface
PROFILE = [(0.0, 0.0), (0.15, 0.0), (0.205, 0.010), (0.240, 0.036), (0.258, 0.085), (0.265, 0.150), (0.260, 0.220),
           (0.243, 0.290), (0.214, 0.355), (0.176, 0.415), (0.142, 0.462), (0.120, 0.495), (0.117, Z_TIE),
           (0.122, 0.518), (0.140, 0.542), (0.163, 0.568), (0.185, 0.595), (0.200, 0.618), (0.207, 0.632)]
_rng = np.random.default_rng(21)
FOLD_PH = _rng.uniform(0, 2 * math.pi, 6)
BUMPS = [  # (theta, z, amplitude, width, sharpness) - contents pressing on the cloth
    (math.radians(-40), 0.17, 0.020, 0.07, 1.0), (math.radians(-95), 0.27, 0.016, 0.05, 0.6),
    (math.radians(20), 0.10, 0.018, 0.08, 1.0), (math.radians(150), 0.22, 0.020, 0.09, 1.0),
    (math.radians(-150), 0.33, 0.014, 0.05, 0.6), (math.radians(75), 0.30, 0.016, 0.06, 0.6),
]


CREASES = []
for _k in range(14):
    CREASES.append((_rng.uniform(-math.pi, math.pi), _rng.uniform(0.06, 0.40), _rng.uniform(0, math.pi),
                    _rng.uniform(0.05, 0.09), _rng.choice([-1, 1]) * _rng.uniform(0.0035, 0.007), _rng.uniform(0.07, 0.13)))


def prof_r(z):
    for (r0, z0), (r1, z1) in zip(PROFILE, PROFILE[1:]):
        if z0 <= z <= z1 and z1 > z0:
            t = (z - z0) / (z1 - z0); return r0 + (r1 - r0) * t
    return PROFILE[-1][0]


def sack_r(th, z, r):
    """Displaced radius at angle th for a profile point (r, z)."""
    # two-panel sack: slightly wider across the side seams (x axis)
    r *= 1 + 0.05 * math.cos(2 * th)
    # gathers converging to the tie; zero right at the tie where the ribbon squeezes them
    tie = 1 - math.exp(-((z - Z_TIE) / 0.016) ** 2)
    env = smooth((z - 0.34) / 0.12) * tie
    if z > Z_TIE: env *= 1.25
    f = (0.55 * math.sin(13 * th + FOLD_PH[0]) + 0.30 * math.sin(7 * th + FOLD_PH[1] + 3 * z)
         + 0.25 * math.sin(19 * th + FOLD_PH[2]))
    r *= 1 + 0.085 * env * f
    # side seam creases and dog-ear corners at the bottom of the seams
    for ts in (0.0, math.pi):
        d = math.atan2(math.sin(th - ts), math.cos(th - ts))
        r -= 0.003 * math.exp(-(d * r / 0.006) ** 2) * smooth(z / 0.05) * (1 - smooth((z - 0.45) / 0.05))
        r += 0.028 * math.exp(-(d * 0.26 / 0.035) ** 2) * math.exp(-((z - 0.035) / 0.030) ** 2)
    # contents pressing out
    for (tb, zb, a, w, sh) in BUMPS:
        d = math.atan2(math.sin(th - tb), math.cos(th - tb)) * 0.25
        dist = math.hypot(d, z - zb) / w
        r += a * math.exp(-dist ** (2 - sh))
    # random cloth creases (localised ridges / valleys of the stiff burlap)
    for (tc, zc, dirn, wl, amp, rad) in CREASES:
        du = math.atan2(math.sin(th - tc), math.cos(th - tc)) * 0.25
        dz = z - zc
        patch = math.exp(-(du * du + dz * dz) / (rad * rad))
        if patch < 0.02: continue
        ph = (du * math.cos(dirn) + dz * math.sin(dirn)) / wl * math.pi
        r += amp * patch * math.exp(-(math.sin(ph) / 0.35) ** 2)
    # belly slumps a little to the front
    r += 0.010 * math.cos(th - TH0) * math.exp(-((z - 0.12) / 0.10) ** 2)
    return r


def rim_dz(th):
    return 0.010 * math.sin(3 * th + 1.0) + 0.006 * math.sin(7 * th + 2.0)


def surf_point(th, z, off=0.0):
    r = sack_r(th, z, prof_r(z)) + off
    return Vector((r * math.cos(th), r * math.sin(th), z))


def build_sack(burlap):
    NU = 160
    # resample profile by arc length
    P = catmull([Vector((r, 0, z)) for r, z in PROFILE], 8)
    acc = [0.0]
    for a, b in zip(P, P[1:]): acc.append(acc[-1] + (b - a).length)
    tot = acc[-1]
    NV = 110
    samp = []
    for k in range(NV + 1):
        s = tot * k / NV
        i = max(0, min(len(acc) - 2, next((j for j in range(len(acc) - 1) if acc[j + 1] >= s), len(acc) - 2)))
        t = (s - acc[i]) / max(1e-9, acc[i + 1] - acc[i])
        q = P[i].lerp(P[i + 1], t); samp.append((q.x, q.z, s))
    TILE = 0.096
    nu_tiles = 18
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    centre = bm.verts.new((0, 0, 0.0))
    rows = []
    for k, (r, z, s) in enumerate(samp):
        if k == 0: continue
        row = []
        for j in range(NU):
            th = 2 * math.pi * j / NU
            rr = sack_r(th, z, r)
            zz = z + (rim_dz(th) * smooth((z - 0.56) / 0.07) if z > 0.56 else 0)
            if z < 0.004: rr = r * (1 + 0.05 * math.cos(2 * th))
            row.append(bm.verts.new((rr * math.cos(th), rr * math.sin(th), zz)))
        rows.append((row, s))
    for j in range(NU):
        f = bm.faces.new((centre, rows[0][0][(j + 1) % NU], rows[0][0][j]))
        for l in f.loops: l[uvl].uv = (l.vert.co.x / TILE, l.vert.co.y / TILE)
    for (r0, s0), (r1, s1) in zip(rows, rows[1:]):
        for j in range(NU):
            f = bm.faces.new((r0[j], r0[(j + 1) % NU], r1[(j + 1) % NU], r1[j]))
            for l, (uu, vv) in zip(f.loops, ((j, s0), (j + 1, s0), (j + 1, s1), (j, s1))):
                l[uvl].uv = (uu / NU * nu_tiles, vv / TILE)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    sack = xk.from_bmesh("Burlap sack", bm, burlap)
    md = sack.modifiers.new("Cloth thickness", 'SOLIDIFY'); md.thickness = 0.0025; md.offset = -1
    return sack


# ------------------------------------------------------------------ props
def gift(name, size, paper, ribbon, tile=0.10, bow=True, rw=0.020):
    sx, sy, sz = size
    objs = []
    b = rbox(name + " box", sx, sy, sz, paper, bev=0.0025); box_uv(b, tile); objs.append(b)
    # ribbon bands crossing over the top and under the base (slightly proud of the paper)
    objs.append(rbox(name + " ribbon x", sx + 0.0016, rw, sz + 0.0016, ribbon, bev=0.0006))
    objs.append(rbox(name + " ribbon y", rw * 1.001, sy + 0.0019, sz + 0.0019, ribbon, bev=0.0006))
    if bow:
        zt = sz / 2 + 0.0012
        k = min(sx, sy) / 0.15
        for s in (-1, 1):
            loop = [(0, 0, zt), (s * 0.018 * k, 0.004, zt + 0.020 * k), (s * 0.046 * k, 0.006, zt + 0.026 * k),
                    (s * 0.056 * k, 0.003, zt + 0.010 * k), (s * 0.030 * k, -0.002, zt + 0.002), (s * 0.004, 0, zt + 0.001)]
            objs.append(strip(name + " bow loop", loop, [(0, 1, 0)] * len(loop), rw * 0.95, 0.0007, ribbon, per=6))
            tail = [(s * 0.004, 0, zt + 0.001), (s * 0.02 * k, -s * 0.02 * k, zt + 0.001), (s * 0.035 * k, -s * 0.045 * k, zt + 0.0012)]
            objs.append(strip(name + " bow tail", tail, [(1, s * 0.4, 0)] * 3, rw * 0.9, 0.0007, ribbon, per=4, taper_end='v'))
        kn = ellipsoid(name + " bow knot", (0.010 * k + 0.003, rw * 0.55, 0.008), ribbon, seg=16, rings=10)
        kn.location = (0, 0, zt + 0.004); objs.append(kn)
    return objs


def teddy(mohair, felt, black):
    objs = []
    head = ellipsoid("Teddy head", (0.056, 0.052, 0.050), mohair, seg=48, rings=28); objs.append(head)
    muz = ellipsoid("Teddy muzzle", (0.027, 0.022, 0.021), felt, seg=32, rings=18)
    muz.location = (0.0, -0.040, -0.016); objs.append(muz)
    nose = ellipsoid("Teddy nose", (0.011, 0.006, 0.0075), black, seg=20, rings=12)
    nose.location = (0.0, -0.0605, -0.009); objs.append(nose)
    objs.append(xk.tube("Teddy mouth", [(0, -0.0625, -0.015), (0, -0.0615, -0.023), (-0.007, -0.0575, -0.028)], 0.0008, black, res=4, bevel_res=1))
    objs.append(xk.tube("Teddy mouth", [(0, -0.0615, -0.023), (0.007, -0.0575, -0.028)], 0.0008, black, res=4, bevel_res=1))
    for s in (-1, 1):
        eye = xk.prim("uv_sphere", "Teddy eye", black, loc=(s * 0.022, -0.046, 0.010), radius=0.0062, segments=16, ring_count=10)
        objs.append(eye)
        ear = ellipsoid("Teddy ear", (0.022, 0.009, 0.020), mohair, seg=24, rings=14)
        ear.location = (s * 0.043, 0.004, 0.040); ear.rotation_euler = (math.radians(-10), 0, math.radians(-s * 20)); objs.append(ear)
        inner = ellipsoid("Teddy ear felt", (0.014, 0.003, 0.012), felt, seg=20, rings=10)
        inner.location = (s * 0.043 + s * 0.0, -0.0055, 0.038); inner.rotation_euler = ear.rotation_euler; objs.append(inner)
    return objs


def drum(red, white, cream, brass):
    objs = []
    R, H = 0.060, 0.072
    objs.append(xk.lathe("Drum shell", [(R, -H / 2 + 0.008), (R, H / 2 - 0.008)], red, segments=64, cap=False))
    xk.solidify(objs[-1], 0.003)
    for zs in (-1, 1):
        objs.append(xk.lathe("Drum hoop", [(R + 0.001, zs * H / 2 - 0.008), (R + 0.006, zs * H / 2 - 0.008), (R + 0.006, zs * H / 2),
                                           (R - 0.001, zs * H / 2), (R - 0.001, zs * H / 2 - 0.008)], white, segments=64))
    objs.append(xk.lathe("Drum head", [(0, H / 2 - 0.004), (R - 0.001, H / 2 - 0.004), (R - 0.001, H / 2 - 0.0025), (0, H / 2 - 0.0025)], cream, segments=64))
    zz = []
    for k in range(17):
        a = 2 * math.pi * k / 16
        z = (H / 2 - 0.011) * (1 if k % 2 == 0 else -1)
        zz.append(((R + 0.0035) * math.cos(a), (R + 0.0035) * math.sin(a), z))
    objs.append(xk.tube("Drum cord", zz[:-1], 0.0016, brass, closed=True, res=3, bevel_res=2))
    return objs


def build():
    burlap = xk.image_mat("Burlap", burlap_tex(), rough=0.95)
    b = burlap.node_tree.nodes.get("Principled BSDF"); b.inputs["Sheen Weight"].default_value = 0.4
    velvet = xk.mat("Red velvet", (0.22, 0.004, 0.010), rough=0.8, sheen=0.45)
    bv = velvet.node_tree.nodes.get("Principled BSDF")
    bv.inputs["Sheen Tint"].default_value = (0.9, 0.25, 0.3, 1); bv.inputs["Sheen Roughness"].default_value = 0.4
    gold_rib = xk.mat("Gold satin ribbon", (0.80, 0.58, 0.22), rough=0.25, metal=0.6)
    white_rib = xk.mat("White satin ribbon", (0.86, 0.85, 0.82), rough=0.3)
    red_rib = xk.mat("Red satin ribbon", (0.55, 0.02, 0.03), rough=0.3, coat=0.3)
    p_red = xk.image_mat("Paper red pinstripe", paper_tex('red'), rough=0.35, coat=0.3)
    p_green = xk.image_mat("Paper green dots", paper_tex('green'), rough=0.4)
    p_stripe = xk.image_mat("Paper candy stripe", paper_tex('stripe'), rough=0.4)
    p_kraft = xk.image_mat("Paper kraft", paper_tex('kraft'), rough=0.7)
    mohair = xk.image_mat("Mohair", mohair_tex(), rough=0.85)
    bm_ = mohair.node_tree.nodes.get("Principled BSDF"); bm_.inputs["Sheen Weight"].default_value = 1.0
    felt = xk.mat("Tan felt", (0.66, 0.50, 0.33), rough=0.95, sheen=0.5)
    black = xk.mat("Black glossy", (0.01, 0.01, 0.01), rough=0.15, coat=0.5)
    drum_red = xk.mat("Drum red lacquer", (0.55, 0.03, 0.03), rough=0.2, coat=0.8)
    drum_blue = xk.mat("Drum blue hoop", (0.03, 0.06, 0.25), rough=0.3, coat=0.5)
    cream = xk.mat("Drum head", (0.88, 0.85, 0.76), rough=0.6)
    brass = xk.mat("Brass", (0.85, 0.66, 0.32), rough=0.3, metal=1.0)

    build_sack(burlap)

    # ---- red velvet ribbon round the gathered neck, bow at the front
    NR = 48
    pts, wd = [], []
    for j in range(NR):
        th = 2 * math.pi * j / NR
        r = max(sack_r(th, z, prof_r(z)) for z in (Z_TIE - 0.016, Z_TIE - 0.008, Z_TIE, Z_TIE + 0.008, Z_TIE + 0.016))
        pts.append(Vector(((r + 0.004) * math.cos(th), (r + 0.004) * math.sin(th), Z_TIE)))
        wd.append(Vector((0, 0, 1)))
    strip("Velvet tie", pts, wd, 0.034, 0.0018, velvet, per=3, closed=True)
    c = surf_point(TH0, Z_TIE, 0.012)
    n = Vector((math.cos(TH0), math.sin(TH0), 0)); t = Vector((-math.sin(TH0), math.cos(TH0), 0)); up = Vector((0, 0, 1))
    kn = ellipsoid("Velvet knot", (0.020, 0.013, 0.021), velvet, seg=24, rings=14)
    kn.location = c; kn.rotation_euler = (0, 0, TH0 - math.pi / 2)
    for s in (-1, 1):
        loop = [c, c + t * s * 0.03 + up * 0.022 + n * 0.006, c + t * s * 0.075 + up * 0.030 + n * 0.004,
                c + t * s * 0.090 + up * 0.002 + n * 0.000, c + t * s * 0.065 - up * 0.020 + n * 0.004, c + t * s * 0.022 - up * 0.008 + n * 0.006, c + t * s * 0.004]
        strip("Velvet bow loop", loop, [n] * len(loop), 0.032, 0.0018, velvet, per=6)
        # tails follow the sack shoulder down and out
        tp, tw = [c + t * s * 0.006], [t]
        for k, z in enumerate((Z_TIE - 0.025, Z_TIE - 0.055, Z_TIE - 0.085, Z_TIE - 0.11, Z_TIE - 0.13)):
            th = TH0 + s * (0.07 + 0.16 * k / 4)
            tp.append(surf_point(th, z, 0.006 + 0.004 * (k == 0)))
            nn = Vector((math.cos(th), math.sin(th), 0)); tw.append(up.cross(nn).normalized() if True else nn)
        strip("Velvet bow tail", tp, tw, 0.030, 0.0018, velvet, per=6, taper_end='v')

    # ---- contents overflowing from the mouth
    group("Gift big red", gift("Gift big red", (0.20, 0.15, 0.14), p_red, gold_rib, rw=0.024),
          (-0.035, 0.050, 0.655), (math.radians(14), math.radians(-12), math.radians(28)))
    group("Gift green", gift("Gift green", (0.13, 0.11, 0.095), p_green, red_rib, rw=0.018),
          (0.085, -0.020, 0.630), (math.radians(-18), math.radians(16), math.radians(-35)))
    group("Gift stripe", gift("Gift stripe", (0.09, 0.09, 0.09), p_stripe, gold_rib, rw=0.014, bow=True),
          (-0.120, -0.060, 0.625), (math.radians(20), math.radians(24), math.radians(10)))
    tob = teddy(mohair, felt, black)
    # teddy peeking out at the front, facing the viewer, with one arm over the rim
    tg = group("Teddy bear", tob, (0.035, -0.100, 0.660), (math.radians(8), math.radians(-6), TH0 + math.pi / 2 - math.radians(10)))
    face = TH0 - math.radians(10)
    for sd in (-1, 1):
        a = face + sd * 0.50
        rr = sack_r(a, 0.632, prof_r(0.632)); zr = 0.632 + rim_dz(a)
        radial = Vector((math.cos(a), math.sin(a), 0))
        p_in = radial * (rr - 0.055) + Vector((0, 0, zr + 0.022))
        p_out = radial * (rr + 0.018) + Vector((0, 0, zr - 0.010))
        d = p_out - p_in
        arm = ellipsoid("Teddy arm", (d.length / 2 + 0.012, 0.021, 0.020), mohair, seg=32, rings=16)
        arm.location = (p_in + p_out) / 2
        arm.rotation_euler = d.to_track_quat('X', 'Z').to_euler()
        pad = ellipsoid("Teddy paw pad", (0.004, 0.016, 0.014), felt, seg=20, rings=10)
        pad.location = p_out + d.normalized() * (0.010) - Vector((0, 0, 0.004))
        pad.rotation_euler = d.to_track_quat('X', 'Z').to_euler()
    group("Toy drum", drum(drum_red, drum_blue, cream, brass), (0.110, 0.080, 0.675), (math.radians(-38), math.radians(30), 0.3))

    # ---- a present that has tumbled out onto the floor
    group("Gift kraft", gift("Gift kraft", (0.12, 0.10, 0.08), p_kraft, white_rib, rw=0.016),
          (0.31, -0.22, 0.0412), (0, 0, math.radians(-25)))
