"""Vertical wooden porch leaner sign, 5 ft.
Built like the common DIY/store leaner: two 1x6 pine boards (5.5 x 3/4 in actual) butted edge to edge and
held by two 1x2 cleats screwed across the back, dark walnut stain, hand-painted cream letters
("MERRY" across, "CHRISTMAS" stacked) with light wear, and a wired spray of fir sprigs, pine cones and
red berries tied behind a buffalo-check wired-ribbon bow near the top."""
import math, random
import numpy as np
import bpy, bmesh
from mathutils import Vector
import xk

META = dict(name="Porch Leaner Sign", category="Outdoor Decor",
            real_size="1.52 m (60 in) x 0.28 m board (two 1x6, 19 mm + 19 mm cleats); spray 0.41 m across, tips reach 1.56 m",
            description="Vertical 5 ft porch leaner of two stained pine 1x6 boards on back cleats, hand-painted "
                        "MERRY / stacked CHRISTMAS lettering, fir-sprig spray with pine cones, berries and a buffalo-check bow.",
            reference="Typical farmhouse porch leaner sign: two 1x6 pine boards (0.75 x 5.5 in actual) x 60 in, 1x2 back cleats, "
                      "stencilled lettering ~3.5 in tall, 2.5 in wired buffalo-check ribbon")

V = Vector
H = 1.524; PW = 0.1397; GAP = 0.0012; T = 0.019
W = 2 * PW + GAP

class MB:
    def __init__(s): s.v = []; s.f = []; s.m = []; s.uv = []
    def add(s, verts, faces, mi=0, uvs=None):
        o = len(s.v); s.v.extend(verts); s.uv.extend(uvs if uvs else [(0.0, 0.0)] * len(verts))
        for fc in faces: s.f.append(tuple(o + k for k in fc)); s.m.append(mi)
    def build(s, name, mats, smooth=True):
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(p) for p in s.v], [], s.f)
        for m in mats: me.materials.append(m)
        me.polygons.foreach_set("material_index", s.m)
        ul = me.uv_layers.new(name="UVMap")
        lv = [0] * len(me.loops); me.loops.foreach_get("vertex_index", lv)
        flat = []
        for vi in lv: flat.extend(s.uv[vi])
        ul.data.foreach_set("uv", flat)
        me.polygons.foreach_set("use_smooth", [smooth] * len(s.f))
        bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
        return xk.link(bpy.data.objects.new(name, me))

def perp(d):
    ref = V((0, 0, 1)) if abs(d.z) < 0.9 else V((1, 0, 0))
    return d.cross(ref).normalized()

def tube(mb, pts, radii, mi, sides=6):
    n = len(pts); verts = []; faces = []; u = None
    for i, p in enumerate(pts):
        t = (pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized()
        u = perp(t) if u is None else (u - t * u.dot(t)).normalized(); w = t.cross(u)
        for k in range(sides):
            a = 2 * math.pi * k / sides
            verts.append(p + (u * math.cos(a) + w * math.sin(a)) * radii[i])
    for i in range(n - 1):
        for k in range(sides):
            faces.append((i * sides + k, i * sides + (k + 1) % sides, (i + 1) * sides + (k + 1) % sides, (i + 1) * sides + k))
    faces.append(tuple(reversed(range(sides)))); faces.append(tuple((n - 1) * sides + k for k in range(sides)))
    mb.add(verts, faces, mi)

def box(mb, x0, x1, y0, y1, z0, z1, mi, uvf):
    c = [V((x, y, z)) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
    quads = [((0, 4, 5, 1), 'y'), ((2, 3, 7, 6), 'y'), ((0, 1, 3, 2), 'x'), ((4, 6, 7, 5), 'x'), ((0, 2, 6, 4), 'z'), ((1, 5, 7, 3), 'z')]
    for q, ax in quads:
        vs = [c[i] for i in q]
        mb.add(vs, [(0, 1, 2, 3)], mi, [uvf(p, ax) for p in vs])

# ------------------------------------------------------------------ textures
def wood_texture(rng):
    hp = 2400; wp = int(hp * W / H)
    zz, xx = np.mgrid[0:hp, 0:wp].astype(np.float32)
    plank = (xx > wp / 2).astype(np.float32)
    ph = np.where(plank > 0, 3.1, 0.7)
    warp = 5 * np.sin(zz / 260 + ph) + 2.2 * np.sin(zz / 61 + ph * 2) + 1.2 * np.sin(zz / 23 + xx / 40)
    g = 0.5 + 0.5 * np.sin((xx + warp) * 2 * np.pi / (6.5 + 2 * plank))
    g = g ** 3
    fine = 0.5 + 0.5 * np.sin((xx * 1.7 + warp * 0.6) * 2 * np.pi / 2.3)
    # a couple of small knots
    knot = np.zeros_like(xx)
    for (kx, kz, kr) in [(0.25, 0.37, 9), (0.71, 0.81, 7), (0.6, 0.12, 6)]:
        d = np.sqrt(((xx - kx * wp) * 1.0) ** 2 + ((zz - kz * hp) * 0.45) ** 2)
        knot += np.clip(1.4 - d / kr, 0, 1) * (0.6 + 0.4 * np.sin(d * 1.3))
    base = np.array([0.24, 0.145, 0.08]); dark = np.array([0.11, 0.06, 0.035])
    tone = np.where(plank[..., None] > 0, 1.04, 0.97)
    k = np.clip(0.55 * g + 0.15 * fine + 0.7 * knot, 0, 1)[..., None]
    col = (base * (1 - k) + dark * k) * tone
    # paint mask from text
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("L", (wp, hp), 0); dr = ImageDraw.Draw(im)
    px = hp / H
    f1 = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", int(0.106 * px))
    f2 = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerifCondensed.ttf", int(0.062 * px))
    def ctext(txt, font, zc):     # zc = height of letter centre above ground (m); image row 0 = top
        bb = dr.textbbox((0, 0), txt, font=font)
        w = bb[2] - bb[0]; h = bb[3] - bb[1]
        dr.text((wp / 2 - w / 2 - bb[0], (H - zc) * px - h / 2 - bb[1]), txt, fill=255, font=font)
    ctext("MERRY", f2, 1.125)
    # thin painted rules either side of MERRY
    for zc in (1.172, 1.078):
        y = int((H - zc) * px); dr.rectangle([int(wp * 0.18), y - 2, int(wp * 0.82), y + 2], fill=255)
    letters = "CHRISTMAS"
    top, bot = 0.995, 0.11
    for i, ch in enumerate(letters):
        ctext(ch, f1, top - (top - bot) * i / (len(letters) - 1))
    m = np.asarray(im, dtype=np.float32)[::-1] / 255.0   # flip: image row 0 = bottom for Blender
    # dry-brush wear: paint thins over dark grain lines and random chips
    g2 = g[::-1]; noise = np.asarray(rng.random((hp // 8 + 1, wp // 8 + 1)), dtype=np.float32)
    noise = np.kron(noise, np.ones((8, 8), np.float32))[:hp, :wp]
    wear = np.clip((g2 - 0.75) * 2.5, 0, 0.6) + (noise > 0.93) * 0.5
    m = np.clip(m * (1 - wear), 0, 1)[..., None]
    paint = np.array([0.93, 0.90, 0.82])
    col = col[::-1] * (1 - m) + paint * m
    rgba = np.concatenate([col, np.ones((hp, wp, 1))], axis=2).astype(np.float32)
    return rgba

def check_texture():
    n = 256; yy, xx = np.mgrid[0:n, 0:n]
    a = ((xx // 64) % 2 == 0); b = ((yy // 64) % 2 == 0)
    red = np.array([0.62, 0.05, 0.05]); blk = np.array([0.04, 0.03, 0.03]); mid = np.array([0.28, 0.03, 0.03])
    col = np.where((a & b)[..., None], blk, np.where((a ^ b)[..., None], mid, red))
    weave = 0.92 + 0.08 * ((xx + yy) % 4 < 2)
    col = col * weave[..., None]
    return np.concatenate([col, np.ones((n, n, 1))], axis=2).astype(np.float32)

# ------------------------------------------------------------------ greenery
def needle(mb, b, d, w, L, mi):
    n = d.cross(w); m = b + d * (L * 0.35); t = b + d * L
    vs = [b, m + w * 0.0009 - n * 0.0002, m + n * 0.0004, m - w * 0.0009 - n * 0.0002, t]
    mb.add(vs, [(0, 2, 1), (0, 3, 2), (0, 1, 3), (4, 1, 2), (4, 2, 3), (4, 3, 1)], mi)

def sprig(mb, rng, base, D, N, L, twig_mi, nmis, nl=0.02):
    D = D.normalized(); S = D.cross(N).normalized(); N = S.cross(D).normalized()
    cs = rng.uniform(-0.15, 0.15)
    pts = [base + D * (L * t) + S * (L * cs * t * t) - N * (L * 0.08 * t * t) for t in [i / 8 for i in range(9)]]
    tube(mb, pts, [0.002 * (1 - 0.6 * i / 8) for i in range(9)], twig_mi, sides=5)
    def needles(pp, nl2):
        tot = sum((pp[i + 1] - pp[i]).length for i in range(len(pp) - 1)); s = 0.004
        while s < tot:
            acc = 0
            for i in range(len(pp) - 1):
                l = (pp[i + 1] - pp[i]).length
                if acc + l >= s:
                    p = pp[i].lerp(pp[i + 1], (s - acc) / l); Tt = (pp[i + 1] - pp[i]).normalized(); break
                acc += l
            Ss = Tt.cross(N).normalized(); nn = Ss.cross(Tt)
            f = s / tot; taper = 1.0 if f < 0.8 else 1.0 - (f - 0.8) * 2.5
            for side in (1, -1):
                a = math.radians(rng.uniform(55, 80))
                d = (Tt * math.cos(a) + Ss * side * math.sin(a) + nn * rng.uniform(0.1, 0.45)).normalized()
                needle(mb, p, d, nn.cross(d).normalized(), nl2 * rng.uniform(0.8, 1.1) * taper, rng.choice(nmis))
            if rng.random() < 0.35:
                d = (Tt * 0.6 + nn * 0.8).normalized()
                needle(mb, p, d, Ss, nl2 * 0.7 * taper, rng.choice(nmis))
            s += 0.0048
    needles(pts, nl)
    side = rng.choice((1, -1))
    for k in range(2):
        t = 0.25 + 0.25 * k; i = int(t * 8); p0 = pts[i]
        Tt = (pts[i + 1] - pts[i]).normalized()
        d = (Tt * math.cos(0.75) + S * side * math.sin(0.75)).normalized(); l = L * 0.45 * (1 - t * 0.4)
        bp = [p0 + d * (l * q) - N * (l * 0.06 * q * q) for q in (0, 0.33, 0.66, 1.0)]
        tube(mb, bp, [0.0012, 0.001, 0.0008, 0.0005], twig_mi, sides=4)
        needles(bp, nl * 0.9); side = -side

def pine_cone(mb, rng, base, A, length, width, mi, core_mi):
    A = A.normalized(); U = perp(A); Wv = A.cross(U); golden = math.radians(137.508); n = 70
    for i in range(n):
        t = (i + 0.5) / n; z = length * (0.05 + 0.85 * t)
        prof = math.sin(math.pi * (0.12 + 0.82 * t)) ** 0.8
        ph = i * golden; radial = U * math.cos(ph) + Wv * math.sin(ph)
        oa = math.radians(95 - 70 * t); e = (A * math.cos(oa) + radial * math.sin(oa)).normalized()
        sl = width * 0.5 * (0.35 + 0.65 * prof) / max(math.sin(oa), 0.6); sw = width * 0.28 * (0.5 + 0.5 * prof)
        side = radial.cross(A).normalized(); nrm = e.cross(side).normalized()
        p0 = base + A * z + radial * width * 0.08
        vs = []
        for s, ws, th in ((0.0, 0.4, 0.0025), (0.6, 1.0, 0.002), (0.92, 0.9, 0.0032)):
            c = p0 + e * (sl * s)
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                vs.append(c + side * (a * sw * ws * 0.5) + nrm * (b * th * 0.5))
        vs.append(p0 + e * sl * 1.02)
        fs = [(s * 4 + k, s * 4 + (k + 1) % 4, s * 4 + 4 + (k + 1) % 4, s * 4 + 4 + k) for s in range(2) for k in range(4)]
        fs += [(8 + k, 8 + (k + 1) % 4, 12) for k in range(4)] + [(3, 2, 1, 0)]
        mb.add(vs, fs, mi)
    tube(mb, [base - A * 0.006, base + A * length * 0.5, base + A * length * 0.93], [width * 0.07, width * 0.1, width * 0.03], core_mi, 8)

def ribbon(mb, path, wdirs, widths, th, mi, notch=False):
    """Ribbon strip with real thickness; UV u across width, v along length (metres*8)."""
    n = len(path); verts = []; uvs = []; s = 0.0; faces = []
    for i in range(n):
        if i: s += (path[i] - path[i - 1]).length
        t = (path[min(i + 1, n - 1)] - path[max(i - 1, 0)]).normalized()
        w = wdirs[i].normalized(); nn = t.cross(w).normalized()
        hw = widths[i] / 2
        tip = (0.0 if not (notch and i == n - 1) else hw * 0.9)
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            off = t * (-tip if (notch and i == n - 1 and abs(a) == 1) else 0)
            verts.append(path[i] + w * (a * hw) + nn * (b * th / 2) + off)
            uvs.append(((a * hw + 0.04) * 8, s * 8))
        if notch and i == n - 1:
            verts.append(path[i] + nn * (-th / 2)); verts.append(path[i] + nn * (th / 2)); uvs += [(0.32, s * 8)] * 2
    for i in range(n - 1):
        for k in range(4):
            faces.append((i * 4 + k, i * 4 + (k + 1) % 4, (i + 1) * 4 + (k + 1) % 4, (i + 1) * 4 + k))
    faces.append((3, 2, 1, 0))
    e = (n - 1) * 4
    if notch:
        c0, c1 = e + 4, e + 5
        faces += [(e + 0, e + 1, c0), (e + 3, c1, e + 2), (e + 0, c0, c1, e + 3), (e + 1, e + 2, c1, c0)]
    else:
        faces.append((e, e + 1, e + 2, e + 3))
    mb.add(verts, faces, mi, uvs)

def build():
    rng = random.Random(11)
    nprng = np.random.default_rng(5)
    wood = xk.image_mat("Stained pine painted lettering", wood_texture(nprng), rough=0.62)
    raw = xk.mat("Pine cleat stained", (0.25, 0.15, 0.08), rough=0.7)
    screw = xk.mat("Zinc screw", (0.7, 0.7, 0.68), rough=0.35, metal=1.0)
    check = xk.image_mat("Buffalo check ribbon", check_texture(), rough=0.8)
    wire_e = xk.mat("Ribbon edge wire", (0.55, 0.06, 0.05), rough=0.6)
    twig = xk.mat("Fir twig bark", (0.18, 0.11, 0.06), rough=0.85)
    n1 = xk.mat("Fir needle dark", (0.03, 0.11, 0.04), rough=0.55)
    n2 = xk.mat("Fir needle mid", (0.05, 0.16, 0.06), rough=0.55)
    n3 = xk.mat("Fir needle light", (0.08, 0.2, 0.08), rough=0.55)
    cone = xk.mat("Pine cone scale", (0.24, 0.13, 0.06), rough=0.8)
    berry = xk.mat("Red berry gloss", (0.55, 0.02, 0.03), rough=0.18, coat=0.6)

    # ---------- boards (front face y = -T, back y = 0), cleats behind
    X0 = -W / 2
    def uvf(p, ax):
        if ax == 'y': return ((p.x - X0) / W, p.z / H)
        if ax == 'x': return ((p.x - X0) / W + (p.y / T) * 0.004, p.z / H)
        return ((p.x - X0) / W, p.z / H + (p.y / T) * 0.004)
    for k in range(2):
        mb = MB(); x0 = X0 + k * (PW + GAP)
        box(mb, x0, x0 + PW, -T, 0.0, 0.0, H, 0, uvf)
        o = mb.build(f"Board {k + 1}", [wood], smooth=False); xk.bevel(o, 0.0015, 2)
    cmb = MB(); hmb = MB()
    for zc in (0.18, 1.30):
        box(cmb, X0 + 0.012, -X0 - 0.012, 0.0004, 0.0004 + T, zc - 0.019, zc + 0.019, 0, lambda p, a: (0, 0))
        for k in range(2):
            for dx in (-0.035, 0.035):
                x = X0 + PW / 2 + k * (PW + GAP) + dx
                base = V((x, 0.0004 + T, zc))
                verts = []; faces = []
                for j in range(10):
                    a = 2 * math.pi * j / 10
                    for h in (0.0, 0.0012):
                        verts.append(base + V((math.cos(a) * 0.0042, h, math.sin(a) * 0.0042)))
                for j in range(10):
                    faces.append((2 * j, 2 * ((j + 1) % 10), 2 * ((j + 1) % 10) + 1, 2 * j + 1))
                faces.append(tuple(2 * j + 1 for j in range(10)))
                # Phillips recess
                hmb.add(verts, faces, 0)
                for (dx2, dz2) in ((0.0028, 0.0004), (0.0004, 0.0028)):
                    c = [base + V((sx * dx2, 0.0013, sz * dz2)) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                    hmb.add(c, [(0, 1, 2, 3)], 1)
    o = cmb.build("Back cleats", [raw], smooth=False); xk.bevel(o, 0.002, 2)
    hmb.build("Cleat screws", [screw, xk.mat("Screw recess", (0.08, 0.08, 0.08), rough=0.6)])

    # ---------- greenery spray at top, sitting on the board face
    C = V((0.0, -T - 0.012, 1.395))
    N = V((0, -1, 0))
    gm = MB()
    angs = [200, 180, 160, 230, 250, 270, 290, 310, 340, 0, 20, 115, 90, 65, 140, 40, 300, 240, 215, 325, 190, 350, 265, 280, 100, 75, 125, 55]
    for i, a in enumerate(angs):
        ar = math.radians(a + rng.uniform(-8, 8))
        D = V((math.cos(ar), -0.15, math.sin(ar)))
        L = (0.2 if 190 < a < 350 else 0.15) * (0.8 if i >= 18 else 1.0)
        if a in (270, 250, 290): L = 0.24
        base = C + V((math.cos(ar), 0, math.sin(ar))) * 0.015 + V((0, 0.004 * (i % 3) - (0.012 if i >= 18 else 0), 0))
        sprig(gm, rng, base, D, N, L * rng.uniform(0.9, 1.05), 0, [1, 2, 3])
    # pine cones
    for p, a, s in [(V((-0.075, -T - 0.035, 1.365)), V((-0.6, -0.5, -0.5)), 1.0), (V((0.07, -T - 0.032, 1.35)), V((0.6, -0.5, -0.6)), 0.9),
                    (V((0.005, -T - 0.03, 1.315)), V((0.05, -0.55, -0.9)), 0.85)]:
        pine_cone(gm, rng, p, a, 0.06 * s, 0.04 * s, 4, 0)
    gm.build("Fir spray and cones", [twig, n1, n2, n3, cone])
    # berry clusters on wire stems
    bm = MB()
    for cx, cz in ((-0.05, 1.435), (0.055, 1.44), (-0.03, 1.335), (0.04, 1.32)):
        for j in range(5):
            a = j * 2.4 + rng.uniform(0, 0.4); r = 0.012 * math.sqrt(j / 5 + 0.1)
            c = V((cx + r * math.cos(a), -T - 0.05 - rng.uniform(0, 0.008), cz + r * math.sin(a)))
            rad = 0.0055 * rng.uniform(0.9, 1.1)
            verts = []; faces = []; segs = 10; rings = 6
            for ri in range(1, rings):
                th = math.pi * ri / rings
                for k in range(segs):
                    ph = 2 * math.pi * k / segs
                    verts.append(c + V((math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th))) * rad)
            verts.append(c + V((0, 0, rad))); verts.append(c + V((0, 0, -rad)))
            top, botm = len(verts) - 2, len(verts) - 1
            for ri in range(rings - 2):
                for k in range(segs):
                    faces.append((ri * segs + k, ri * segs + (k + 1) % segs, (ri + 1) * segs + (k + 1) % segs, (ri + 1) * segs + k))
            for k in range(segs):
                faces.append((top, (k + 1) % segs, k))
                faces.append((botm, (rings - 2) * segs + k, (rings - 2) * segs + (k + 1) % segs))
            bm.add(verts, faces, 0)
            tube(bm, [c + V((0, 0.003, 0)), c + V((0, 0.02, 0)) + (V((cx, 0, cz)) - V((c.x, 0, c.z))) * 0.5], [0.0008, 0.0008], 1, sides=4)
    bm.build("Berries", [berry, twig])

    # ---------- buffalo-check bow: two loops, knot, two V-notched tails
    rb = MB(); bc = V((0.0, -T - 0.07, 1.395)); RW = 0.0635; th = 0.0008
    for s in (-1, 1):
        for tilt in (0.32, -0.28):
            path = []; wd = []; wid = []
            for j in range(25):
                t = j / 24; a = 2 * math.pi * t
                x = s * (0.06 * (1 - math.cos(a)) + 0.004)
                y = -0.022 * math.sin(a) * s
                z = tilt * x * 0.6 + 0.012 * math.sin(a)
                path.append(bc + V((x, y + 0.012 * (1 - math.cos(a)), z)))
                wd.append(V((0, -0.35, 1)))
                wid.append(RW * (0.55 + 0.45 * math.sin(math.pi * t)))
            ribbon(rb, path, wd, wid, th, 0)
            if tilt < 0: break
        # tail
        path = []; wd = []; wid = []
        for j in range(16):
            t = j / 15
            path.append(bc + V((s * (0.01 + 0.09 * t + 0.012 * math.sin(t * 5)), 0.02 * t + 0.008 * math.sin(t * 7), -0.015 - 0.13 * t)))
            wd.append(V((math.cos(0.3 + 0.4 * t * s), -0.25 * s * math.sin(t * 4), 0.15 * s)))
            wid.append(RW * (0.55 + 0.45 * min(1, t * 3)))
        ribbon(rb, path, wd, wid, th, 0, notch=True)
    # knot wrap
    kp = [bc + V((0.0, -0.012 * math.cos(a), 0.016 * math.sin(a))) for a in [2 * math.pi * j / 16 for j in range(17)]]
    ribbon(rb, kp, [V((1, 0, 0))] * 17, [0.036] * 17, 0.0012, 0)
    rb.build("Buffalo check bow", [check])
