"""Wooden house-shaped Advent calendar: 24 numbered drawers (4 x 6), turned brass knobs, pitched shingled roof.
Reference: common 'fill-your-own' wooden house advent calendars (e.g. Woodpeckers 15 x 14.25 in, Anko 37.5 x 33 x 4.3 cm,
HOMCOM 24-drawer house) — MDF/plywood carcass ~9 mm panels, drawer fronts ~7.5 x 4 cm, overall ~43 cm tall."""
import math, bmesh
import numpy as np
import xk

META = dict(name="Wooden Advent Calendar House", category="Decor",
            real_size="34 cm body width (41 cm across roof eaves) x 45 cm tall x 11 cm deep body",
            description="House-shaped wooden Advent calendar with 24 numbered pull-out drawers, brass knobs, shingled pitched roof, chimney and gable star. Drawer 24 and 7 are pulled out to show the drawer boxes.",
            reference="Fill-your-own wooden house Advent calendars (Woodpeckers 15 x 14.25 in, Anko 37.5 x 33 cm, HOMCOM 24-drawer house): 9 mm ply carcass, 4 x 6 drawer grid, ~7.5 x 4 cm drawer fronts")

# ---------------------------------------------------------------- textures
def grain_tex(name, base, dark, size=512, rough=0.6, seed=1, rings=26.0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size] / size
    n = np.zeros_like(x)
    for f, a in ((3, 0.5), (7, 0.25), (17, 0.12)):
        ph = rng.uniform(0, 6.28, 2)
        n += a * np.sin(2 * math.pi * f * y + ph[0]) * np.sin(2 * math.pi * (f * 0.5) * x + ph[1])
    v = np.sin(2 * math.pi * (rings * y + 1.2 * n + 0.3 * x))
    v = (v * 0.5 + 0.5) ** 3
    fine = rng.normal(0, 1, (size, size)).cumsum(axis=1)
    fine = (fine - fine.mean(axis=1, keepdims=True)) / (fine.std() + 1e-6)
    t = np.clip(0.75 * v + 0.08 * fine, 0, 1)[..., None]
    rgb = np.array(base)[None, None] * (1 - t) + np.array(dark)[None, None] * t
    img = np.concatenate([rgb, np.ones((size, size, 1))], axis=2).astype(np.float32)
    return xk.image_mat(name, img, rough=rough)

def fronts_atlas():
    """4 cols x 6 rows of painted drawer fronts with numbers. Returns material; cell (c, r) r=0 top row."""
    from PIL import Image, ImageDraw, ImageFont
    CW, CH = 256, 136
    W, H = CW * 4, CH * 6
    im = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 64)
    paints = [((168, 28, 30), (246, 238, 220)), ((30, 82, 52), (246, 238, 220)), ((240, 232, 212), (168, 28, 30))]
    order = [5, 17, 2, 11, 21, 8, 14, 1, 23, 6, 19, 10, 3, 16, 24, 12, 9, 20, 4, 15, 18, 7, 13, 22]  # shuffled like real calendars
    rng = np.random.default_rng(4)
    for i in range(24):
        c, r = i % 4, i // 4
        bg, fg = paints[(c + r) % 3]
        x0, y0 = c * CW, r * CH
        d.rectangle([x0, y0, x0 + CW - 1, y0 + CH - 1], fill=bg)
        # thin routed border line
        d.rectangle([x0 + 10, y0 + 10, x0 + CW - 11, y0 + CH - 11], outline=tuple(int(v * 0.8) for v in bg), width=3)
        s = str(order[i])
        bb = d.textbbox((0, 0), s, font=font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        # number sits on the left, knob is in the centre-right -> keep number left-of-centre
        d.text((x0 + CW * 0.30 - tw / 2 - bb[0], y0 + CH / 2 - th / 2 - bb[1]), s, font=font, fill=fg)
    a = np.asarray(im).astype(np.float32) / 255.0
    # subtle brush/grain variation in paint
    y = np.arange(H)[:, None] / H
    a *= (0.96 + 0.04 * np.sin(2 * math.pi * (40 * y + rng.normal(0, 0.15, (H, W)).cumsum(axis=1) * 0.01)))[..., None]
    a = np.flipud(a)
    rgba = np.concatenate([a, np.ones((H, W, 1), np.float32)], axis=2)
    return xk.image_mat("Drawer fronts painted", rgba, rough=0.45)

# ---------------------------------------------------------------- geometry helpers
def box(name, cx, cy, cz, sx, sy, sz, m, uv_scale=0.25, uv_rect=None, bev=0.0008):
    """Axis-aligned box centred at (cx,cy,cz) with size (sx,sy,sz). Planar UVs (world metres / uv_scale).
    uv_rect=(u0,v0,u1,v1) maps the -Y (front) face exactly onto that atlas rectangle."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x = cx + v.co.x * sx; v.co.y = cy + v.co.y * sy; v.co.z = cz + v.co.z * sz
    uvl = bm.loops.layers.uv.new()
    for f in bm.faces:
        n = f.normal
        ax = max(range(3), key=lambda i: abs(n[i]))
        for l in f.loops:
            p = l.vert.co
            if uv_rect and ax == 1 and n.y < 0:
                u = uv_rect[0] + (p.x - (cx - sx / 2)) / sx * (uv_rect[2] - uv_rect[0])
                w = uv_rect[1] + (p.z - (cz - sz / 2)) / sz * (uv_rect[3] - uv_rect[1])
                l[uvl].uv = (u, w)
            elif uv_rect:
                l[uvl].uv = (uv_rect[0] + 0.01, uv_rect[1] + 0.01)  # edge faces take the cell's paint colour
            else:
                if ax == 0: l[uvl].uv = (p.z / uv_scale, p.y / uv_scale)
                elif ax == 1: l[uvl].uv = (p.x / uv_scale, p.z / uv_scale)
                else: l[uvl].uv = (p.x / uv_scale, p.y / uv_scale)
    o = xk.from_bmesh(name, bm, m, smooth=False)
    if bev: xk.bevel(o, bev, 2)
    return o

def prism(name, verts2d, y0, y1, m, uv_scale=0.25, bev=0.0008):
    """Extrude a 2D polygon in XZ (list of (x,z)) between y0 and y1."""
    bm = bmesh.new()
    a = [bm.verts.new((x, y0, z)) for x, z in verts2d]
    b = [bm.verts.new((x, y1, z)) for x, z in verts2d]
    n = len(a)
    bm.faces.new(a[::-1]); bm.faces.new(b)
    for i in range(n):
        bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    uvl = bm.loops.layers.uv.new()
    for f in bm.faces:
        ax = max(range(3), key=lambda i: abs(f.normal[i]))
        for l in f.loops:
            p = l.vert.co
            l[uvl].uv = (p.x / uv_scale, p.z / uv_scale) if ax == 1 else ((p.y / uv_scale, p.z / uv_scale) if ax == 0 else (p.x / uv_scale, p.y / uv_scale))
    o = xk.from_bmesh(name, bm, m, smooth=False)
    if bev: xk.bevel(o, bev, 2)
    return o

# ---------------------------------------------------------------- build
def build():
    ply = grain_tex("Birch ply", (0.80, 0.64, 0.45), (0.62, 0.45, 0.28), seed=2)
    ply_inner = grain_tex("Pine drawer box", (0.86, 0.72, 0.52), (0.70, 0.54, 0.34), seed=5, rings=40)
    roofp = grain_tex("Roof shingles painted", (0.55, 0.12, 0.10), (0.42, 0.08, 0.07), seed=7, rough=0.55)
    hardboard = xk.mat("Hardboard back", (0.32, 0.22, 0.14), rough=0.8)
    fronts = fronts_atlas()
    brass = xk.mat("Brass knob", (0.80, 0.62, 0.30), rough=0.28, metal=1.0)
    gold = xk.mat("Gold paint star", (0.85, 0.66, 0.25), rough=0.35, metal=0.8)
    white = xk.mat("White paint", (0.85, 0.85, 0.82), rough=0.5)

    T = 0.009            # carcass panel thickness
    W, D = 0.34, 0.11    # body outer
    Z0 = 0.018           # plinth height
    ZT = 0.318           # top of body (eaves line)
    y0, y1 = -D / 2, D / 2

    # plinth / base board
    box("Plinth", 0, 0.002, Z0 / 2, W + 0.024, D + 0.02, Z0, ply, bev=0.002)
    # carcass sides, bottom, top
    box("Side L", -W / 2 + T / 2, 0, (Z0 + ZT) / 2, T, D, ZT - Z0, ply)
    box("Side R", W / 2 - T / 2, 0, (Z0 + ZT) / 2, T, D, ZT - Z0, ply)
    box("Bottom", 0, 0, Z0 + T / 2, W - 2 * T, D, T, ply)
    box("Top", 0, 0, ZT - T / 2, W - 2 * T, D, T, ply)
    box("Back panel", 0, y1 - 0.0015, (Z0 + ZT) / 2, W - 2 * T, 0.003, ZT - Z0 - 2 * T, hardboard, bev=0)

    # internal grid: 3 vertical dividers + 5 shelves, 6 mm
    t = 0.006
    iw = W - 2 * T; ih = (ZT - T) - (Z0 + T)
    cw = (iw - 3 * t) / 4; ch = (ih - 5 * t) / 6
    xs = [-iw / 2 + c * (cw + t) + cw / 2 for c in range(4)]
    zs = [(ZT - T) - r * (ch + t) - ch / 2 for r in range(6)]  # r=0 top
    for c in range(3):
        x = -iw / 2 + (c + 1) * cw + c * t + t / 2
        box(f"Divider {c}", x, -0.0015, (Z0 + T + ZT - T) / 2, t, D - 0.003, ih, ply, bev=0.0005)
    for r in range(5):
        z = (ZT - T) - (r + 1) * ch - r * t - t / 2
        box(f"Shelf {r}", 0, -0.0015, z, iw, D - 0.003, t, ply, bev=0.0005)

    # knob (lathe, turned brass mushroom knob ~10 mm dia)
    knob_prof = [(0, 0), (0.0022, 0), (0.0022, 0.002), (0.0016, 0.004), (0.0030, 0.0065), (0.0050, 0.0085), (0.0052, 0.0100),
                 (0.0044, 0.0118), (0.0025, 0.0126), (0, 0.0128)]
    knob_src = xk.lathe("Knob", knob_prof, brass, segments=24)
    knob_src.rotation_euler = (math.pi / 2, 0, 0)  # +Z -> -Y (points out of the front)

    gap = 0.0012
    ft = 0.007                      # drawer front thickness
    fw, fh = cw - 2 * gap, ch - 2 * gap
    open_cells = {(3, 5): 0.045, (1, 2): 0.028}   # (col,row) -> pulled-out distance
    first = True
    for r in range(6):
        for c in range(4):
            ox = open_cells.get((c, r), 0.0)
            x, z = xs[c], zs[r]
            yf = y0 - ox            # front face plane
            uv = (c / 4, 1 - (r + 1) / 6, (c + 1) / 4, 1 - r / 6)
            box(f"Drawer front {r}-{c}", x, yf + ft / 2, z, fw, ft, fh, fronts, uv_rect=uv, bev=0.0012)
            # drawer box: two sides, back, bottom (3 mm pine) — sits behind the front
            bd = D - 0.012 - ft
            bw = fw - 0.003; bh = fh - 0.004
            yb0 = yf + ft
            box(f"DB side L {r}-{c}", x - bw / 2 + 0.0015, yb0 + bd / 2, z - 0.001, 0.003, bd, bh, ply_inner, bev=0)
            box(f"DB side R {r}-{c}", x + bw / 2 - 0.0015, yb0 + bd / 2, z - 0.001, 0.003, bd, bh, ply_inner, bev=0)
            box(f"DB back {r}-{c}", x, yb0 + bd - 0.0015, z - 0.001, bw - 0.006, 0.003, bh, ply_inner, bev=0)
            box(f"DB bottom {r}-{c}", x, yb0 + bd / 2, z - fh / 2 + 0.0035, bw - 0.006, bd, 0.003, ply_inner, bev=0)
            # knob centred on the right half of the front (number is on the left)
            k = knob_src if first else xk.dup(knob_src)
            first = False
            k.location = (x + fw * 0.22, yf, z)

    # little wrapped sweets inside the open drawers (foil-wrapped chocolates, 25 mm)
    foil_r = xk.mat("Foil red", (0.6, 0.05, 0.05), rough=0.25, metal=0.9)
    foil_g = xk.mat("Foil gold", (0.85, 0.65, 0.2), rough=0.25, metal=0.9)
    for (c, r), ox in open_cells.items():
        x, z = xs[c], zs[r]
        for j, (dx, m) in enumerate(((-0.017, foil_r), (0.013, foil_g))):
            s = xk.prim("uv_sphere", f"Chocolate {c}{r}{j}", m, loc=(x + dx, y0 - ox + 0.025 + j * 0.012, z - fh / 2 + 0.005 + 0.009),
                        radius=0.011, segments=16, ring_count=10)
            s.scale = (1, 1, 0.8)

    # ---------------- roof: gable ends + two sloping roof boards + shingle courses + ridge + chimney
    ridge = 0.432
    half = W / 2
    gable = [(-half, ZT), (half, ZT), (0, ridge - 0.012)]
    prism("Gable front", gable, y0, y0 + T, ply)
    prism("Gable back", gable, y1 - T, y1, ply)
    pitch = math.atan2(ridge - 0.012 - ZT, half)
    Ls = math.hypot(half, ridge - 0.012 - ZT)
    L = Ls + 0.03
    over = 0.016
    RD = D + 2 * over
    rt = 0.007
    for side in (-1, 1):
        ang = pitch * side
        tx, tz = side * math.cos(pitch), -math.sin(pitch)      # down-slope tangent
        nx, nz = side * math.sin(pitch), math.cos(pitch)       # outward normal
        prx, prz = 0.0, ridge - 0.012
        def at(d, h):
            return (prx + tx * d + nx * h, 0, prz + tz * d + nz * h)
        rb = box(f"Roof board {side}", 0, 0, 0, L, RD, rt, roofp, bev=0.001)
        rb.rotation_euler = (0, ang, 0)
        rb.location = at(L / 2, rt / 2)
        # shingle courses: upper course laps over the one below (stepped)
        n = 6
        for i in range(n):
            d0 = 0.012 + i * (L - 0.012) / n
            sh = box(f"Shingle course {side}{i}", 0, 0, 0, (L - 0.012) / n + 0.008, RD + 0.002, 0.003, roofp, bev=0.0008)
            sh.rotation_euler = (0, ang, 0)
            sh.location = at(d0 + (L - 0.012) / n / 2, rt + 0.0015 + 0.0011 * (n - 1 - i))
    # ridge cap: round dowel
    xk.prim("cylinder", "Ridge dowel", white, loc=(0, 0, ridge - 0.001), rot=(math.pi / 2, 0, 0), radius=0.0075, depth=RD + 0.004, vertices=20)
    # chimney (right slope), stack with white 'snow' cap
    chx = 0.095
    zroof = ZT + (half - chx) * math.tan(pitch)
    box("Chimney", chx, 0.01, zroof + 0.035, 0.03, 0.03, 0.09, ply, bev=0.0015)
    box("Chimney cap", chx, 0.01, zroof + 0.082, 0.038, 0.038, 0.006, white, bev=0.0015)

    # gable star (6 mm plywood five-point star, gold paint)
    pts = []
    for i in range(10):
        a = math.pi / 2 + i * math.pi / 5
        rr = 0.028 if i % 2 == 0 else 0.012
        pts.append((rr * math.cos(a), ZT + 0.048 + rr * math.sin(a)))
    prism("Gable star", pts, y0 - 0.006, y0, gold, bev=0.0006)
    # brass hanging hook on the back of the gable is hidden; add sawtooth hanger plate on back panel
    box("Sawtooth hanger", 0, y1 + 0.0006, ZT - 0.03, 0.045, 0.0012, 0.008, brass, bev=0)
