"""Open cardboard ornament box holding a dozen glass baubles.
Reference: classic 12-count retail / storage ornament box (Shiny-Brite style dozen box and modern corrugated
storage boxes): 4 x 3 grid of interlocking slotted chipboard dividers, cells ~3 in (76-78 mm) for 2 3/4 in
(70 mm) balls; the telescoping lid is turned over and the box set into it, as is usual when unpacking."""
import math, bmesh
import numpy as np
import xk

META = dict(name="Ornament Storage Box (12 baubles)", category="Storage & Wrapping",
            real_size="326 x 248 x 92 mm overall (box 318 x 240 x 85 mm standing in its 40 mm lid), 70 mm baubles",
            description="Kraft corrugated box with a 4 x 3 grid of slotted grey chipboard dividers holding twelve "
                        "70 mm glass baubles with crimped caps, standing in its upturned telescoping lid.",
            reference="Classic 12-count (dozen) ornament box for 2 3/4 in balls and corrugated ornament storage boxes with cardboard dividers")

CELL, NX, NY = 0.078, 4, 3
WALL, FLOOR = 0.003, 0.003
H_BOX = 0.085
DIV_T, DIV_H = 0.0012, 0.056
LID_GAP, LID_H = 0.001, 0.040
BALL_R = 0.035


# ------------------------------------------------------------------ textures
def kraft_img(N=512, base=(0.66, 0.49, 0.32), seed=1):
    rng = np.random.default_rng(seed)
    n = rng.random((N, N))
    # fibre streaks: blur along one axis
    k = np.ones(25) / 25
    streak = np.apply_along_axis(lambda r: np.convolve(np.pad(r, 12, mode="wrap"), k, mode="valid"), 1, n)
    v = 0.92 + 0.16 * (streak - 0.5) + 0.05 * (n - 0.5)
    img = np.ones((N, N, 4), np.float32)
    img[..., :3] = np.clip(np.array(base)[None, None, :] * v[..., None], 0, 1)
    return img

def flute_img(N=256):
    """Cut edge of single-wall corrugated board: two liners and the wavy flute between (u along wall, v across)."""
    u = (np.arange(N) + 0.5) / N; v = (np.arange(N) + 0.5) / N
    U, V = np.meshgrid(u, v)
    liner = (V < 0.16) | (V > 0.84)
    wave = 0.5 + 0.30 * np.sin(U * 2 * math.pi * 4)
    flute = np.abs(V - wave) < 0.06
    col = np.where((liner | flute)[..., None], np.array([0.70, 0.53, 0.35]), np.array([0.22, 0.15, 0.09]))
    img = np.ones((N, N, 4), np.float32); img[..., :3] = col
    return img


# ------------------------------------------------------------------ geometry helpers
def slab(name, x0, x1, y0, y1, z0, z1, mats, edge_axis=None, uv_scale=4.0, flute_period=0.014):
    """Axis-aligned board with box-projected UVs. mats[0] = face material, mats[1] (optional) = cut-edge material
    applied to the thin faces; the flute image repeats every flute_period metres along the board."""
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x = x0 if v.co.x < 0 else x1; v.co.y = y0 if v.co.y < 0 else y1; v.co.z = z0 if v.co.z < 0 else z1
    dims = (x1 - x0, y1 - y0, z1 - z0)
    thin = int(np.argmin(dims))
    for f in bm.faces:
        n = f.normal; ax = int(np.argmax([abs(n.x), abs(n.y), abs(n.z)]))
        others = [i for i in range(3) if i != ax]
        is_edge = len(mats) > 1 and ax != thin
        f.material_index = 1 if is_edge else 0
        for lp in f.loops:
            c = lp.vert.co
            if is_edge:
                along = [i for i in others if i != thin][0]
                lo = (x0, y0, z0)[thin]
                lp[uvl].uv = (c[along] / flute_period, (c[thin] - lo) / dims[thin])
            else:
                lp[uvl].uv = (c[others[0]] * uv_scale, c[others[1]] * uv_scale)
    o = xk.from_bmesh(name, bm, None, smooth=False)
    for m in mats: o.data.materials.append(m)
    xk.bevel(o, min(dims) * 0.18, 1, 30)
    return o


def tray(prefix, ox, oy, h, z0, wall, mats, open_up=True):
    """Open five-sided board tray: floor + 4 walls (walls overlap at corners like a folded, glued box)."""
    hx, hy = ox / 2, oy / 2
    zf0, zf1 = (z0, z0 + FLOOR)
    slab(prefix + " floor", -hx, hx, -hy, hy, zf0, zf1, mats[:1], uv_scale=3.0)
    slab(prefix + " wall front", -hx, hx, -hy, -hy + wall, zf1 + 0.00005, z0 + h, mats)
    slab(prefix + " wall back", -hx, hx, hy - wall, hy, zf1 + 0.00005, z0 + h, mats)
    slab(prefix + " wall left", -hx, -hx + wall - 0.00005, -hy + wall + 0.00005, hy - wall - 0.00005, zf1 + 0.00005, z0 + h, mats)
    slab(prefix + " wall right", hx - wall + 0.00005, hx, -hy + wall + 0.00005, hy - wall - 0.00005, zf1 + 0.00005, z0 + h, mats)


def divider(name, along, pos, length, z0, m, slots, slot_from_top):
    """Slotted chipboard strip; half-depth slots where the crossing strips interlock."""
    bm = bmesh.new()
    # 2D outline in (s, z) with rectangular slots
    s0, s1 = -length / 2, length / 2
    zb, zt = z0, z0 + DIV_H
    w = DIV_T + 0.0006
    pts = [(s0, zb)]
    if not slot_from_top:
        for c in slots:
            pts += [(c - w / 2, zb), (c - w / 2, zb + DIV_H / 2), (c + w / 2, zb + DIV_H / 2), (c + w / 2, zb)]
    pts += [(s1, zb), (s1, zt)]
    if slot_from_top:
        for c in reversed(slots):
            pts += [(c + w / 2, zt), (c + w / 2, zt - DIV_H / 2), (c - w / 2, zt - DIV_H / 2), (c - w / 2, zt)]
    pts += [(s0, zt)]
    def P(s, z, t):
        return (s, pos + t, z) if along == 'x' else (pos + t, s, z)
    a = [bm.verts.new(P(s, z, -DIV_T / 2)) for s, z in pts]
    b = [bm.verts.new(P(s, z, DIV_T / 2)) for s, z in pts]
    n = len(pts)
    for i in range(n):
        bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]))
    bm.faces.new(a[::-1]); bm.faces.new(b)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    uvl = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for lp in f.loops:
            c = lp.vert.co
            lp[uvl].uv = ((c.x + c.y) * 3.0, c.z * 3.0)
    return xk.from_bmesh(name, bm, m, smooth=False)


def bauble(name, cx, cy, z0, glass, cap_m, band=None, rot=0.0):
    prof = [(0, z0)]
    for i in range(1, 28):
        a = -math.pi / 2 + math.pi * i / 28 * 0.94
        prof.append((BALL_R * math.cos(a), z0 + BALL_R + BALL_R * math.sin(a)))
    top = prof[-1][1]
    prof += [(0.0068, top + 0.002), (0.0068, top + 0.0055), (0, top + 0.0055)]
    b = xk.lathe(name, prof, glass, segments=56)
    if band is not None:   # hand-painted band round the equator (second material)
        b.data.materials.append(band)
        for p in b.data.polygons:
            zc = sum(b.data.vertices[i].co.z for i in p.vertices) / len(p.vertices) - z0 - BALL_R
            if abs(zc) < 0.0055 or abs(abs(zc) - 0.0125) < 0.0018:
                p.material_index = 1
    b.location = (cx, cy, 0)
    zc0 = top - 0.001
    cap = xk.lathe(name + " cap", [(0.0095, zc0), (0.0093, zc0 + 0.0055), (0.0082, zc0 + 0.0088), (0.0036, zc0 + 0.0102), (0, zc0 + 0.0102)], cap_m, segments=64)
    for v in cap.data.vertices:
        a = math.atan2(v.co.y, v.co.x); r = math.hypot(v.co.x, v.co.y)
        if r > 0.0045:
            k = 1 + 0.06 * max(0, math.cos(a * 14)) * max(0.0, 1 - (v.co.z - zc0) / 0.0088)
            v.co.x *= k; v.co.y *= k
    cap.location = (cx, cy, 0); cap.rotation_euler = (0, 0, rot)
    zt = zc0 + 0.0102
    lp = xk.tube(name + " loop", [(-0.0027, 0, zt - 0.001), (-0.0032, 0, zt + 0.0035), (0, 0, zt + 0.0068),
                                  (0.0032, 0, zt + 0.0035), (0.0027, 0, zt - 0.001)], 0.00055, cap_m, res=8, bevel_res=2)
    lp.location = (cx, cy, 0); lp.rotation_euler = (0, 0, rot)


def build():
    kraft = xk.image_mat("Kraft corrugated board", kraft_img(), rough=0.85)
    kraft_lid = xk.image_mat("Kraft board lid", kraft_img(base=(0.62, 0.45, 0.29), seed=4), rough=0.85)
    flute = xk.image_mat("Corrugated cut edge", flute_img(), rough=0.9)
    chip = xk.image_mat("Grey chipboard", kraft_img(base=(0.56, 0.54, 0.50), seed=9), rough=0.9)

    ix, iy = NX * CELL, NY * CELL
    bx, by = ix + 2 * WALL, iy + 2 * WALL
    lx, ly = bx + 2 * LID_GAP + 2 * WALL, by + 2 * LID_GAP + 2 * WALL
    # upturned telescoping lid underneath
    tray("Lid", lx, ly, LID_H, 0.0, WALL, [kraft_lid, flute])
    # the box itself, standing on the inside of the lid
    zb = FLOOR + 0.0002
    tray("Box", bx, by, H_BOX, zb, WALL, [kraft, flute])
    zf = zb + FLOOR + 0.0002

    # interlocking divider grid (strips along X slotted from the top, strips along Y from the bottom)
    xs_c = [-ix / 2 + CELL * i for i in range(1, NX)]
    ys_c = [-iy / 2 + CELL * j for j in range(1, NY)]
    for j, y in enumerate(ys_c):
        divider(f"Divider X{j}", 'x', y, ix - 0.0008, zf, chip, xs_c, slot_from_top=True)
    for i, x in enumerate(xs_c):
        divider(f"Divider Y{i}", 'y', x, iy - 0.0008, zf, chip, ys_c, slot_from_top=False)

    # twelve baubles, assorted mid-century colours, a few with painted bands
    capm = xk.mat("Cap silver", (0.82, 0.80, 0.74), rough=0.3, metal=1.0)
    capg = xk.mat("Cap gold", (0.86, 0.68, 0.36), rough=0.3, metal=1.0)
    G = lambda n, c: xk.mat(n, c, rough=0.08, metal=0.5, coat=1.0)
    glasses = [G("Glass red", (0.55, 0.02, 0.03)), G("Glass silver", (0.80, 0.80, 0.80)), G("Glass green", (0.03, 0.26, 0.08)),
               G("Glass gold", (0.75, 0.52, 0.18)), G("Glass blue", (0.03, 0.10, 0.45)), G("Glass pink", (0.75, 0.25, 0.38))]
    bands = [xk.mat("Painted white band", (0.85, 0.84, 0.80), rough=0.35, coat=0.5),
             xk.mat("Painted mica band", (0.90, 0.88, 0.82), rough=0.5, metal=0.3)]
    rng = np.random.default_rng(11)
    order = [0, 1, 2, 3, 4, 5, 3, 0, 5, 2, 1, 4]
    k = 0
    for j in range(NY):
        for i in range(NX):
            cx = -ix / 2 + CELL * (i + 0.5) + rng.uniform(-0.002, 0.002)
            cy = -iy / 2 + CELL * (j + 0.5) + rng.uniform(-0.002, 0.002)
            g = glasses[order[k]]
            band = bands[k % 2] if k in (1, 4, 6, 9) else None
            bauble(f"Bauble {k + 1}", cx, cy, zf + 0.0002, g, capg if order[k] in (0, 3) else capm, band, rng.uniform(0, math.pi))
            k += 1
