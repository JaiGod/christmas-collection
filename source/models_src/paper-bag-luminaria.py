"""Three New Mexico farolitos (luminarias): brown kraft lunch bags, top cuffed outward ~5 cm,
a few cm of sand in the bottom and a lit votive candle set into the sand.
Reference: standard #6 lunch/luminaria bag 6 x 3.5 x 11 in (15.2 x 8.9 x 27.9 cm) with a serrated mouth;
traditional instructions: fold the top down ~2 in, add 2-3 in of sand, nestle a votive (~1.5 x 2 in) in the sand."""
import math, bmesh
import numpy as np
from mathutils import Vector, Euler, noise
import xk

META = dict(name="Paper Bag Luminarias (Farolitos)", category="Christmas Lights",
            real_size="each bag 15.2 x 8.9 cm, 22.9 cm tall after a 5 cm cuff; group approx. 58 cm wide",
            description="Three New Mexico farolitos: brown kraft lunch bags with the serrated mouth folded outward into a 5 cm cuff, "
                        "about 6 cm of sand in the bottom and a lit white votive candle glowing through the paper.",
            reference="#6 kraft lunch / luminaria bag 6 x 3.5 x 11 in; traditional Santa Fe Christmas Eve farolito construction")

BW, BD, BH = 0.152, 0.089, 0.279     # bag footprint and flat height
CUFF = 0.050                         # 2 in cuff folded to the outside
H = BH - CUFF                        # standing height
CR = 0.004                           # corner roundness of an opened bag
SAND = 0.060                         # sand depth
PT = 0.00015                         # kraft paper thickness
N = 160                              # perimeter samples (2 per serration tooth)
TOOTH = 0.0025                       # serration depth


def smooth(a, b, x):
    t = min(max((x - a) / (b - a), 0.0), 1.0); return t * t * (3 - 2 * t)


def perim():
    L = 2 * (BW - 2 * CR) + 2 * (BD - 2 * CR) + 2 * math.pi * CR
    hx, hy = BW / 2 - CR, BD / 2 - CR
    segs = [("l", (BW / 2, -hy), (0, 1), 2 * hy), ("a", (hx, hy), 0.0, math.pi / 2 * CR),
            ("l", (hx, BD / 2), (-1, 0), 2 * hx), ("a", (-hx, hy), math.pi / 2, math.pi / 2 * CR),
            ("l", (-BW / 2, hy), (0, -1), 2 * hy), ("a", (-hx, -hy), math.pi, math.pi / 2 * CR),
            ("l", (-hx, -BD / 2), (1, 0), 2 * hx), ("a", (hx, -hy), 1.5 * math.pi, math.pi / 2 * CR)]
    pts = []
    for i in range(N):
        s = L * i / N
        for kind, p0, d, ln in segs:
            if s <= ln + 1e-9:
                if kind == "l":
                    x, y = p0[0] + d[0] * s, p0[1] + d[1] * s
                    nx, ny = d[1], -d[0]
                else:
                    a = d + s / CR
                    nx, ny = math.cos(a), math.sin(a)
                    x, y = p0[0] + CR * nx, p0[1] + CR * ny
                pts.append((x, y, nx, ny, i / N)); break
            s -= ln
    return pts


def wall_offset(x, y, nx, ny, z):
    """Outward bow of the wide faces and inward gusset crease near the top of the narrow sides."""
    off = 0.0
    if abs(ny) > 0.9:   # wide faces bow out
        off += 0.0028 * math.cos(math.pi * x / BW) * smooth(0.0, 0.09, z) * (1 - 0.35 * z / H)
    if abs(nx) > 0.9:   # side gusset fold memory
        off -= 0.0035 * math.exp(-(y / 0.011) ** 2) * smooth(0.075, 0.16, z)
    return off


def profile():
    """(offset_out, z, is_cuff) from bag bottom, up the wall, over the fold, down the outside cuff."""
    rows = [(0.0, H * (k / 15) ** 1.0, 0) for k in range(16)]
    rf = 0.0007
    for k in range(1, 7):
        a = math.pi * k / 6
        rows.append((rf - rf * math.cos(a), H + rf * math.sin(a), 1))
    for k in range(1, 6):
        rows.append((2 * rf, H - CUFF * k / 5, 1))
    return rows


def kraft_tex(seed, w=512, h=512):
    rng = np.random.default_rng(seed)
    base = np.array([0.50, 0.33, 0.19])
    n = rng.normal(0, 1, (h, w))
    # paper fibres: short streaks blurred along x, plus fine speckle
    k = np.ones(9) / 9
    # kraft fibres run with the machine direction, i.e. up the bag (texture v)
    fib = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 0, rng.normal(0, 1, (h, w)))
    shade = 1 + 0.035 * n + 0.04 * fib
    img = np.ones((h, w, 4), np.float32)
    img[..., :3] = np.clip(base[None, None, :] * shade[..., None], 0, 1)
    return img


def glow_tex(pts, prof, sand, flame_z, w=320, h=128):
    """Light from the flame reaching each point of the paper: cos/r^2, blocked by the sand, dimmer under the cuff."""
    s_len = [0.0]
    for a, b in zip(prof, prof[1:]):
        s_len.append(s_len[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    s_len = np.array(s_len) / s_len[-1]
    zs = np.array([p[1] for p in prof]); cf = np.array([p[2] for p in prof], float)
    img = np.zeros((h, w, 4), np.float32); img[..., 3] = 1
    vals = np.zeros((h, w))
    for j in range(h):
        v = (j + 0.5) / h
        z = np.interp(v, s_len, zs); cuff = np.interp(v, s_len, cf) > 0.5
        for i in range(w):
            u = (i + 0.5) / w
            x, y, nx, ny, _ = pts[min(int(u * N), N - 1)]
            dx, dy, dz = x, y, z - flame_z
            r = math.sqrt(dx * dx + dy * dy + dz * dz)
            cosv = max(0.0, (dx * nx + dy * ny) / r)
            I = cosv / (r * r)
            I *= smooth(sand - 0.004, sand + 0.012, z)            # sand blocks the lower band
            if cuff: I *= 0.30                                    # double layer at the cuff
            vals[j, i] = I
    vals = vals / vals.max()
    vals = vals ** 0.8
    col = np.array([1.0, 0.55, 0.20])
    img[..., :3] = vals[..., None] * col[None, None, :]
    return img


def paper_mat(name, seed, glow_img, strength):
    import bpy
    m = xk.image_mat(name, kraft_tex(seed), rough=0.85)
    nt = m.node_tree; b = nt.nodes.get("Principled BSDF")
    h, w = glow_img.shape[:2]
    im = bpy.data.images.new(name + "_glow", w, h, alpha=True)
    im.pixels.foreach_set(np.ascontiguousarray(glow_img, np.float32).ravel()); im.pack()
    t = nt.nodes.new("ShaderNodeTexImage"); t.image = im
    nt.links.new(t.outputs["Color"], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = strength
    b.inputs["Subsurface Weight"].default_value = 0.15
    return m


def build_bag(tag, seed, loc, rot, burn):
    import bpy
    pts = perim(); prof = profile()
    sand_top = SAND
    vz = sand_top - 0.012                     # votive pressed ~12 mm into the sand
    vh = 0.048 - burn                         # votive height after burning a while
    flame_z = vz + vh + 0.012
    # ---------------- bag skin with UVs (u = around, v = along profile)
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    s_len = [0.0]
    for a, b in zip(prof, prof[1:]):
        s_len.append(s_len[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    grid = []
    for j, (off, z, cuff) in enumerate(prof):
        row = []
        for i, (x, y, nx, ny, u) in enumerate(pts):
            o = off + wall_offset(x, y, nx, ny, min(z, H))
            # handling crinkles: soft low-amplitude dents, none at the flat bottom
            o += 0.0007 * noise.noise(Vector((x * 30 + seed * 3.1, y * 30, min(z, H) * 22))) * smooth(0.0, 0.03, z)
            zz = z
            if j == len(prof) - 1:
                zz -= TOOTH * (i % 2)          # serrated (zig-zag) cut edge of the bag mouth
            row.append(bm.verts.new((x + nx * o, y + ny * o, zz)))
        grid.append(row)
    for j in range(len(prof) - 1):
        for i in range(N):
            i2 = (i + 1) % N
            f = bm.faces.new((grid[j][i], grid[j][i2], grid[j + 1][i2], grid[j + 1][i]))
            u0, u1 = i / N, (i + 1) / N
            v0, v1 = s_len[j] / s_len[-1], s_len[j + 1] / s_len[-1]
            for lp, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                lp[uvl].uv = uv
    bot = bm.faces.new(list(reversed(grid[0])))
    for lp in bot.loops: lp[uvl].uv = (0.5, 0.0)
    bmesh.ops.triangulate(bm, faces=[bot])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    glow = glow_tex(pts, prof, sand_top, flame_z)
    pm = paper_mat("Kraft paper " + tag, seed, glow, 3.0)
    bag = xk.from_bmesh("Bag " + tag, bm, pm)
    for p in bag.data.polygons:
        p.use_smooth = abs(p.normal.z) < 0.9
    sd = bag.modifiers.new("Paper", 'SOLIDIFY'); sd.thickness = PT; sd.offset = 0.0
    # ---------------- sand fill: same footprint inset 1.5 mm, uneven top, votive hollow
    sand_m = xk.image_mat("Sand " + tag, sand_tex(seed), rough=0.95)
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    rings = []
    K = 9
    for k in range(-1, K):
        ring = []
        sc = 1.0 if k < 0 else (1 - k / K)
        for (x, y, nx, ny, u) in pts[::2]:
            px, py = (x - nx * 0.0015) * sc, (y - ny * 0.0015) * sc
            if k < 0:
                z = 0.0006
            else:
                rr = math.hypot(px / 1.0, py / 1.0)
                z = sand_top + 0.0035 * noise.noise(Vector((px * 40 + seed, py * 40, 0.3)))
                de = min(BW / 2 - abs(px), BD / 2 - abs(py))
                z += 0.004 * (1 - smooth(0.0, 0.02, de))                # sand rides up the paper walls
                z += 0.003 * math.exp(-((rr - 0.024) / 0.006) ** 2)   # sand pushed up around the votive
                if rr < 0.021: z = vz + 0.008
            ring.append(bm.verts.new((px, py, z)))
        rings.append(ring)
    centre = bm.verts.new((0, 0, vz + 0.008))
    M = len(rings[0])
    for a, b in zip(rings, rings[1:]):
        for i in range(M):
            f = bm.faces.new((a[i], a[(i + 1) % M], b[(i + 1) % M], b[i]))
            for lp in f.loops: lp[uvl].uv = (lp.vert.co.x * 8 + 0.5, lp.vert.co.y * 8 + 0.5 + lp.vert.co.z * 8)
    for i in range(M):
        f = bm.faces.new((rings[-1][i], rings[-1][(i + 1) % M], centre))
        for lp in f.loops: lp[uvl].uv = (lp.vert.co.x * 8 + 0.5, lp.vert.co.y * 8 + 0.5)
    bf = bm.faces.new(list(reversed(rings[0])))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    sand = xk.from_bmesh("Sand " + tag, bm, sand_m)
    # ---------------- votive candle (38 x 48 mm), melt pool, wick, flame
    wax = xk.mat("Votive wax", (0.93, 0.91, 0.86), rough=0.4, sss=0.6)
    wick_m = xk.mat("Wick", (0.03, 0.025, 0.02), rough=0.9)
    flame = xk.mat("Flame", (1.0, 0.75, 0.35), rough=0.5, emit=(1.0, 0.62, 0.22), emit_strength=40.0)
    top = vz + vh
    vot = xk.lathe("Votive " + tag, [(0, vz), (0.0188, vz), (0.0190, vz + 0.004), (0.0190, top - 0.003), (0.0186, top - 0.0004),
                                     (0.0178, top), (0.0168, top - 0.0012), (0.012, top - 0.0035), (0.004, top - 0.0045), (0, top - 0.0045)],
                   wax, segments=48)
    wb = top - 0.0045
    wick = xk.tube("Wick " + tag, [(0, 0, wb - 0.001), (0, 0, wb + 0.004), (0.0006, 0, wb + 0.0075), (0.0014, 0, wb + 0.0095)], 0.0006, wick_m)
    fz = wb + 0.006
    fl = xk.lathe("Flame " + tag, [(0, fz), (0.0035, fz + 0.004), (0.0042, fz + 0.009), (0.0032, fz + 0.016), (0.0014, fz + 0.022), (0, fz + 0.026)],
                  flame, segments=20)
    # light for the studio render only (not exported)
    ld = bpy.data.lights.new("Candle light " + tag, 'POINT'); ld.energy = 2.2; ld.color = (1.0, 0.6, 0.28); ld.shadow_soft_size = 0.006
    lo = xk.link(bpy.data.objects.new("Candle light " + tag, ld)); lo.location = (0, 0, fz + 0.012)
    # everything was built around (0,0): rotate about the bag centre, then place it
    for o in (bag, sand, vot, wick, fl, lo):
        p = Vector(o.location); p.rotate(Euler((0, 0, rot)))
        o.location = Vector(loc) + p; o.rotation_euler = (0, 0, rot)


def sand_tex(seed, w=256, h=256):
    rng = np.random.default_rng(seed + 7)
    base = np.array([0.78, 0.66, 0.50])
    g = rng.random((h, w))
    shade = 0.82 + 0.3 * g
    dark = rng.random((h, w)) < 0.06
    shade[dark] *= 0.55
    img = np.ones((h, w, 4), np.float32)
    img[..., :3] = np.clip(base[None, None, :] * shade[..., None], 0, 1)
    return img


def build():
    build_bag("A", 3, (-0.205, 0.035, 0.0), math.radians(9), 0.004)
    build_bag("B", 11, (0.0, -0.025, 0.0), math.radians(-5), 0.010)
    build_bag("C", 23, (0.205, 0.04, 0.0), math.radians(14), 0.0)
