"""German Christstollen (Dresden-style stollen) on a wooden board, one end sliced to show the marzipan core.
Reference: a 1 kg stollen is about 30 cm long, 12 cm wide and 6-7 cm tall. The dough is rolled out, a log of
marzipan laid along it and the dough folded over lengthways, which gives the loaf its characteristic off-centre
ridge and crease. After baking it is brushed with melted butter and coated thickly in icing sugar.
Crumb is yellow, dense, with rum-soaked raisins, candied orange peel and citron, and slivered almonds."""
import math, random
import bpy, bmesh
import numpy as np
from mathutils import Vector, Matrix
from scipy import ndimage
import xk

META = dict(name="Stollen (Christstollen)", category="Christmas Food",
            real_size="Loaf approx. 30 cm (whole) x 12 cm x 6.5 cm, 1 kg; board 46 x 24 cm",
            description="Folded German Christmas stollen thickly coated in powdered sugar, with the characteristic "
                        "lengthwise fold ridge. The sliced end and two cut slices show the golden crumb, a buttery "
                        "crust ring, rum raisins, candied peel, almonds and the round marzipan core.",
            reference="Dresdner Christstollen, 1 kg loaf with marzipan log (Marzipanstollen)")

random.seed(3)
rng = np.random.default_rng(3)

# cross-section control points (y, z), counter-clockwise from bottom centre; fold crease at y ~ +0.017
CTRL = [(0.0, 0.0), (0.045, 0.0), (0.057, 0.005), (0.062, 0.019), (0.059, 0.034), (0.048, 0.046), (0.032, 0.051),
        (0.019, 0.047), (0.009, 0.050), (-0.004, 0.061), (-0.022, 0.066), (-0.040, 0.061), (-0.054, 0.046),
        (-0.061, 0.027), (-0.059, 0.009), (-0.048, 0.0005)]
MARZ = (-0.006, 0.029, 0.0135)   # marzipan core centre y, z, radius

def section(n=80):
    P = CTRL; m = len(P); out = []
    per = n // m
    for i in range(m):
        p0, p1, p2, p3 = (Vector(P[(i + k) % m]) for k in (-1, 0, 1, 2))
        for j in range(per):
            t = j / per
            q = 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)
            out.append((q.x, max(0.0, q.y)))
    return out

# texture window for the cut face
YMIN, YMAX, ZMIN, ZMAX = -0.068, 0.068, -0.004, 0.072
def face_uv(y, z):
    return ((y - YMIN) / (YMAX - YMIN), (z - ZMIN) / (ZMAX - ZMIN))

def fbm(h, w, scales, amps, seed=0):
    r = np.random.default_rng(seed); out = np.zeros((h, w), np.float32)
    for s, a in zip(scales, amps):
        g = r.standard_normal((s, max(2, s * w // h + 1))).astype(np.float32)
        out += a * ndimage.zoom(g, (h / g.shape[0], w / g.shape[1]), order=3, mode='grid-wrap')[:h, :w]
    out -= out.min(); out /= out.max(); return out

def cut_texture(sec):
    W, H = 768, 400
    ys = YMIN + (np.arange(W) + 0.5) / W * (YMAX - YMIN)
    zs = ZMIN + (np.arange(H) + 0.5) / H * (ZMAX - ZMIN)
    Y, Z = np.meshgrid(ys, zs)
    # point-in-polygon (ray casting)
    inside = np.zeros_like(Y, bool); P = sec
    for i in range(len(P)):
        (y1, z1), (y2, z2) = P[i], P[(i + 1) % len(P)]
        c = ((z1 > Z) != (z2 > Z)) & (Y < (y2 - y1) * (Z - z1) / (z2 - z1 + 1e-12) + y1)
        inside ^= c
    px = (YMAX - YMIN) / W
    dist = ndimage.distance_transform_edt(inside) * px          # metres to the outer edge
    n = fbm(H, W, (10, 30, 90), (1, .6, .5), seed=4)
    crumb = np.array([0.76, 0.55, 0.22]); crumb2 = np.array([0.66, 0.45, 0.16])
    col = crumb * (1 - n[..., None] * 0.6) + crumb2 * (n[..., None] * 0.6)
    # small air holes in the dense crumb
    holes = ndimage.binary_dilation(rng.random((H, W)) > 0.996, iterations=1)
    col[holes] *= 0.65
    # fruit, peel, almonds
    def blob(cy, cz, ry, rz, ang, c, wob=0.25):
        ca, sa = math.cos(ang), math.sin(ang)
        u = ((Y - cy) * ca + (Z - cz) * sa) / ry; v = (-(Y - cy) * sa + (Z - cz) * ca) / rz
        th = np.arctan2(v, u); rr = np.sqrt(u * u + v * v) * (1 + wob * np.sin(3 * th + cy * 900) * 0.5)
        mk = rr < 1
        col[mk] = c * (0.85 + 0.15 * (1 - rr[mk]))[..., None]
    mz_y, mz_z, mz_r = MARZ
    for i in range(120):
        y = random.uniform(-0.058, 0.058); z = random.uniform(0.004, 0.06)
        if math.hypot(y - mz_y, z - mz_z) < mz_r + 0.004: continue
        iy = int((y - YMIN) / (YMAX - YMIN) * W); iz = int((z - ZMIN) / (ZMAX - ZMIN) * H)
        if not (0 <= iy < W and 0 <= iz < H) or dist[iz, iy] < 0.006: continue
        k = random.random(); a = random.uniform(0, math.pi)
        if k < 0.62: blob(y, z, random.uniform(0.0026, 0.0042), random.uniform(0.0018, 0.003), a, np.array([0.11, 0.035, 0.015]))      # rum raisins
        elif k < 0.76: blob(y, z, random.uniform(0.0018, 0.003), random.uniform(0.0016, 0.0026), a, np.array([0.62, 0.26, 0.035]), 0.05)  # orange peel
        elif k < 0.83: blob(y, z, random.uniform(0.0018, 0.0028), random.uniform(0.0015, 0.0024), a, np.array([0.50, 0.44, 0.14]), 0.05)  # citron
        else: blob(y, z, random.uniform(0.003, 0.0045), 0.0008, a, np.array([0.86, 0.76, 0.55]), 0.0)                                       # slivered almond
    # marzipan core with a compressed darker dough ring around it
    rr = np.hypot(Y - mz_y, Z - mz_z)
    ring = np.clip(1 - np.abs(rr - mz_r - 0.0012) / 0.0012, 0, 1)[..., None]
    col = col * (1 - 0.35 * ring) + np.array([0.45, 0.27, 0.08]) * 0.35 * ring
    mzn = fbm(H, W, (40, 120), (1, .5), seed=9)[..., None]
    marz = np.array([0.80, 0.66, 0.38]) * (0.95 + 0.07 * mzn)
    mk = (rr < mz_r)[..., None]
    col = np.where(mk, marz, col)
    # buttery golden-brown crust ring, then the icing sugar coat on the outside
    crust = np.clip(1 - (dist - 0.0015) / 0.003, 0, 1)[..., None]
    col = col * (1 - crust) + np.array([0.42, 0.22, 0.07]) * crust
    sugar = (dist < 0.0016)[..., None]
    col = np.where(sugar, np.array([0.86, 0.85, 0.82]), col)
    rgba = np.concatenate([np.clip(col, 0, 1), np.ones((H, W, 1))], 2).astype(np.float32)
    return xk.image_mat("Stollen cut crumb", rgba, rough=0.75)

def sugar_texture():
    H, W = 256, 512
    n = fbm(H, W, (8, 32, 128), (1, .7, .6), seed=2)
    base = np.array([0.88, 0.87, 0.84]); thin = np.array([0.80, 0.70, 0.52])  # butter-soaked spots where sugar is thinner
    t = np.clip((n - 0.62) / 0.25, 0, 1)[..., None] * 0.55
    col = base * (1 - t) + thin * t
    col *= (0.93 + 0.09 * rng.random((H, W, 1)))
    rgba = np.concatenate([col, np.ones((H, W, 1))], 2).astype(np.float32)
    return xk.image_mat("Powdered sugar coat", rgba, rough=0.92)

def grain(x, y, z):
    return (0.6 * math.sin(230 * x + 1.7) * math.sin(260 * y + 0.3) * math.sin(250 * z)
            + 0.4 * math.sin(520 * x + 4 * z) * math.sin(470 * y - 1.1))

def loaf_mesh(name, sec, x_start, x_cut, end_len, m_sugar, m_cut, uv_off=0.0):
    """Loaf from a rounded end (x_start) to a flat cut (x_cut). Sides UV-mapped to the sugar texture."""
    N = len(sec)
    xs = []
    nr = 90
    for i in range(nr + 1):
        t = i / nr
        xs.append(x_start + (x_cut - x_start) * (t if t > 0.25 else 0.25 * (1 - math.cos(t / 0.25 * math.pi / 2))))
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    rings = []
    tip = bm.verts.new((x_start - 0.002, 0.0, 0.020))
    for x in xs:
        e = min(1.0, (x - x_start) / end_len)
        f = math.sqrt(max(0.0, 1 - (1 - e) ** 2))           # rounded end
        ring = []
        blend = min(1.0, max(0.0, (x_cut - x) / 0.03))      # keep the cut face matching the crumb texture
        wy = 1 + blend * (0.035 * math.sin(x * 23 + 1) + 0.02 * math.sin(x * 61 + 2))
        wz = 1 + blend * (0.05 * math.sin(x * 29 + 2) + 0.025 * math.sin(x * 73))
        for (y, z) in sec:
            yy = y * (0.35 + 0.65 * f) if f < 1 else y
            zz = z * (0.30 + 0.70 * f ** 0.8) if f < 1 else z
            yy *= wy; zz *= wz
            if z > 0.03:   # the folded lip wanders a little along the loaf
                yy += blend * 0.003 * math.sin(x * 37 + 0.5) * min(1, (z - 0.03) / 0.02)
            ring.append(bm.verts.new((x, yy, zz)))
        rings.append(ring)
    for k in range(len(rings) - 1):
        a, b = rings[k], rings[k + 1]
        for i in range(N):
            f = bm.faces.new((a[i], a[(i + 1) % N], b[(i + 1) % N], b[i]))
            uvs = [(k / nr * 0.9 + uv_off, i / N), (k / nr * 0.9 + uv_off, (i + 1) / N), ((k + 1) / nr * 0.9 + uv_off, (i + 1) / N), ((k + 1) / nr * 0.9 + uv_off, i / N)]
            for lp, uv in zip(f.loops, uvs): lp[uvl].uv = uv
    for i in range(N):
        f = bm.faces.new((tip, rings[0][(i + 1) % N], rings[0][i]))
        for lp in f.loops: lp[uvl].uv = (0.0, i / N)
    cut = bm.faces.new(rings[-1]); cut.material_index = 1
    for lp in cut.loops: lp[uvl].uv = face_uv(lp.vert.co.y, lp.vert.co.z)
    # icing-sugar crust: gentle lumpy relief (not on the flat bottom or the cut face)
    lumps = [Vector((random.uniform(x_start, x_cut), random.uniform(-0.06, 0.06), random.uniform(0.01, 0.07))) for _ in range(160)]
    for ring in rings[:-1]:
        for v in ring:
            if v.co.z > 0.002:
                nrm = Vector((0, v.co.y, v.co.z - 0.028)).normalized()
                blend = min(1.0, max(0.0, (x_cut - v.co.x) / 0.012))
                lump = sum(math.exp(-((v.co - c).length / 0.007) ** 2) for c in lumps if abs(c.x - v.co.x) < 0.02)
                v.co += nrm * blend * (0.0007 * grain(v.co.x, v.co.y, v.co.z) + 0.0016 * min(1.2, lump))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, None)
    o.data.materials.append(m_sugar); o.data.materials.append(m_cut)
    for p in o.data.polygons: p.use_smooth = p.material_index == 0
    return o

def slice_mesh(name, sec, t, m_sugar, m_cut):
    """Slice of thickness t: two cut faces (textured crumb) and a thin sugar-coated rim."""
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    N = len(sec)
    a = [bm.verts.new((0.0, y, z)) for (y, z) in sec]
    b = [bm.verts.new((t, y, z)) for (y, z) in sec]
    for i in range(N):
        f = bm.faces.new((a[i], b[i], b[(i + 1) % N], a[(i + 1) % N]))
        for lp, uv in zip(f.loops, [(0, i / N), (0.05, i / N), (0.05, (i + 1) / N), (0, (i + 1) / N)]): lp[uvl].uv = uv
    for ring in (a, b):
        f = bm.faces.new(ring if ring is b else list(reversed(ring))); f.material_index = 1
        for lp in f.loops: lp[uvl].uv = face_uv(lp.vert.co.y, lp.vert.co.z)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, None)
    o.data.materials.append(m_sugar); o.data.materials.append(m_cut)
    for p in o.data.polygons: p.use_smooth = p.material_index == 0
    return o

def board_material():
    H, W = 256, 1024
    n = fbm(H, W, (4, 16), (1, .5), seed=7)
    yy = np.linspace(0, 1, H)[:, None]
    rings = np.sin((yy * 38 + n * 3.0) * math.pi * 2) * 0.5 + 0.5
    fine = fbm(H, W, (64, 200), (1, 1), seed=8)
    light = np.array([0.42, 0.24, 0.11]); dark = np.array([0.26, 0.13, 0.05])
    t = (rings ** 3 * 0.7 + fine * 0.3)[..., None]
    col = light * (1 - t) + dark * t
    rgba = np.concatenate([col, np.ones((H, W, 1))], 2).astype(np.float32)
    return xk.image_mat("Beech board", rgba, rough=0.55)

def build():
    sec = section(80)
    m_sugar = sugar_texture()
    m_cut = cut_texture(sec)
    m_board = board_material()
    m_dust = xk.mat("Icing sugar dust", (0.88, 0.87, 0.85), rough=0.95)

    TB = 0.02  # board thickness
    # board: 46 x 24 x 2 cm beech serving board with rounded corners / eased edges
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0.04, 0.0, TB / 2))
    bd = bpy.context.active_object; bd.name = "Serving board"; bd.scale = (0.46, 0.24, TB)
    bpy.ops.object.transform_apply(scale=True)
    xk.assign(bd, m_board); xk.bevel(bd, 0.004, 3)

    # loaf: rounded end at -X, cut face at +X (several slices already taken)
    loaf = loaf_mesh("Stollen loaf", sec, -0.15, 0.085, 0.045, m_sugar, m_cut)
    loaf.location.z = TB

    # two slices fanned on the board in front of the cut face, crumb side up
    for k, (x, y, rz, tilt) in enumerate([(0.168, -0.012, 10, 0.0), (0.245, 0.016, -12, 0.0)]):
        s = slice_mesh(f"Stollen slice {k + 1}", sec, 0.015, m_sugar, m_cut)
        # lie flat: rotate so the slice thickness is vertical and the cut face points up
        R = Matrix.Rotation(math.radians(rz), 4, 'Z') @ Matrix.Rotation(math.radians(-90), 4, 'Y')
        s.matrix_world = Matrix.Translation((x, y, TB)) @ R

    # icing sugar dust fallen around the loaf (thin flat patches with real thickness)
    bm = bmesh.new()
    for i in range(320):
        side = random.choice((-1, 1))
        x = random.uniform(-0.165, 0.08); y = side * (0.062 + abs(random.gauss(0, 0.008)))
        if random.random() < 0.12: x, y = random.uniform(-0.19, -0.155), random.uniform(-0.04, 0.04)
        r = random.uniform(0.0008, 0.0026)
        M = Matrix.Translation((x, y, TB + 0.0002)) @ Matrix.Diagonal((r, r * random.uniform(0.5, 1), 0.00025, 1))
        bmesh.ops.create_uvsphere(bm, u_segments=8, v_segments=3, radius=1.0, matrix=M)
    xk.from_bmesh("Sugar dust", bm, m_dust)

    # centre the whole set on X/Y (board defines the footprint)
    for o in bpy.context.scene.objects:
        if o.parent is None: o.location.x -= 0.04
