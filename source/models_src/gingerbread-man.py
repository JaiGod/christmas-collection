"""Gingerbread man cookie decorated with royal icing.
Reference: standard 5 in (127 mm) gingerbread-man cutter, dough rolled 1/4 in and baked to ~6.5 mm with
puffed, rounded edges that bake darker; white royal icing piped with a #2 tip (~1.8 mm line):
outline, zig-zag cuffs at wrists and ankles, dot eyes, smile, and three candy-coated chocolate buttons."""
import math, bmesh
import numpy as np
import xk
from skimage import measure
from scipy.ndimage import gaussian_filter

META = dict(name="Gingerbread Man Cookie", category="Christmas Baking",
            real_size="127 mm tall x 110 mm wide x 6.5 mm thick (cookie), ~9 mm with buttons",
            description="Baked gingerbread man with rounded puffed edges, darker baked rim, royal-icing outline, "
                        "zig-zag cuffs, dot eyes, piped smile and three candy buttons.",
            reference="5 in gingerbread-man cookie cutter, 1/4 in rolled dough; royal icing piped with a #2 round tip")

MM = 0.001
T = 6.5          # baked thickness (mm)
RE = 2.6         # edge rounding radius (mm)


def seg_dist(px, py, ax, ay, bx, by):
    abx, aby = bx - ax, by - ay
    t = np.clip(((px - ax) * abx + (py - ay) * aby) / (abx * abx + aby * aby), 0, 1)
    return np.hypot(px - ax - t * abx, py - ay - t * aby)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def sdf2(X, Y):
    """Signed distance (mm) of the cutter outline; negative inside."""
    head = np.hypot(X, Y - 40) - 21
    torso = seg_dist(X, Y, 0, 17, 0, -12) - 19.5
    d = smin(head, torso, 5)
    for s in (-1, 1):
        arm = seg_dist(X, Y, s * 16, 15, s * 43, 3) - 11
        leg = seg_dist(X, Y, s * 9, -14, s * 19, -51) - 12.5
        d = smin(d, arm, 6)
        d = smin(d, leg, 5)
    return d


def build():
    # ---------------- cookie body: rounded extrusion of the 2D SDF, meshed with marching cubes
    h = 0.55
    xs = np.arange(-62, 62 + h, h); ys = np.arange(-70, 68 + h, h); zs = np.arange(-1.5, T + 1.5 + h, h)
    X2, Y2 = np.meshgrid(xs, ys, indexing='ij')
    d2 = sdf2(X2, Y2)
    rng = np.random.default_rng(7)
    bump = gaussian_filter(rng.standard_normal(d2.shape), 3.0)
    bump = bump / np.abs(bump).max() * 0.18          # gentle baked surface undulation (mm)
    puff = 0.35 * np.clip(-d2 / 12, 0, 1)            # centre slightly domed from oven spring
    D = d2[:, :, None]; Z = zs[None, None, :]
    top = T + puff[:, :, None] + bump[:, :, None]
    zc = top / 2
    wx = D + RE; wy = np.abs(Z - zc) - (top / 2 - RE)
    d3 = np.minimum(np.maximum(wx, wy), 0) + np.hypot(np.maximum(wx, 0), np.maximum(wy, 0)) - RE
    verts, faces, _, _ = measure.marching_cubes(d3, 0.0, spacing=(h, h, h))
    verts[:, 0] += xs[0]; verts[:, 1] += ys[0]; verts[:, 2] += zs[0]

    # texture: baked colour, darker toward the rim (from the same SDF), fine speckle
    W = 512
    tx = np.linspace(-62, 62, W); ty = np.linspace(-70, 68, W)
    TX, TY = np.meshgrid(tx, ty, indexing='xy')
    dd = sdf2(TX, TY)
    inner = np.array([0.40, 0.165, 0.055]); rim = np.array([0.20, 0.065, 0.018])
    k = np.clip(1 + dd / 5.0, 0, 1)[..., None] ** 1.5
    col = inner * (1 - k) + rim * k
    sp = gaussian_filter(rng.standard_normal((W, W)), 1.0)
    mott = gaussian_filter(rng.standard_normal((W, W)), 12.0)
    col = col * (1 + 0.10 * sp[..., None] / np.abs(sp).max() + 0.6 * mott[..., None] / np.abs(mott).max() * 0.15)
    rgba = np.ones((W, W, 4), np.float32); rgba[..., :3] = np.clip(col, 0, 1)
    ginger = xk.image_mat("Gingerbread baked", rgba, rough=0.78)

    bm = bmesh.new(); uv = bm.loops.layers.uv.new("UVMap")
    bv = [bm.verts.new((v[0] * MM, v[1] * MM, v[2] * MM)) for v in verts]
    for f in faces:
        try:
            face = bm.faces.new((bv[f[0]], bv[f[2]], bv[f[1]]))
        except ValueError:
            continue
        for lp in face.loops:
            co = lp.vert.co
            lp[uv].uv = ((co.x / MM + 62) / 124, (co.y / MM + 70) / 138)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    cookie = xk.from_bmesh("Cookie", bm, ginger)
    mn_z = min(v.co.z for v in cookie.data.vertices)
    for v in cookie.data.vertices: v.co.z -= mn_z
    dec = cookie.modifiers.new("Decimate", 'DECIMATE'); dec.ratio = 0.3

    # ---------------- royal icing
    icing = xk.mat("Royal icing", (0.90, 0.89, 0.86), rough=0.55, sss=0.1)

    def ztop(x, y):
        dd_ = sdf2(np.array(x), np.array(y))
        return T + 0.35 * np.clip(-dd_ / 12, 0, 1) - mn_z

    def line(name, pts2, r=0.9, closed=False):
        p3 = [(x * MM, y * MM, (ztop(x, y) + r * 0.35) * MM) for x, y in pts2]
        return xk.tube(name, p3, r * MM, icing, res=4, closed=closed, bevel_res=3)

    # outline 4 mm inside the cut edge
    cs = measure.find_contours(d2, -4.2)
    c = max(cs, key=len)
    c = c[::5]
    pts = [(xs[0] + i * h, ys[0] + j * h) for i, j in c]
    line("Icing outline", pts, closed=True)

    # zig-zag cuffs across wrists and ankles
    def zigzag(name, cx, cy, ax, ay, half, n=6, amp=2.0):
        al = math.hypot(ax, ay); ax /= al; ay /= al
        nx, ny = -ay, ax
        p = []
        for i in range(n + 1):
            t = -half + 2 * half * i / n
            o = amp if i % 2 else -amp
            p.append((cx + nx * t + ax * o, cy + ny * t + ay * o))
        line(name, p, r=0.85)
    for s in (-1, 1):
        zigzag("Cuff arm", s * 35, 6.2, s * 27, -12, 6.0)
        zigzag("Cuff leg", s * 16.2, -41, s * 10, -37, 7.0)

    # dot eyes
    for s in (-1, 1):
        x, y = s * 7.5, 45.0
        xk.prim("uv_sphere", "Eye", icing, loc=(x * MM, y * MM, (ztop(x, y) + 0.5) * MM),
                scale=(1, 1, 0.6), radius=2.0 * MM, segments=16, ring_count=8)
    # smile
    sm = [(13 * math.cos(a), 44 + 13 * math.sin(a)) for a in np.linspace(math.radians(-145), math.radians(-35), 9)]
    line("Smile", sm, r=0.8)

    # three candy-coated chocolate buttons (generic, unbranded), seated in an icing dab
    shell_cols = [(0.62, 0.02, 0.03), (0.05, 0.35, 0.08), (0.62, 0.02, 0.03)]
    for i, y in enumerate((17.0, 4.5, -8.0)):
        z0 = ztop(0, y)
        xk.prim("uv_sphere", "Button dab", icing, loc=(0, y * MM, (z0 + 0.3) * MM), scale=(1, 1, 0.35),
                radius=4.2 * MM, segments=20, ring_count=10)
        b = xk.prim("uv_sphere", "Button", xk.mat("Candy shell %d" % i, shell_cols[i], rough=0.22, coat=0.8),
                    loc=(0, y * MM, (z0 + 2.4) * MM), scale=(1, 1, 0.44), radius=5.2 * MM, segments=28, ring_count=14)

    # centre on X/Y (outline spans y -64..+61 mm)
    import bpy
    for o in bpy.context.scene.objects:
        if o.type == 'MESH': o.location.y += 1.5 * MM
