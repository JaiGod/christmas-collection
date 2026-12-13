"""Paper chain garland: 22 interlocked loops made from 1 x 8 in (25 x 203 mm) construction-paper strips,
alternating red and green, hung as a catenary swag. Each loop is a real strip with 0.25 mm thickness,
a 25 mm glued overlap (the strip spirals round 1.14 turns so the overlap sits one paper thickness proud),
and consecutive loops are rolled 90 degrees so each passes through its neighbours like a real chain."""
import math, bmesh
import numpy as np
from mathutils import Vector
import xk

META = dict(name="Paper Chain Garland", category="Garlands & Decor",
            real_size="22 links, ~1.15 m of chain hung as a ~0.95 m swag; loops ~64 x 48 mm from 25 x 203 mm strips",
            description="Hand-made red and green construction-paper chain: each 1 x 8 in strip is curled into a loop with a "
                        "glued 1 in overlap and threaded through the previous loop, alternating colours.",
            reference="Classic classroom paper chain made from pre-cut 1 x 8 in chain strips (e.g. Hygloss Super Chain "
                      "Strips 1\" x 8\"); construction paper ~0.25 mm thick")

W = 0.0254        # strip width
T = 0.00025       # paper thickness
STRIP = 0.203     # strip length
OVER = 0.025      # glued overlap
A, B = 0.032, 0.024   # loop semi-axes (perimeter ~177 mm = 203 - 25 - a little curl)
PITCH = 0.052


def paper_tex(base, seed):
    rng = np.random.default_rng(seed)
    n = 256
    img = np.zeros((n, n, 4), np.float32); img[..., :3] = base; img[..., 3] = 1
    fib = rng.normal(0, 1, (n, n)).astype(np.float32)
    # construction paper: short fibres -> blur slightly along one axis
    fib = (fib + np.roll(fib, 1, 1) + np.roll(fib, 2, 1) + np.roll(fib, -1, 1)) / 4
    img[..., :3] *= (1 + 0.06 * fib)[..., None]
    np.clip(img, 0, 1, out=img)
    return img


def loop_mesh(bm, uvl, center, ex, ey, ez, seam, mat_idx, jitter):
    """Strip swept round an ellipse in plane (ex, ey); strip width along ez."""
    P = math.pi * (3 * (A + B) - math.sqrt((3 * A + B) * (A + 3 * B)))
    tot = 2 * math.pi * (1 + OVER / P)
    n = 84
    rows = []
    for i in range(n + 1):
        f = i / n
        t = seam + tot * f
        off = T * 1.15 * f * (2 * math.pi / tot) * (tot / (2 * math.pi))  # grows by ~1.15 T over the loop
        # gentle teardrop: paper bulges less at the glued (stiffer) end
        a = A * (1 + 0.04 * math.cos(t - seam)) * (1 + jitter)
        b = B * (1 - jitter * 0.5)
        x, y = a * math.cos(t), b * math.sin(t)
        nx, ny = b * math.cos(t), a * math.sin(t)
        L = math.hypot(nx, ny); nx /= L; ny /= L
        p = center + ex * (x + nx * off) + ey * (y + ny * off)
        nrm = ex * nx + ey * ny
        ring = []
        for (dn, dw) in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
            ring.append(bm.verts.new(p + nrm * (dn * T) + ez * (dw * W)))
        rows.append((ring, f))
    for (r0, f0), (r1, f1) in zip(rows, rows[1:]):
        for k in range(4):
            fc = bm.faces.new((r0[k], r0[(k + 1) % 4], r1[(k + 1) % 4], r1[k]))
            fc.material_index = mat_idx; fc.smooth = k in (1, 3)
            u0, u1 = f0 * 3.0, f1 * 3.0
            vv = (0, 0.02, 1, 1.02)
            for lp, (u, v) in zip(fc.loops, ((u0, vv[k]), (u0, vv[(k + 1) % 4]), (u1, vv[(k + 1) % 4]), (u1, vv[k]))):
                lp[uvl].uv = (u, v)
    for ring, _ in (rows[0], rows[-1]):
        fc = bm.faces.new(ring if ring is rows[-1][0] else list(reversed(ring)))
        fc.material_index = mat_idx


def build():
    red = xk.image_mat("Construction paper red", paper_tex((0.52, 0.035, 0.04), 1), rough=0.88)
    green = xk.image_mat("Construction paper green", paper_tex((0.03, 0.24, 0.07), 2), rough=0.88)
    N = 22
    # catenary through the link centres: arc length L, span S
    L = PITCH * (N - 1)
    S = 0.88
    lo, hi = 0.05, 10.0
    for _ in range(80):
        a = (lo + hi) / 2
        if 2 * a * math.sinh(S / (2 * a)) > L: lo = a
        else: hi = a
    a = (lo + hi) / 2

    def pt(s):  # arc length from centre -> x
        x = a * math.asinh(s / a)
        return Vector((x, 0, a * math.cosh(x / a) - a)), Vector((1, 0, math.sinh(x / a))).normalized()

    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    rng = np.random.default_rng(7)
    for i in range(N):
        s = (i - (N - 1) / 2) * PITCH
        c, tng = pt(s)
        side = Vector((0, 1, 0))
        perp = tng.cross(side).normalized()     # in XZ plane, normal to the chain
        roll = math.radians(rng.uniform(-6, 6))
        if i % 2 == 0:
            ey0, ez0 = perp, side
        else:
            ey0, ez0 = side, perp
        ey = ey0 * math.cos(roll) + ez0 * math.sin(roll)
        ez = ez0 * math.cos(roll) - ey0 * math.sin(roll)
        seam = rng.uniform(0, 2 * math.pi)
        loop_mesh(bm, uvl, c, tng, ey, ez, seam, i % 2, float(rng.uniform(-0.01, 0.01)))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me_o = xk.from_bmesh("PaperChain", bm, smooth=False)
    me_o.data.materials.append(red); me_o.data.materials.append(green)
    # rest lowest point on Z=0, centre X/Y
    mn = min((v.co.z for v in me_o.data.vertices))
    for v in me_o.data.vertices: v.co.z -= mn
