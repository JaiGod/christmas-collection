"""Classic jointed teddy bear (seated), 1905-1920 style.
Based on classic mohair bears (Steiff 'Classic 1905/1920' 30 cm series): humped back, long curved arms
reaching past the hips, felt paw pads, large oval felt foot pads, long tapering snout, black shoe-button
eyes set close to the snout, vertically satin-stitched nose with an inverted-Y mouth, cupped round ears.
Parts are separate, as in a real 5-way jointed bear (head, 2 arms, 2 legs on hidden disc joints)."""
import math, bmesh
import numpy as np
from mathutils import Vector
import xk

META = dict(name="Classic Jointed Teddy Bear", category="Toys",
            real_size="30 cm standing size (about 24 cm tall seated)",
            description="Golden mohair-look jointed teddy with humped back, felt paw and foot pads, black button eyes, satin-stitched nose and a red satin neck bow.",
            reference="Classic early-1900s jointed mohair teddy bear proportions (Steiff Classic 1905 / 1920 30 cm replicas)")


# ------------------------------------------------------------------ textures
def fur_tex(base=(0.62, 0.40, 0.16), n=512, seed=1, streak=18):
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 1, (n, n))
    # anisotropic blur: long along v (fur direction), short across u
    k = np.ones(streak) / streak
    a = np.apply_along_axis(lambda c: np.convolve(np.r_[c[-streak:], c, c[:streak]], k, 'same')[streak:-streak], 0, a)
    a = (a - a.mean()) / (a.std() + 1e-6)
    fine = rng.normal(0, 1, (n, n))
    big = rng.normal(0, 1, (n // 32, n // 32)); big = np.kron(big, np.ones((32, 32)))
    big = np.apply_along_axis(lambda c: np.convolve(c, np.ones(31) / 31, 'same'), 0, big)
    big = np.apply_along_axis(lambda c: np.convolve(c, np.ones(31) / 31, 'same'), 1, big)
    v = 1 + 0.16 * a + 0.05 * fine + 0.10 * big / (big.std() + 1e-6)
    v = np.clip(v, 0.55, 1.4)
    img = np.ones((n, n, 4), np.float32)
    # darker roots / lighter tips feel: tint hue slightly with value
    img[..., 0] = np.clip(base[0] * v, 0, 1)
    img[..., 1] = np.clip(base[1] * v ** 1.15, 0, 1)
    img[..., 2] = np.clip(base[2] * v ** 1.4, 0, 1)
    return img


def felt_tex(base=(0.80, 0.68, 0.50), n=256, seed=5):
    rng = np.random.default_rng(seed)
    f = rng.normal(0, 1, (n, n))
    f = np.apply_along_axis(lambda c: np.convolve(c, np.ones(3) / 3, 'same'), 0, f)
    f = np.apply_along_axis(lambda c: np.convolve(c, np.ones(3) / 3, 'same'), 1, f)
    v = 1 + 0.06 * f / (f.std() + 1e-6)
    img = np.ones((n, n, 4), np.float32)
    for i in range(3): img[..., i] = np.clip(base[i] * v, 0, 1)
    return img


def set_sheen(m, w=1.0, tint=(1.0, 0.85, 0.6)):
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Sheen Weight"].default_value = w
    b.inputs["Sheen Roughness"].default_value = 0.35
    b.inputs["Sheen Tint"].default_value = tint + (1.0,)


# ------------------------------------------------------------------ geometry helpers
def catmull(pts, n):
    P = [Vector(p) for p in pts]
    P = [P[0] * 2 - P[1]] + P + [P[-1] * 2 - P[-2]]
    out = []
    segs = len(P) - 3
    for s in range(segs):
        p0, p1, p2, p3 = P[s:s + 4]
        for k in range(n):
            t = k / n
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2])
    return out


def sweep(name, pts, radii, m=None, seg=28, per=10, cap_rings=6, flat=1.0):
    """Organic limb: smooth spline through pts with interpolated radii, rounded caps, cylindrical UVs.
    flat squashes the cross-section along the frame's side axis."""
    C = catmull(pts, per)
    rs = np.interp(np.linspace(0, 1, len(C)), np.linspace(0, 1, len(radii)), radii)
    T = [(C[min(i + 1, len(C) - 1)] - C[max(i - 1, 0)]).normalized() for i in range(len(C))]
    up = Vector((0, 0, 1)) if abs(T[0].z) < 0.9 else Vector((1, 0, 0))
    N = [T[0].cross(up).normalized()]
    for i in range(1, len(C)):
        n_ = N[-1] - T[i] * N[-1].dot(T[i]); N.append(n_.normalized())
    B = [T[i].cross(N[i]) for i in range(len(C))]
    # build ring list incl. caps
    rings = []
    def ring(c, n, b, r):
        return [c + (n * math.cos(2 * math.pi * j / seg) * flat + b * math.sin(2 * math.pi * j / seg)) * r for j in range(seg)]
    for k in range(cap_rings, 0, -1):
        a = (math.pi / 2) * k / cap_rings
        rings.append(ring(C[0] - T[0] * rs[0] * math.sin(a), N[0], B[0], rs[0] * math.cos(a)))
    for i in range(len(C)):
        rings.append(ring(C[i], N[i], B[i], rs[i]))
    for k in range(1, cap_rings + 1):
        a = (math.pi / 2) * k / cap_rings
        rings.append(ring(C[-1] + T[-1] * rs[-1] * math.sin(a), N[-1], B[-1], rs[-1] * math.cos(a)))
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    V = [[bm.verts.new(p) for p in r] for r in rings]
    tip0 = bm.verts.new(C[0] - T[0] * rs[0]); tip1 = bm.verts.new(C[-1] + T[-1] * rs[-1])
    nr = len(V)
    for i in range(nr - 1):
        for j in range(seg):
            f = bm.faces.new((V[i][j], V[i][(j + 1) % seg], V[i + 1][(j + 1) % seg], V[i + 1][j]))
            for l, (uu, vv) in zip(f.loops, ((j, i), (j + 1, i), (j + 1, i + 1), (j, i + 1))):
                l[uvl].uv = (uu / seg, vv / nr * 2.0)
    for j in range(seg):
        bm.faces.new((tip0, V[0][(j + 1) % seg], V[0][j]))
        bm.faces.new((V[-1][j], V[-1][(j + 1) % seg], tip1))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m), C, T


def ellipsoid(name, c, r, m, seg=48, rings=32):
    o = xk.prim("uv_sphere", name, m, loc=(0, 0, 0), segments=seg, ring_count=rings, radius=1.0)
    for v in o.data.vertices:
        v.co = Vector((v.co.x * r[0], v.co.y * r[1], v.co.z * r[2]))
    o.location = c
    return o


def strip(name, pts, wdirs, width, thick, m, per=6):
    """Flat ribbon with real thickness along a smooth path. wdirs: width direction at each control point."""
    C = catmull(pts, per)
    W = catmull(wdirs, per)
    bm = bmesh.new()
    rows = []
    for i, c in enumerate(C):
        t = (C[min(i + 1, len(C) - 1)] - C[max(i - 1, 0)]).normalized()
        w = W[i] - t * W[i].dot(t); w.normalize()
        n = t.cross(w).normalized()
        hw, ht = w * width / 2, n * thick / 2
        rows.append([bm.verts.new(c + a) for a in (-hw - ht, hw - ht, hw + ht, -hw + ht)])
    for r0, r1 in zip(rows, rows[1:]):
        for j in range(4):
            bm.faces.new((r0[j], r0[(j + 1) % 4], r1[(j + 1) % 4], r1[j]))
    bm.faces.new(rows[0][::-1]); bm.faces.new(rows[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m)


def build():
    fur = xk.image_mat("Mohair", fur_tex(), rough=0.85); set_sheen(fur, 0.45, (1.0, 0.75, 0.45))
    fur_short = xk.image_mat("Mohair short", fur_tex(base=(0.58, 0.37, 0.15), seed=7, streak=8), rough=0.85); set_sheen(fur_short, 0.35, (1.0, 0.75, 0.45))
    felt = xk.image_mat("Felt pad", felt_tex(), rough=0.95); set_sheen(felt, 0.5, (1, 1, 1))
    thread = xk.mat("Embroidery floss", (0.025, 0.018, 0.015), rough=0.45, sheen=0.6)
    button = xk.mat("Shoe button", (0.01, 0.01, 0.012), rough=0.12, coat=1.0)
    satin = xk.mat("Red satin ribbon", (0.50, 0.008, 0.018), rough=0.3, coat=0.3)

    # ---------------- torso: egg with humped back, wider at the seat
    tc = Vector((0, 0.012, 0.088))
    torso = ellipsoid("Torso", tc, (0.056, 0.050, 0.082), fur)
    for v in torso.data.vertices:
        x, y, z = v.co
        zn = z / 0.082
        s = 1 + 0.12 * max(0, -zn) - 0.10 * max(0, zn) ** 2      # pear: wide seat, narrower shoulders
        v.co.x *= s; v.co.y *= (1 + 0.06 * max(0, -zn))
        if y > 0 and zn > 0.1:                                     # hump between shoulders
            v.co.y += 0.016 * math.sin(math.pi * min(1, (zn - 0.1) / 0.85)) * (y / 0.05)
        if y < 0 and zn < 0.2:                                     # round tummy
            v.co.y -= 0.006 * (1 - abs(zn - (-0.3)) / 0.8)
    torso.location.z = 0.083
    # seam down the front (real bears have a centre-front seam) -> shallow groove
    for v in torso.data.vertices:
        if v.co.y < -0.02 and abs(v.co.x) < 0.0025:
            v.co.y += 0.0012

    # ---------------- head
    hc = Vector((0, -0.004, 0.198))
    head = ellipsoid("Head", hc, (0.051, 0.047, 0.046), fur)
    for v in head.data.vertices:  # slightly wider cheeks, flatter top
        z = v.co.z / 0.046
        v.co.x *= 1 + 0.05 * (1 - abs(z + 0.2))
        if z > 0.6: v.co.z -= 0.004 * (z - 0.6)
    # snout: long tapering cone-ish muzzle (classic early bears)
    sn, _, _ = sweep("Snout", [hc + Vector((0, -0.020, -0.010)), hc + Vector((0, -0.048, -0.010)), hc + Vector((0, -0.070, -0.008))],
                     [0.026, 0.019, 0.0125], fur_short, seg=32, per=8, cap_rings=6, flat=1.15)
    tip = hc + Vector((0, -0.070 - 0.0125, -0.008))

    # nose: dark pad + vertical satin stitches
    nc = tip + Vector((0, 0.0045, 0.004))
    nose = ellipsoid("NoseBase", nc, (0.0105, 0.0045, 0.0075), thread, seg=24, rings=14)
    nrx, nry, nrz = 0.0105, 0.0045, 0.0075
    for x in np.linspace(-0.0095, 0.0095, 13):
        pts = []
        for k in range(7):
            t = k / 6
            zl = 0.0068 - t * 0.0125
            xl = x * (1 - 0.55 * t)
            q = 1 - (xl / nrx) ** 2 - (zl / nrz) ** 2
            yl = -nry * math.sqrt(max(q, 0.02)) - 0.0004
            pts.append(nc + Vector((xl, yl, zl)))
        xk.tube("NoseStitch", pts, 0.00085, thread, res=4, bevel_res=1)
    # mouth: inverted Y
    mb = nc + Vector((0, -0.0005, -0.0072))
    xk.tube("MouthLine", [mb, mb + Vector((0, 0.0012, -0.007))], 0.0006, thread, res=2, bevel_res=1)
    for sx in (-1, 1):
        m0 = mb + Vector((0, 0.0012, -0.007))
        xk.tube("MouthCurve", [m0, m0 + Vector((sx * 0.004, 0.0025, -0.0025)), m0 + Vector((sx * 0.0085, 0.006, -0.0005))], 0.0006, thread, res=6, bevel_res=1)

    # eyes: shoe buttons set close to the snout base, with thread shank dimple
    for sx in (-1, 1):
        ec = hc + Vector((sx * 0.019, -0.041, 0.009))
        e = ellipsoid("ButtonEye", ec, (0.0048, 0.0038, 0.0048), button, seg=24, rings=12)
        e.rotation_euler = (0, 0, sx * 0.35)

    # ears: cupped rounded discs sewn into the head seam, set wide
    for sx in (-1, 1):
        ear = ellipsoid("Ear", (0, 0, 0), (0.0185, 0.0065, 0.017), fur, seg=32, rings=16)
        for v in ear.data.vertices:
            v.co.y += 0.0065 * (1 - (v.co.x / 0.0185) ** 2 - (max(v.co.z, 0) / 0.017) ** 2)
            if v.co.z < -0.010: v.co.z = -0.010 - (v.co.z + 0.010) * 0.3   # flat sewn base
        ear.location = hc + Vector((sx * 0.037, 0.006, 0.040))
        ear.rotation_euler = (math.radians(-8), sx * math.radians(-28), sx * math.radians(-20))

    # ---------------- arms: long, curved, paws turned in, felt pads
    for sx in (-1, 1):
        sh = Vector((sx * 0.056, 0.006, 0.142))
        pts = [sh, sh + Vector((sx * 0.016, -0.014, -0.034)), sh + Vector((sx * 0.020, -0.040, -0.068)),
               sh + Vector((sx * 0.008, -0.066, -0.084))]
        arm, C, T = sweep("Arm", pts, [0.0175, 0.0165, 0.0148, 0.0158], fur, seg=28, per=8, flat=0.9)
        # felt paw pad on the inner/front face of the paw end
        pc = C[-1] + T[-1] * 0.008
        pad = ellipsoid("PawPad", (0, 0, 0), (0.0115, 0.0030, 0.016), felt, seg=24, rings=12)
        pad.location = pc + Vector((-sx * 0.0115, -0.004, 0.002))
        pad.rotation_euler = (math.radians(-35), 0, sx * math.radians(70))
        # claw stitches (4) over the pad end
        for k in range(4):
            off = (k - 1.5) * 0.0055
            q0 = C[-1] + T[-1] * 0.016
            xk.tube("Claw", [q0 + Vector((0, off, 0.002)), q0 + Vector((0, off, -0.006)) + T[-1] * 0.002],
                    0.0005, thread, res=2, bevel_res=1)
            # keep only lines that lie over the paw: rotate around paw axis later is overkill; small and dark

    # ---------------- legs: seated, pointing forward, big oval feet with felt soles
    for sx in (-1, 1):
        hip = Vector((sx * 0.036, -0.010, 0.040))
        pts = [hip, hip + Vector((sx * 0.006, -0.035, -0.006)), hip + Vector((sx * 0.010, -0.070, -0.010))]
        leg, C, T = sweep("Leg", pts, [0.027, 0.023, 0.022], fur, seg=32, per=8, flat=1.0)
        # upturned foot: extra bulge at end
        foot, Cf, Tf = sweep("Foot", [C[-1] + Vector((0, 0.010, 0.0)), C[-1] + Vector((0, -0.006, 0.006))],
                             [0.022, 0.024], fur, seg=32, per=6, cap_rings=6, flat=1.25)
        fp = Cf[-1] + Tf[-1] * 0.0215
        sole = ellipsoid("FootPad", fp, (0.0175, 0.0035, 0.024), felt, seg=32, rings=14)
        sole.rotation_euler = (math.radians(14), 0, 0)
        # claw stitches over the foot top
        for k in range(4):
            off = (k - 1.5) * 0.0075
            q = Cf[-1] + Vector((off, -0.019, 0.022))
            xk.tube("ToeClaw", [q, q + Vector((0, -0.006, -0.004))], 0.0005, thread, res=2, bevel_res=1)

    # ---------------- red satin bow at the neck
    nz = 0.158
    band = []
    nr = 0.040
    for i in range(25):
        a = 2 * math.pi * i / 24
        band.append(Vector((nr * math.sin(a) * 1.08, -nr * math.cos(a) + 0.006, nz + 0.003 * math.cos(a))))
    strip("RibbonBand", band, [Vector((0, 0, 1))] * len(band), 0.016, 0.0012, satin)
    knot_c = Vector((0, -nr + 0.006 - 0.0045, nz + 0.003))
    knot = ellipsoid("BowKnot", knot_c, (0.0075, 0.0045, 0.0085), satin, seg=24, rings=12)
    for sx in (-1, 1):
        # loop: leaves knot front, swings outward and back to the knot behind
        L = [knot_c + Vector((sx * 0.004, -0.002, 0.001)), knot_c + Vector((sx * 0.018, -0.005, 0.006)),
             knot_c + Vector((sx * 0.032, -0.003, 0.004)), knot_c + Vector((sx * 0.036, 0.003, -0.001)),
             knot_c + Vector((sx * 0.026, 0.007, -0.002)), knot_c + Vector((sx * 0.010, 0.005, -0.001)),
             knot_c + Vector((sx * 0.003, 0.002, 0.0))]
        W = [Vector((0, 0.15, 1))] * len(L)
        strip("BowLoop", L, W, 0.015, 0.0010, satin, per=8)
        # tails: hang down and out with a V-cut look (taper end)
        Tp = [knot_c + Vector((sx * 0.003, -0.002, -0.004)), knot_c + Vector((sx * 0.010, -0.004, -0.018)),
              knot_c + Vector((sx * 0.016, -0.003, -0.034)), knot_c + Vector((sx * 0.020, -0.001, -0.046))]
        Wt = [Vector((1, 0, -0.35 * sx * 0 + 0.0)).normalized()] * len(Tp)
        strip("BowTail", Tp, Wt, 0.013, 0.0010, satin, per=8)
    ground()


def ground():
    import bpy
    bpy.context.view_layer.update()
    mn = min((o.matrix_world @ v.co).z for o in bpy.context.scene.objects if o.type == 'MESH' for v in o.data.vertices)
    for o in bpy.context.scene.objects:
        if o.parent is None: o.location.z -= mn
