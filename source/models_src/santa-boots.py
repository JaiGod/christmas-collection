"""Pair of Santa Claus boots: black leather pull-on boots with white faux-fur cuffs and a strap with gold buckle.
Reference: men's Santa costume / 'Santa Claus boots' (Morris Costumes, Pleaser 'Santa' style): knee-high black
leather (vinyl) boots, ~40-43 cm tall incl. cuff, rounded toe, ~2.5 cm block heel, wide shaft that slips over
trousers, 8-10 cm deep faux-fur cuff rolled over the top edge, strap with a square gold buckle round the lower shaft.
Built like a real boot: lasted upper on a separate rubber outsole + stacked heel, back seam, welt stitching,
ankle creases, wall thickness and a lining visible inside the opening."""
import math, bmesh
import numpy as np
from mathutils import Vector
import xk

META = dict(name="Santa Boots (pair)", category="Santa & Clothing",
            real_size="each boot about 31 cm long x 12 cm wide (17 cm across the fur cuff) x 40 cm tall, men's US 11",
            description="Knee-high black leather Santa boots with rolled white faux-fur cuffs, ankle straps with square gold buckles, rubber soles and 2.5 cm stacked heels.",
            reference="Men's Santa Claus costume boots (knee-high black leather/vinyl, faux-fur cuff, buckle strap), sized on a US men's 11 last")

# ------------------------------------------------------------------ dimensions (metres)
XB, XF = -0.062, 0.238      # heel back / toe tip of the upper (foot length ~0.30)
SOLE_T = 0.012              # outsole thickness under the forefoot
HEEL_H = 0.024              # extra heel lift
Z_TOP = 0.355               # top edge of the leather shaft (hidden under the fur)
SHAFT_A, SHAFT_B = 0.068, 0.058   # shaft half-length (x) / half-width (y)
FOOT_W = 0.053              # half width of the forefoot


def smooth(t):
    t = min(1.0, max(0.0, t)); return t * t * (3 - 2 * t)


def heel_lift(x):
    """Heel pitch: rear of the boot is raised by the heel; forefoot flat; slight toe spring."""
    lift = HEEL_H * (1 - smooth((x - 0.0) / 0.11))
    lift += 0.006 * smooth((x - 0.17) / 0.07)   # toe spring
    return lift


def section(z):
    """Horizontal cross-section of the upper at height z (above the sole top): returns (xb, xf, wb, wf)."""
    # front extent follows the vamp/instep line
    toe_h = 0.058
    if z < toe_h:
        k = z / toe_h
        xf = XF - 0.018 * (1 - math.sqrt(max(0.0, 1 - (1 - k) ** 2))) - 0.035 * k ** 3   # rounded toe box
    else:
        k = smooth((z - toe_h) / 0.12)
        xf = (XF - 0.035) * (1 - k) + SHAFT_A * k
        xf -= 0.012 * math.sin(math.pi * min(1, (z - toe_h) / 0.12)) * 0   # keep straight instep
    # back: heel cup bulges slightly then shaft
    xb = XB + 0.006 * math.sin(math.pi * min(1, z / 0.07)) * 0 + 0.004 * smooth((z - 0.02) / 0.05)
    xb = min(xb, -SHAFT_A)
    # half width at front and back of the section
    wf = FOOT_W * (1 - smooth((z - 0.04) / 0.14)) + SHAFT_B * smooth((z - 0.04) / 0.14)
    wb = 0.040 + (SHAFT_B - 0.040) * smooth((z - 0.01) / 0.10)
    if z < 0.008:  # bottom edge rounds in toward the welt
        s = 1 - 0.06 * (1 - z / 0.008) ** 2
        wf *= s; wb *= s
    # shaft gently flares toward the top (calf)
    flare = 1 + 0.10 * smooth((z - 0.17) / 0.18)
    if z > 0.17:
        c = (xb + xf) / 2; h = (xf - xb) / 2 * flare
        xb, xf = c - h, c + h; wf *= flare; wb *= flare
    return xb, xf, wb, wf


def ring_pts(z, n, side=1.0, shrink=0.0):
    xb, xf, wb, wf = section(z)
    xb += shrink; xf -= shrink; wb -= shrink; wf -= shrink
    c, a = (xb + xf) / 2, (xf - xb) / 2
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / n
        ct, st = math.cos(t), math.sin(t)
        x = c + a * math.copysign(abs(ct) ** 0.75, ct)
        u = (x - xb) / max(1e-6, xf - xb)            # 0 at heel, 1 at toe
        w = wb + (wf - wb) * smooth(u * 1.3)
        if u > 0.70 and a > 0.1:                     # rounded toe (not pointed)
            w *= 1 - 0.30 * ((u - 0.70) / 0.30) ** 2.2
        y = w * math.copysign(abs(st) ** 0.8, st)
        pts.append(Vector((x, y * side, z)))
    return pts


def loft(name, rings, m, closed_bottom=None, uv_scale=(1, 1)):
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    V = [[bm.verts.new(p) for p in r] for r in rings]
    n = len(rings[0])
    for i in range(len(V) - 1):
        for j in range(n):
            f = bm.faces.new((V[i][j], V[i][(j + 1) % n], V[i + 1][(j + 1) % n], V[i + 1][j]))
            for l, (uu, vv) in zip(f.loops, ((j, i), (j + 1, i), (j + 1, i + 1), (j, i + 1))):
                l[uvl].uv = (uu / n * uv_scale[0], vv / len(V) * uv_scale[1])
    if closed_bottom is not None:
        for idx in closed_bottom:
            c = bm.verts.new(sum((v.co for v in V[idx]), Vector()) / n)
            for j in range(n):
                bm.faces.new((V[idx][j], V[idx][(j + 1) % n], c) if idx == 0 else (V[idx][(j + 1) % n], V[idx][j], c))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m)


def deform_pitch(o):
    for v in o.data.vertices:
        v.co.z += heel_lift(v.co.x)


# ------------------------------------------------------------------ textures
def fur_tex(n=512, seed=3):
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 1, (n, n))
    for ax, k in ((0, 9), (1, 3)):
        a = np.apply_along_axis(lambda c: np.convolve(np.r_[c[-k:], c, c[:k]], np.ones(k) / k, 'same')[k:-k], ax, a)
    a = (a - a.mean()) / (a.std() + 1e-6)
    big = rng.normal(0, 1, (n // 16, n // 16)); big = np.kron(big, np.ones((16, 16)))
    for ax in (0, 1):
        big = np.apply_along_axis(lambda c: np.convolve(np.r_[c[-15:], c, c[:15]], np.ones(15) / 15, 'same')[15:-15], ax, big)
    big /= big.std() + 1e-6
    v = np.clip(0.93 + 0.05 * a + 0.04 * big, 0.75, 1.0)
    img = np.ones((n, n, 4), np.float32)
    img[..., 0] = 0.86 * v; img[..., 1] = 0.85 * v; img[..., 2] = 0.82 * v
    return img


def leather_tex(n=512, seed=7):
    """Black leather with faint pebble grain (value variation only)."""
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 1, (n, n))
    for ax in (0, 1):
        a = np.apply_along_axis(lambda c: np.convolve(np.r_[c[-2:], c, c[:2]], np.ones(3) / 3, 'same')[2:-2], ax, a)
    a /= a.std() + 1e-6
    v = 0.018 + 0.004 * a
    img = np.ones((n, n, 4), np.float32)
    img[..., 0] = v; img[..., 1] = v * 0.95; img[..., 2] = v * 0.92
    return np.clip(img, 0, 1)


# ------------------------------------------------------------------ parts
def build_boot(side, mats):
    leather, lining, rubber, fur, brass, thread = mats
    objs = []
    N = 64
    # ---- leather upper: outer wall up to Z_TOP, then inner wall down to the foot bed
    zs = [SOLE_T - 0.002 + (Z_TOP - SOLE_T + 0.002) * (i / 46) ** 1.15 for i in range(47)]
    rings = [ring_pts(z, N, side) for z in zs]
    # rolled top edge (wall thickness 2.5 mm) and inner lining wall
    rings.append([p + (Vector((p.x, p.y, 0)) - Vector((0, 0, 0))).normalized() * 0 + Vector((0, 0, 0.002)) for p in ring_pts(Z_TOP, N, side, shrink=0.0012)])
    for z in (Z_TOP, Z_TOP - 0.03, 0.26, 0.18, 0.12):
        rings.append(ring_pts(z, N, side, shrink=0.0035 + (0.003 if z < 0.2 else 0)))
    up = loft("Upper", rings, leather, closed_bottom=[0, len(rings) - 1], uv_scale=(3, 6))
    # ankle creases on the vamp (front) and a slight slouch in the shaft
    for v in up.data.vertices:
        z = v.co.z
        if 0.10 < z < 0.24:
            front = max(0.0, v.co.x - 0.0) / 0.07
            env = math.sin(math.pi * (z - 0.10) / 0.14) * min(1.0, front)
            r = Vector((v.co.x - 0.0, v.co.y, 0))
            if r.length > 1e-6:
                d = -0.0014 * env * max(0, math.sin((z - 0.10) * 2 * math.pi / 0.028)) ** 2
                v.co += r.normalized() * d
        if z > 0.2:
            v.co.x += 0.004 * math.sin((z - 0.2) * 9) * side * 0
    objs.append(up)

    # ---- outsole (follows the footprint, 4 mm proud of the upper = welt) and stacked heel
    sole_rings = []
    for z in (0.0, 0.002, SOLE_T - 0.002, SOLE_T):
        p = ring_pts(0.004, N, side, shrink=-0.0045 + (0.0012 if z in (0.0, SOLE_T) else 0))
        sole_rings.append([Vector((q.x, q.y, z)) for q in p])
    sole = loft("Outsole", sole_rings, rubber, closed_bottom=[0, len(sole_rings) - 1])
    objs.append(sole)
    # welt stitch line around the upper just above the sole
    st = [Vector((q.x, q.y, SOLE_T + 0.0012)) for q in ring_pts(0.004, 40, side, shrink=-0.0028)]
    stitch = xk.tube("Welt stitch", st, 0.0007, thread, closed=True, res=3, bevel_res=1)
    objs.append(stitch)

    for o in objs:
        deform_pitch(o)

    # heel block: footprint of the rear 8 cm, from floor to the underside of the pitched sole
    hp = [q for q in ring_pts(0.004, 96, side, shrink=-0.0035) if q.x < XB + 0.075]
    hp.sort(key=lambda q: math.atan2(q.y * side, -(q.x - (XB + 0.035))))
    bm = bmesh.new()
    bot = [bm.verts.new((q.x, q.y, 0.0)) for q in hp]
    top = [bm.verts.new((q.x, q.y, heel_lift(q.x) + 0.0015)) for q in hp]
    n = len(hp)
    for j in range(n):
        bm.faces.new((bot[j], bot[(j + 1) % n], top[(j + 1) % n], top[j]))
    bm.faces.new(bot[::-1]); bm.faces.new(top)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    heel = xk.from_bmesh("Heel", bm, rubber, smooth=False)
    xk.bevel(heel, 0.0015, 2)
    objs.append(heel)
    # the sole on top of the heel was lifted with the upper; drop the floor contact of the forefoot sole to 0
    # (heel_lift is ~0 at the forefoot so the tread already rests on Z=0)

    # ---- back seam bead
    pts = []
    for i in range(14):
        z = 0.03 + (Z_TOP - 0.06) * i / 13
        xb = min(p.x for p in ring_pts(z, 64, side))
        pts.append(Vector((xb - 0.0006, 0, z + heel_lift(xb))))
    objs.append(xk.tube("Back seam", pts, 0.0016, leather, res=4, bevel_res=2))

    # ---- strap with buckle around the lower shaft
    zc = 0.205
    sw = 0.028
    srings = []
    for dz, off in ((-sw / 2, 0.0028), (-sw / 2 + 0.002, 0.0042), (sw / 2 - 0.002, 0.0042), (sw / 2, 0.0028)):
        srings.append([Vector((q.x, q.y, zc + dz + heel_lift(q.x))) for q in ring_pts(zc + dz, N, side, shrink=-off)])
    srings.append([Vector((q.x, q.y, zc + sw / 2 + heel_lift(q.x))) for q in ring_pts(zc + sw / 2, N, side, shrink=-0.0002)])
    srings.insert(0, [Vector((q.x, q.y, zc - sw / 2 + heel_lift(q.x))) for q in ring_pts(zc - sw / 2, N, side, shrink=-0.0002)])
    # loft open ring strip (closed loop around shaft)
    bm = bmesh.new()
    V = [[bm.verts.new(p) for p in r] for r in srings]
    for i in range(len(V) - 1):
        for j in range(N):
            bm.faces.new((V[i][j], V[i][(j + 1) % N], V[i + 1][(j + 1) % N], V[i + 1][j]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    strap = xk.from_bmesh("Strap", bm, leather)
    objs.append(strap)
    # buckle on the outer side (y = -side direction faces out for the right boot)
    outer = -side
    ring = ring_pts(zc, 128, side, shrink=-0.0045)
    cand = [p for p in ring if p.y * outer > 0]
    bp = max(cand, key=lambda p: p.y * outer - abs(p.x - 0.02) * 0.6)
    bz = zc + heel_lift(bp.x)
    # buckle frame: rounded square of 4.4 x 4.0 cm, 4 mm bar
    bw, bh, br = 0.022, 0.020, 0.0026
    frame = []
    for k in range(48):
        t = 2 * math.pi * k / 48
        ct, st_ = math.cos(t), math.sin(t)
        fx = bw * math.copysign(abs(ct) ** 0.35, ct); fz = bh * math.copysign(abs(st_) ** 0.35, st_)
        frame.append(Vector((bp.x + fx, bp.y + outer * (0.0035 + 0.0012 * abs(fx) / bw), bz + fz)))
    buck = xk.tube("Buckle frame", frame, br, brass, closed=True, res=2, bevel_res=3)
    objs.append(buck)
    # centre bar + prong
    bar = xk.tube("Buckle bar", [Vector((bp.x - 0.002, bp.y + outer * 0.0045, bz - bh)), Vector((bp.x - 0.002, bp.y + outer * 0.0050, bz)),
                                 Vector((bp.x - 0.002, bp.y + outer * 0.0045, bz + bh))], 0.0017, brass, res=4, bevel_res=2)
    prong = xk.tube("Buckle prong", [Vector((bp.x - 0.002, bp.y + outer * 0.0062, bz)), Vector((bp.x + 0.010, bp.y + outer * 0.0070, bz)),
                                     Vector((bp.x + 0.0215, bp.y + outer * 0.0062, bz))], 0.0011, brass, res=4, bevel_res=2)
    objs += [bar, prong]
    # strap tail: passes through the buckle and ends in a pointed tip held by a keeper
    tail_pts, tdir = [], []
    for k in range(9):
        x = bp.x - 0.004 + 0.007 * k
        q = min(ring_pts(zc, 256, side, shrink=-0.0072), key=lambda p: (p.x - x) ** 2 + 10 * (p.y * outer < 0))
        tail_pts.append(Vector((q.x, q.y, zc + heel_lift(q.x))))
    bm = bmesh.new()
    rows = []
    L = len(tail_pts)
    for i, c in enumerate(tail_pts):
        t = (tail_pts[min(i + 1, L - 1)] - tail_pts[max(i - 1, 0)]).normalized()
        nrm = t.cross(Vector((0, 0, 1))).normalized() * outer * (1 if t.x > 0 else -1)
        hw = 0.0118 * (1 if i < L - 2 else (0.55 if i == L - 2 else 0.08))
        hz = Vector((0, 0, hw)); ht = nrm * 0.0013
        rows.append([bm.verts.new(c + a) for a in (-hz - ht, hz - ht, hz + ht, -hz + ht)])
    for r0, r1 in zip(rows, rows[1:]):
        for j in range(4): bm.faces.new((r0[j], r0[(j + 1) % 4], r1[(j + 1) % 4], r1[j]))
    bm.faces.new(rows[0][::-1]); bm.faces.new(rows[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    objs.append(xk.from_bmesh("Strap tail", bm, leather))
    # keeper loop just past the buckle
    kq = tail_pts[4]
    kring = []
    for k in range(24):
        t = 2 * math.pi * k / 24
        kring.append(Vector((kq.x + 0.0042 * math.cos(t) * 0.25, kq.y + outer * (0.0005 + 0.0042 * max(0, math.cos(t))) , kq.z + 0.0150 * math.sin(t))))
    # keeper as a thin flat band: model as tube of small radius around the strap
    keeper = xk.tube("Keeper", [Vector((kq.x, kq.y + outer * 0.0028, kq.z + 0.0150)), Vector((kq.x, kq.y + outer * 0.0050, kq.z)),
                                Vector((kq.x, kq.y + outer * 0.0028, kq.z - 0.0150))], 0.0016, leather, res=6, bevel_res=2)
    keeper.scale = (2.2, 1, 1)
    keeper.location = (kq.x * (1 - 2.2), 0, 0)
    objs.append(keeper)

    # ---- fur cuff: rolled faux fur over the top edge, ~9.5 cm deep, 2.4 cm proud
    NF, NP = 128, 36
    zc0, zc1 = Z_TOP - 0.075, Z_TOP + 0.022
    prof = []   # (outward offset, z) around a closed rounded profile, going up outside, over, down inside
    for i in range(NP):
        t = i / (NP - 1)
        if t < 0.55:          # outside face: tucked lower edge rolling out to a full bulge
            s = t / 0.55
            z = zc0 + (zc1 - 0.012 - zc0) * s
            off = 0.0012 + 0.0218 * math.sin(math.pi / 2 * min(1.0, s / 0.22)) ** 0.8
        elif t < 0.88:        # rolled over the top edge
            s = (t - 0.55) / 0.33
            a = math.pi * s
            off = 0.0085 + 0.0145 * math.cos(a)
            z = zc1 - 0.012 + 0.012 * math.sin(a)
        else:                 # down the inside of the opening
            s = (t - 0.88) / 0.12
            off = -0.006 - 0.002 * s
            z = zc1 - 0.012 - 0.024 * s
        prof.append((off, z))
    rng = np.random.default_rng(11 if side > 0 else 12)
    def blur(a, k, ax):
        return np.apply_along_axis(lambda c: np.convolve(np.r_[c[-k:], c, c[:k]], np.ones(k) / k, 'same')[k:-k], ax, a)
    tuft = blur(blur(rng.normal(0, 1, (NP, NF)), 3, 1), 2, 0); tuft /= tuft.std()
    clump = blur(blur(rng.normal(0, 1, (NP, NF)), 9, 1), 5, 0); clump /= clump.std()
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    base = [ring_pts(min(z, Z_TOP), NF, side) for (_, z) in prof]
    rowsv = []
    for i, ((off, z), br_) in enumerate(zip(prof, base)):
        c = sum((p for p in br_), Vector()) / NF
        row = []
        for j, p in enumerate(br_):
            d = Vector((p.x - c.x, p.y - c.y, 0)).normalized()
            th = 2 * math.pi * j / NF
            # tufted, slightly irregular fur surface
            n_ = 0.0016 * tuft[i, j] + 0.0022 * clump[i, j] + 0.0006 * rng.normal()
            o = off + n_ * (1 if 0.1 < i / NP < 0.9 else 0.3)
            q = Vector((p.x, p.y, z)) + d * o
            q.z += heel_lift(q.x)
            row.append(bm.verts.new(q))
        rowsv.append(row)
    for i in range(NP - 1):
        for j in range(NF):
            f = bm.faces.new((rowsv[i][j], rowsv[i][(j + 1) % NF], rowsv[i + 1][(j + 1) % NF], rowsv[i + 1][j]))
            for l, (uu, vv) in zip(f.loops, ((j, i), (j + 1, i), (j + 1, i + 1), (j, i + 1))):
                l[uvl].uv = (uu / NF * 4, vv / NP)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    cuff = xk.from_bmesh("Fur cuff", bm, fur)
    xk.subsurf(cuff, 1)
    objs.append(cuff)
    xk.subsurf(up, 1)
    return objs


def build():
    leather = xk.image_mat("Black leather", leather_tex(), rough=0.36, coat=0.3)
    lining = xk.mat("Lining", (0.03, 0.025, 0.025), rough=0.8)
    rubber = xk.mat("Rubber sole", (0.020, 0.018, 0.017), rough=0.75)
    fur = xk.image_mat("Faux fur", fur_tex(), rough=0.95)
    b = fur.node_tree.nodes.get("Principled BSDF")
    b.inputs["Sheen Weight"].default_value = 1.0; b.inputs["Sheen Roughness"].default_value = 0.4
    brass = xk.mat("Buckle brass", (0.86, 0.66, 0.30), rough=0.22, metal=1.0)
    thread = xk.mat("Welt thread", (0.05, 0.045, 0.04), rough=0.8)
    mats = (leather, lining, rubber, fur, brass, thread)
    GAP = 0.14
    for side, y, yaw in ((1, -GAP, -6), (-1, GAP, 4)):   # right boot (buckle on -y side) in front, left boot behind
        objs = build_boot(side, mats)
        root = xk.link(__import__("bpy").data.objects.new("Boot R" if side > 0 else "Boot L", None))
        for o in objs:
            o.parent = root
        root.location = (-0.085 + (0.02 if side > 0 else -0.02), y, 0)
        root.rotation_euler = (0, 0, math.radians(yaw))
