"""Wrought-iron fireplace tool set: stand + poker, shovel, brush and tongs (5-piece set).
Reference: typical forged-iron 5-piece sets ~31-32 in (0.79-0.81 m) tall, ~10 in round base,
tools ~27-28 in long with ring handles and twisted square-bar shafts, hung from an upturned-hook crossbar."""
import math, random, bmesh
import bpy
import xk
from mathutils import Vector, Matrix

META = dict(name="Wrought-Iron Fireplace Tool Set", category="Fireplace & Hearth",
            real_size="Stand 810 mm tall, 260 mm round base; tools ~690 mm long; 16 mm twisted square post",
            description="Hand-forged black iron hearth set: twisted square-bar stand on a stepped round base with a carry ring and four upturned hooks, holding a poker with side spur, a dished shovel, a tampico hearth brush with iron ferrule and scissor tongs with claw jaws — every tool hung by its forged ring handle.",
            reference="Common 5-piece forged-iron fireplace tool sets (e.g. ~32 in English-country style sets): poker, shovel, brush, tongs, stand")

def iron():
    return xk.mat("Forged iron", (0.025, 0.025, 0.025), rough=0.58, metal=0.6)

def twisted_bar(name, p0, p1, side, turns, m, chamfer=0.22, steps_per_turn=24, twist_range=(0.0, 1.0)):
    """Square bar with chamfered corners between p0 and p1, twisted `turns` times over twist_range (fractions)."""
    p0 = Vector(p0); p1 = Vector(p1)
    d = (p1 - p0); Ln = d.length; d.normalize()
    a = Vector((1, 0, 0)) if abs(d.x) < 0.9 else Vector((0, 1, 0))
    u = (a - d * a.dot(d)).normalized(); w = d.cross(u)
    h = side / 2; c = side * chamfer
    sec = [(h, h - c), (h - c, h), (-h + c, h), (-h, h - c), (-h, -h + c), (-h + c, -h), (h - c, -h), (h, -h + c)]
    n = max(4, int(turns * steps_per_turn) + 8)
    bm = bmesh.new(); rings = []
    t0, t1 = twist_range
    for i in range(n + 1):
        t = i / n
        tt = min(1, max(0, (t - t0) / max(1e-6, t1 - t0)))
        ang = turns * 2 * math.pi * tt
        ca, sa = math.cos(ang), math.sin(ang)
        p = p0 + d * Ln * t
        ring = []
        for (x, y) in sec:
            xr, yr = x * ca - y * sa, x * sa + y * ca
            ring.append(bm.verts.new(p + u * xr + w * yr))
        rings.append(ring)
    k = len(sec)
    for r0, r1 in zip(rings, rings[1:]):
        for j in range(k):
            bm.faces.new((r0[j], r0[(j + 1) % k], r1[(j + 1) % k], r1[j]))
    bm.faces.new(list(reversed(rings[0]))); bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m)

def ring(name, center, normal, R, r, m):
    o = xk.prim("torus", name, m, loc=center, major_radius=R, minor_radius=r, major_segments=40, minor_segments=12)
    o.rotation_euler = Vector(normal).to_track_quat('Z', 'Y').to_euler()
    return o

def build():
    m = iron()
    m_brist = xk.mat("Tampico bristle", (0.045, 0.035, 0.025), rough=0.85)
    m_rivet = xk.mat("Iron rivet head", (0.05, 0.048, 0.045), rough=0.35, metal=0.9)
    # ------------------------------------------------ base: stepped round plate with rolled edge + central boss
    BR = 0.13
    base = xk.lathe("Base", [(0, 0), (BR - 0.004, 0), (BR, 0.003), (BR, 0.008), (BR - 0.004, 0.011),
                             (BR - 0.03, 0.013), (BR - 0.034, 0.018), (0.06, 0.020), (0.035, 0.022),
                             (0.03, 0.028), (0.016, 0.040), (0, 0.040)], m, segments=72)
    # three low bun feet are hidden under the rim; the plate itself sits on the hearth
    # ------------------------------------------------ post (twisted 16 mm square bar)
    ZT = 0.715
    twisted_bar("Post", (0, 0, 0.036), (0, 0, ZT + 0.02), 0.016, 3.0, m, twist_range=(0.08, 0.92))
    # collar where crossbar meets post
    xk.lathe("Collar", [(0, ZT - 0.012), (0.014, ZT - 0.012), (0.016, ZT - 0.006), (0.016, ZT + 0.008), (0.012, ZT + 0.012), (0, ZT + 0.012)], m, segments=32)
    # finial + carry ring on top
    xk.lathe("Finial", [(0, ZT + 0.018), (0.011, ZT + 0.018), (0.013, ZT + 0.026), (0.008, ZT + 0.034), (0.006, ZT + 0.040), (0, ZT + 0.040)], m, segments=32)
    ring("CarryRing", (0, 0, ZT + 0.040 + 0.034), (0, 1, 0), 0.032, 0.0055, m)
    # ------------------------------------------------ four arms (12 x 6 mm flat bar) with upturned scroll hooks
    HR = 0.105   # radius where tool rings hang
    arms = []
    for k in range(4):
        a = k * math.pi / 2 + math.pi / 4
        dv = Vector((math.cos(a), math.sin(a), 0))
        pts = [dv * 0.012 + Vector((0, 0, ZT)), dv * 0.06 + Vector((0, 0, ZT - 0.001)), dv * 0.115 + Vector((0, 0, ZT)),
               dv * 0.128 + Vector((0, 0, ZT + 0.008)), dv * 0.131 + Vector((0, 0, ZT + 0.022)), dv * 0.126 + Vector((0, 0, ZT + 0.03))]
        xk.tube(f"Arm{k}", [tuple(p) for p in pts], 0.0042, m, res=8, bevel_res=2)
        xk.prim("uv_sphere", f"ArmKnob{k}", m, loc=tuple(pts[-1]), radius=0.0055, segments=12, ring_count=8)
        arms.append((a, dv))
    rng = random.Random(3)
    # helper: ring handle hung on hook (ring plane perpendicular to the arm), returns (shaft top point, radial dv, tangent tv)
    RR, rr = 0.024, 0.0045
    def hang(k):
        a, dv = arms[k]
        tv = Vector((-dv.y, dv.x, 0))
        arm_top = ZT + 0.0042
        c = dv * HR + Vector((0, 0, arm_top - RR + rr))
        o = ring(f"Handle{k}", tuple(c), tuple(dv), RR, rr, m)
        return c - Vector((0, 0, RR)), dv, tv
    def shaft(name, top, bot_z, dv):
        # round neck under the ring, twisted square mid-section, round lower section
        p = Vector(top)
        z1 = p.z - 0.03; z2 = bot_z + 0.16
        xk.prim("cylinder", name + "_neck", m, loc=(p.x, p.y, (p.z + 0.002 + z1) / 2), radius=0.0055, depth=p.z + 0.002 - z1, vertices=16)
        xk.lathe(name + "_bossT", [(0, z1 - 0.004), (0.0075, z1 - 0.004), (0.0085, z1), (0.0075, z1 + 0.004), (0, z1 + 0.004)], m, segments=20).location = (p.x, p.y, 0)
        twisted_bar(name + "_twist", (p.x, p.y, z2), (p.x, p.y, z1), 0.0105, 4.0, m, twist_range=(0.05, 0.95))
        xk.lathe(name + "_bossB", [(0, z2 - 0.004), (0.0075, z2 - 0.004), (0.0085, z2), (0.0075, z2 + 0.004), (0, z2 + 0.004)], m, segments=20).location = (p.x, p.y, 0)
        xk.prim("cylinder", name + "_low", m, loc=(p.x, p.y, (z2 + bot_z) / 2), radius=0.0055, depth=z2 - bot_z, vertices=16)

    # ------------------------------------------------ POKER (arm 0): point + curved side spur
    top, dv, tv = hang(0)
    zb = 0.09
    shaft("Poker", top, zb, dv)
    pk = top.copy(); pk.z = 0
    xk.lathe("Poker_tip", [(0, zb + 0.002), (0.0055, zb + 0.002), (0.0058, zb - 0.01), (0.0035, zb - 0.035), (0.0008, zb - 0.052), (0, zb - 0.053)], m, segments=16).location = pk
    sp = [pk + Vector((0, 0, zb - 0.002)) - dv * 0.0, pk + Vector((0, 0, zb - 0.010)) + dv * 0.018, pk + Vector((0, 0, zb - 0.006)) + dv * 0.034, pk + Vector((0, 0, zb + 0.008)) + dv * 0.044]
    xk.tube("Poker_spur", [tuple(p) for p in sp], 0.0042, m, res=10, bevel_res=2)
    xk.prim("cone", "Poker_spurtip", m, loc=tuple(sp[-1] + Vector((0.0, 0, 0.006)) + dv * 0.002), radius1=0.0042, radius2=0.0005, depth=0.014, vertices=12)

    # ------------------------------------------------ SHOVEL (arm 1): dished blade, 125 x 150 mm, 1.6 mm sheet
    top, dv, tv = hang(1)
    zb = 0.215
    shaft("Shovel", top, zb, dv)
    sx = top.copy(); sx.z = 0
    W, Lb, t = 0.125, 0.150, 0.0016
    bm = bmesh.new()
    # blade in local (u=tangent, v=down, n=radial outward): pan with sides; built as a solidified sheet
    nu, nv = 14, 14
    def P(i, j):
        u = -W / 2 + W * i / nu; v = Lb * j / nv
        # front edge slightly rounded, sides turned up (toward +n), back wall turned up
        side = max(0.0, (abs(u) - (W / 2 - 0.016)) / 0.016)
        back = max(0.0, (0.022 - v) / 0.022)
        hside = 0.016 * (1 - 0.8 * v / Lb)
        n = side ** 1.6 * hside + back ** 1.6 * 0.026 + 0.002 * (1 - (2 * u / W) ** 2)
        uu = u * (1 - 0.06 * v / Lb)
        vv = v - 0.004 * (2 * u / W) ** 4 * (j == nv)
        return Vector((uu, vv, n))
    vs = [[bm.verts.new(P(i, j)) for j in range(nv + 1)] for i in range(nu + 1)]
    for i in range(nu):
        for j in range(nv):
            bm.faces.new((vs[i][j], vs[i + 1][j], vs[i + 1][j + 1], vs[i][j + 1]))
    bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=t)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    blade = xk.from_bmesh("Shovel_blade", bm, m)
    # place: u -> tv, v -> -Z, n -> +dv ; blade hangs just in front of the shaft, opening outward
    origin = sx + Vector((0, 0, zb - 0.025)) + dv * 0.004
    M = Matrix((-tv, Vector((0, 0, -1)), dv)).transposed().to_4x4(); M.translation = origin
    blade.matrix_world = M
    # neck: shaft bends forward and is riveted to the back wall
    nk = [sx + Vector((0, 0, zb + 0.002)), sx + Vector((0, 0, zb - 0.012)) + dv * 0.006, sx + Vector((0, 0, zb - 0.03)) + dv * 0.016]
    xk.tube("Shovel_neck", [tuple(p) for p in nk], 0.0052, m, res=8, bevel_res=2)
    xk.prim("cylinder", "Shovel_strap", m, loc=tuple(sx + Vector((0, 0, zb - 0.048)) + dv * 0.0075), rot=(0, 0, 0), radius=0.008, depth=0.04, vertices=6).scale = (1, 0.45, 1)
    for zz in (zb - 0.038, zb - 0.06):
        r_ = xk.prim("uv_sphere", "Shovel_rivet", m_rivet, loc=tuple(sx + Vector((0, 0, zz)) + dv * 0.012), radius=0.0032, segments=10, ring_count=6)

    # ------------------------------------------------ BRUSH (arm 2): iron ferrule cup + tampico bristle bundle
    top, dv, tv = hang(2)
    zb = 0.175
    shaft("Brush", top, zb, dv)
    bx = top.copy(); bx.z = 0
    fz = zb
    fer = xk.lathe("Brush_ferrule", [(0, fz + 0.012), (0.008, fz + 0.012), (0.012, fz + 0.004), (0.031, fz - 0.010), (0.033, fz - 0.016),
                                     (0.033, fz - 0.040), (0.0345, fz - 0.042), (0.0345, fz - 0.046), (0.03, fz - 0.046), (0, fz - 0.046)], m, segments=48)
    fer.location = bx
    for k in range(6):  # crimp band dimples / nail heads
        aa = k * math.pi / 3
        xk.prim("uv_sphere", "Brush_nail", m_rivet, loc=tuple(bx + Vector((0.0335 * math.cos(aa), 0.0335 * math.sin(aa), fz - 0.028))), radius=0.0022, segments=8, ring_count=6)
    bm = bmesh.new()
    br = random.Random(9)
    z_top = fz - 0.044; blen = 0.105
    for s in range(1300):
        r = 0.031 * math.sqrt(br.random()); a = br.uniform(0, 2 * math.pi)
        p0 = Vector((r * math.cos(a), r * math.sin(a), z_top))
        spread = 1.0 + 0.28 * (r / 0.031) ** 1.5 + br.uniform(-0.03, 0.06)
        L_ = blen * br.uniform(0.92, 1.03)
        p1 = Vector((p0.x * spread + br.uniform(-0.002, 0.002), p0.y * spread + br.uniform(-0.002, 0.002), z_top - L_))
        d = (p1 - p0).normalized(); q = d.cross(Vector((1, 0, 0))).normalized(); q2 = d.cross(q)
        w = 0.0011
        base_ = [bm.verts.new(p0 + (q * math.cos(k * 2.094) + q2 * math.sin(k * 2.094)) * w) for k in range(3)]
        tip_ = [bm.verts.new(p1 + (q * math.cos(k * 2.094) + q2 * math.sin(k * 2.094)) * w * 0.7) for k in range(3)]
        for k in range(3):
            bm.faces.new((base_[k], base_[(k + 1) % 3], tip_[(k + 1) % 3], tip_[k]))
        bm.faces.new(tip_[::-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    brist = xk.from_bmesh("Brush_bristles", bm, m_brist, smooth=False)
    brist.location = bx

    # ------------------------------------------------ TONGS (arm 3): scissor tongs, pivot rivet, claw jaws, finger ring
    top, dv, tv = hang(3)
    zb = 0.26
    shaft("Tongs", top, zb, dv)
    tx = top.copy(); tx.z = 0
    piv = tx + Vector((0, 0, 0.20)) + tv * 0.0
    # arm A: main shaft continues down from zb to pivot, then swings to -tv to its jaw
    A = [tx + Vector((0, 0, zb + 0.002)), tx + Vector((0, 0, 0.205)), tx + Vector((0, 0, 0.13)) - tv * 0.016, tx + Vector((0, 0, 0.078)) - tv * 0.030]
    xk.tube("Tongs_armA", [tuple(p) for p in A], 0.0050, m, res=10, bevel_res=2)
    # arm B: short lever with finger ring above pivot, crossing to +tv below (sits in front, +dv offset)
    off = dv * 0.0105
    B = [tx + off + Vector((0, 0, 0.37)) + tv * 0.018, tx + off + Vector((0, 0, 0.30)) + tv * 0.010, tx + off + Vector((0, 0, 0.20)),
         tx + off + Vector((0, 0, 0.13)) + tv * 0.016, tx + off + Vector((0, 0, 0.078)) + tv * 0.030]
    xk.tube("Tongs_armB", [tuple(p) for p in B], 0.0048, m, res=10, bevel_res=2)
    ring("Tongs_fingerRing", tuple(B[0] + Vector((0, 0, 0.019))), tuple(dv), 0.017, 0.0042, m)
    # pivot rivet through both arms
    xk.prim("cylinder", "Tongs_pivot", m_rivet, loc=tuple(piv + dv * 0.005), rot=(0, 0, 0), radius=0.0058, depth=0.024, vertices=16).rotation_euler = dv.to_track_quat('Z', 'Y').to_euler()
    for sgn in (-1, 1):
        xk.prim("uv_sphere", "Tongs_rivethead", m_rivet, loc=tuple(piv + dv * (0.005 + sgn * 0.012)), radius=0.0068, segments=12, ring_count=8).scale = (1, 1, 1)
    # jaws: curved cup-shaped claws facing each other (formed from 3 mm plate)
    for nm, side_pt, sgn in (("A", A[-1], -1), ("B", B[-1], 1)):
        bm = bmesh.new()
        nu_, nv_ = 10, 8
        grid = []
        for i in range(nu_ + 1):
            row = []
            for j in range(nv_ + 1):
                uu = (i / nu_ - 0.5) * 0.045          # across (radial)
                vv = j / nv_ * 0.055                  # down
                cup = 0.010 * (1 - (2 * i / nu_ - 1) ** 2) + 0.012 * (j / nv_) ** 2
                row.append(bm.verts.new((uu, -vv, cup)))
            grid.append(row)
        for i in range(nu_):
            for j in range(nv_):
                bm.faces.new((grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]))
        bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=0.003)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        jaw = xk.from_bmesh("Tongs_jaw" + nm, bm, m)
        nvec = tv * (-sgn)   # cup opens toward the other jaw
        Mj = Matrix((dv * sgn, Vector((0, 0, 1)), nvec)).transposed().to_4x4()
        Mj.translation = side_pt + (dv * 0.005 if nm == "B" else Vector()) + Vector((0, 0, 0.004))
        jaw.matrix_world = Mj
