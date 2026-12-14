"""Saint Nicholas carved and painted wooden figurine.
Reference: European (German/Dutch/Polish) carved St Nicholas figures, ~18 cm: long white alb, red cope open at
the front with gold orphrey borders and a round gold morse (clasp), pointed red mitre with gold bands, cross and
two lappets at the back, gold crozier with a spiral crook, long white beard, white gloves and a burlap gift sack."""
import math, bmesh, bpy
import numpy as np
import xk
from mathutils import Vector

META = dict(name="Saint Nicholas Figurine", category="Figurines",
            real_size="approx. 20 cm to mitre tip, 20.8 cm to crozier top, 8.2 cm base diameter",
            description="Carved, painted wooden bishop St Nicholas: white alb, red cope with gold orphrey borders and "
                        "morse clasp, red mitre with gold circulus, cross and hanging lappets, gilded spiral crozier, "
                        "long white beard and a tied burlap gift sack on a turned wooden base.",
            reference="Traditional carved St Nicholas bishop figurines (mitre, crozier, cope), 18-20 cm class")

def burlap_tex(n=256, seed=2):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n]
    wx = 0.5 + 0.5 * np.sin(xx * 2 * math.pi / 6); wy = 0.5 + 0.5 * np.sin(yy * 2 * math.pi / 6)
    checker = ((xx // 6 + yy // 6) % 2).astype(float)
    t = np.where(checker > 0, wx, wy) * 0.6 + 0.4 * rng.random((n, n))
    base = np.array([0.42, 0.30, 0.17]); dark = np.array([0.22, 0.15, 0.08])
    img = np.zeros((n, n, 4), np.float32)
    for c in range(3): img[..., c] = dark[c] + (base[c] - dark[c]) * t
    img[..., 3] = 1
    return img

def sector_lathe(name, prof, gaps, m, seg=64, thick=0.0014):
    """open surface of revolution leaving a front opening; gaps[i] = half-angle of opening at profile row i."""
    bm = bmesh.new(); rows = []
    for (r, z), g in zip(prof, gaps):
        a0 = -math.pi / 2 + g; a1 = -math.pi / 2 + 2 * math.pi - g
        rows.append([bm.verts.new((r * math.cos(a0 + (a1 - a0) * i / seg), r * math.sin(a0 + (a1 - a0) * i / seg), z)) for i in range(seg + 1)])
    for r0, r1 in zip(rows, rows[1:]):
        for i in range(seg): bm.faces.new((r0[i], r0[i + 1], r1[i + 1], r1[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    coords = [[Vector(v.co) for v in r] for r in rows]
    o = xk.from_bmesh(name, bm, m)
    for f in o.data.polygons: pass
    md = o.modifiers.new("Solid", 'SOLIDIFY'); md.thickness = thick; md.offset = 1.0
    xk.apply_mods(o)
    return o, coords

def build():
    wood = xk.mat("Base wood", (0.42, 0.26, 0.14), rough=0.5, coat=0.2)
    alb = xk.mat("Alb white", (0.88, 0.87, 0.83), rough=0.5)
    red = xk.mat("Cope red", (0.30, 0.010, 0.016), rough=0.42, coat=0.15)
    gold = xk.mat("Gold paint", (0.86, 0.63, 0.24), rough=0.3, metal=0.9)
    skin = xk.mat("Skin paint", (0.87, 0.64, 0.52), rough=0.5)
    cheek = xk.mat("Cheek paint", (0.85, 0.42, 0.37), rough=0.5)
    black = xk.mat("Eye black", (0.02, 0.02, 0.025), rough=0.3)
    beardm = xk.mat("Beard white", (0.92, 0.92, 0.90), rough=0.85, sheen=0.5)
    glove = xk.mat("Glove white", (0.90, 0.89, 0.86), rough=0.6)
    sackm = xk.image_mat("Sack burlap", burlap_tex(), rough=0.95)
    cord = xk.mat("Cord jute", (0.55, 0.42, 0.24), rough=0.9)
    shoe = xk.mat("Shoe red", (0.25, 0.01, 0.012), rough=0.4, coat=0.2)

    xk.lathe("Base", [(0, 0), (0.040, 0), (0.0408, 0.002), (0.040, 0.007), (0.037, 0.0095), (0.035, 0.0105), (0, 0.0105)], wood, segments=64)
    B = 0.0105
    for sx in (-1, 1):
        t = xk.prim("uv_sphere", "Shoe", shoe, loc=(0.009 * sx, -0.021, B + 0.004), radius=0.0075, segments=20, ring_count=10)
        t.scale = (0.85, 1.4, 0.55)

    # ---------------- alb (long white undergarment) = carved body
    ap = [(0, B + 0.002), (0.0300, B + 0.002), (0.0296, B + 0.020), (0.0270, B + 0.050), (0.0236, B + 0.085),
          (0.0222, B + 0.105), (0.0215, B + 0.118), (0.0185, B + 0.127), (0.0110, B + 0.132), (0, B + 0.133)]
    a = xk.lathe("Alb (body)", ap, alb, segments=64); a.scale.y = 0.86
    # carved vertical folds on the alb front
    for v in a.data.vertices:
        ang = math.atan2(v.co.y, v.co.x)
        if v.co.z < B + 0.09 and math.hypot(v.co.x, v.co.y) > 0.005:
            k = 1 + 0.025 * math.cos(ang * 14) * (1 - (v.co.z - B) / 0.09)
            v.co.x *= k; v.co.y *= k

    # ---------------- cope: shorter red cloak, open at front, over shoulders
    cp = [(0.0312, B + 0.012), (0.0296, B + 0.040), (0.0262, B + 0.075), (0.0244, B + 0.098), (0.0236, B + 0.112),
          (0.0218, B + 0.122), (0.0180, B + 0.1285), (0.0125, B + 0.1325)]
    gaps = [0.52, 0.46, 0.36, 0.26, 0.18, 0.14, 0.16, 0.30]
    cope, rows = sector_lathe("Cope", cp, gaps, red, seg=72, thick=0.0016)
    cope.scale.y = 0.87
    # gold orphrey borders down both front edges + hem
    for side in (0, -1):
        pts = [tuple(r[side] * Vector((1, 0.87, 1)) + Vector((0, -0.0004, 0))) for r in rows]
        e = xk.tube("Orphrey", pts, 0.0019, gold, res=6, bevel_res=2); e.scale.y = 1.0
    hem = [tuple(v * Vector((1, 0.87, 1))) for v in rows[0][::4]] + [tuple(rows[0][-1] * Vector((1, 0.87, 1)))]
    xk.tube("Cope hem band", hem, 0.0013, gold, res=4, bevel_res=2)
    # morse (round clasp) at the chest
    mz = B + 0.114
    mo = xk.lathe("Morse clasp", [(0, 0), (0.0055, 0), (0.0058, 0.0008), (0.0048, 0.0020), (0.0020, 0.0026), (0, 0.0027)], gold, segments=32)
    mo.rotation_euler = (math.pi / 2, 0, 0); mo.location = (0, -0.0205, mz)
    xk.prim("uv_sphere", "Morse jewel", red, loc=(0, -0.0233, mz), radius=0.0018, segments=14, ring_count=8).scale = (1, 0.5, 1)
    # stole ends visible under the open cope
    for sx in (-1, 1):
        s = xk.prim("cube", "Stole end", gold, loc=(0.0065 * sx, -0.0225, B + 0.050), scale=(0.0032, 0.0010, 0.022))
        s.rotation_euler = (-0.08, 0, 0); xk.bevel(s, 0.0005, 2)

    # ---------------- head + beard
    hz = B + 0.146
    xk.prim("uv_sphere", "Head", skin, loc=(0, 0, hz), radius=0.0145, segments=40, ring_count=24)
    xk.prim("uv_sphere", "Nose", skin, loc=(0, -0.0145, hz - 0.001), radius=0.0033, segments=14, ring_count=8)
    for sx in (-1, 1):
        e = xk.prim("uv_sphere", "Eye", black, loc=(0.0050 * sx, -0.0133, hz + 0.0032), radius=0.0012, segments=10, ring_count=6)
        e.scale = (1.2, 0.5, 0.75)
        b = xk.prim("uv_sphere", "Eyebrow", beardm, loc=(0.0055 * sx, -0.0128, hz + 0.0060), radius=0.0023, segments=12, ring_count=6)
        b.scale = (1.5, 0.6, 0.5); b.rotation_euler = (0, -0.2 * sx, 0)
        c = xk.prim("uv_sphere", "Cheek", cheek, loc=(0.0082 * sx, -0.0114, hz - 0.0008), radius=0.0028, segments=12, ring_count=6)
        c.scale = (1, 0.35, 0.8); c.rotation_euler = (0, 0, 0.7 * sx)
        m = xk.prim("uv_sphere", "Moustache", beardm, loc=(0.0042 * sx, -0.0145, hz - 0.0050), radius=0.0038, segments=14, ring_count=8)
        m.scale = (1.5, 0.6, 0.6); m.rotation_euler = (0, 0.35 * sx, 0)
        hs = xk.prim("uv_sphere", "Side hair", beardm, loc=(0.0128 * sx, 0.002, hz - 0.002), radius=0.0050, segments=14, ring_count=8)
        hs.scale = (0.6, 1.0, 1.2)
    bm = bmesh.new(); prev = None; rows_n = 12
    for i in range(rows_n + 1):
        t = i / rows_n
        z = hz - 0.004 - t * 0.050
        w = 0.0120 * (1 - t ** 2.5 * 0.65)
        yb = -0.009 - 0.003 * math.sin(t * math.pi) - t * 0.0115
        ring = []
        for j in range(17):
            s = j / 16 * 2 - 1
            ridge = 0.0005 * math.cos(s * 8 * math.pi)
            ring.append(bm.verts.new((s * w, yb - (0.0050 * (1 - s * s) + ridge) * (1 - 0.4 * t), z)))
        row = ring + [bm.verts.new((s * w * 0.95, yb + 0.004, z)) for s in (1, -1)]
        if prev:
            for k in range(len(row)): bm.faces.new((prev[k], prev[(k + 1) % len(row)], row[(k + 1) % len(row)], row[k]))
        prev = row
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    xk.from_bmesh("Beard", bm, beardm)
    xk.prim("uv_sphere", "Beard tip", beardm, loc=(0, -0.0225, hz - 0.054), radius=0.0040, segments=16, ring_count=8).scale = (0.9, 0.5, 0.55)

    # ---------------- mitre: two pointed panels (front/back) lofted from an oval band, gold decoration
    mb = hz + 0.0075
    H = 0.036
    bm = bmesh.new(); prev = None; N = 48
    for i in range(21):
        t = i / 20
        rx = 0.0158 * (1 + 0.08 * math.sin(t * math.pi * 0.9)) * (1 - t ** 2.8)
        ry = 0.0135 * (1 - t) ** 1.1 + 0.0010
        if i == 20: rx = 0.0004
        row = []
        for j in range(N):
            a = 2 * math.pi * j / N
            # front/back peaks: the y-extremes rise to the point, sides are notched lower near the top
            dz = -0.012 * (abs(math.cos(a)) ** 1.5) * t ** 1.2
            row.append(bm.verts.new((rx * math.cos(a), ry * math.sin(a), mb + t * H + dz)))
        if prev:
            for j in range(N): bm.faces.new((prev[j], prev[(j + 1) % N], row[(j + 1) % N], row[j]))
        prev = row
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mitre = xk.from_bmesh("Mitre", bm, red)
    xk.solidify(mitre, 0.0012); xk.apply_mods(mitre)
    xk.lathe("Mitre circulus band", [(0.0156, mb - 0.0005), (0.0164, mb), (0.0164, mb + 0.0055), (0.0158, mb + 0.0062)], gold, segments=48, cap=False).scale.y = 0.0145 / 0.0156
    # vertical titulus band front & back
    for sy in (-1, 1):
        pts = []
        for i in range(0, 17):
            t = i / 20
            ry = 0.0135 * (1 - t) ** 1.1 + 0.0010
            pts.append((0, sy * (ry + 0.0006), mb + 0.006 + t * (H - 0.006)))
        bnd = xk.tube("Mitre titulus", pts, 0.0016, gold, res=4, bevel_res=2); bnd.scale.y = 0.5
    # gold cross on the front panel
    cz = mb + 0.0175; cy = -(0.0135 * (1 - 0.40) ** 1.1 + 0.0010) - 0.0012
    for sc in ((0.0016, 0.0008, 0.0062), (0.0048, 0.0008, 0.0016)):
        c = xk.prim("cube", "Mitre cross", gold, loc=(0, cy, cz + (0.001 if sc[0] > 0.004 else 0)), scale=sc)
        c.rotation_euler = (-0.30, 0, 0); xk.bevel(c, 0.0004, 2)
    # lappets (infulae) hanging at the back with gold fringe
    for sx in (-1, 1):
        lp = xk.prim("cube", "Lappet", red, loc=(0.0052 * sx, 0.0150, mb - 0.014), scale=(0.0028, 0.0008, 0.014))
        lp.rotation_euler = (-0.25, 0, 0.05 * sx); xk.bevel(lp, 0.0004, 2)
        fr = xk.prim("cube", "Lappet fringe", gold, loc=(0.0052 * sx, 0.0157 + 0.0035, mb - 0.0275), scale=(0.0030, 0.0010, 0.0014))
        fr.rotation_euler = (-0.25, 0, 0.05 * sx)

    # ---------------- arms: red cope sleeves, gold cuff bands, white gloves
    sh = B + 0.118
    rs = [(0.018, 0.0, sh), (0.027, -0.003, B + 0.104), (0.031, -0.008, B + 0.082), (0.0325, -0.009, B + 0.058)]   # down to sack
    ls = [(-0.018, 0.0, sh), (-0.027, -0.003, B + 0.105), (-0.030, -0.012, B + 0.098), (-0.0315, -0.020, B + 0.100)]  # crozier
    hR = Vector((0.0330, -0.0085, B + 0.0505)); hL = Vector((-0.0320, -0.0235, B + 0.100))
    for nm, sp, hand in (("R", rs, hR), ("L", ls, hL)):
        xk.tube(f"Sleeve {nm}", sp, 0.0062, red, res=8, bevel_res=4)
        d = (Vector(sp[-1]) - Vector(sp[-2])).normalized()
        cf = xk.lathe(f"Cuff band {nm}", [(0.0062, 0), (0.0068, 0.0004), (0.0068, 0.0028), (0.0062, 0.0032)], gold, segments=24, cap=False)
        cf.rotation_euler = d.to_track_quat('Z', 'Y').to_euler(); cf.location = Vector(sp[-1]) - d * 0.0026
        g = xk.prim("uv_sphere", f"Glove {nm}", glove, loc=hand, radius=0.0052, segments=16, ring_count=10); g.scale = (0.9, 1.0, 1.05)

    # ---------------- crozier: gilded shaft standing on the base, knop, spiral crook
    cx, cy0 = hL.x, hL.y
    top = B + 0.172
    xk.tube("Crozier shaft", [(cx, cy0, B + 0.0005 + i * (top - B) / 8) for i in range(9)], 0.0018, gold, res=4, bevel_res=2)
    xk.lathe("Crozier knop", [(0, 0), (0.0026, 0.0005), (0.0040, 0.004), (0.0026, 0.0078), (0.0020, 0.0085), (0, 0.0086)], gold, segments=24).location = (cx, cy0, top - 0.002)
    # crook: rises then curls outward (spiral in the XZ plane)
    base = Vector((cx, cy0, top + 0.006))
    pts = [base, base + Vector((0, 0, 0.008))]
    R0 = 0.0105
    c0 = base + Vector((-R0, 0, 0.008))
    for i in range(1, 15):
        th = i / 14 * math.pi * 1.75
        r = R0 * (1 - 0.40 * i / 14)
        pts.append(c0 + Vector((r * math.cos(th), 0, r * math.sin(th))))
    xk.tube("Crozier crook", pts, 0.0017, gold, res=10, bevel_res=3)
    xk.prim("uv_sphere", "Crook end knob", gold, loc=pts[-1], radius=0.0022, segments=12, ring_count=8)

    # ---------------- burlap gift sack on the base at his right side, hand gripping the tied neck
    sc = Vector((0.0305, -0.0080, B))
    sack = xk.prim("uv_sphere", "Gift sack", sackm, loc=(0, 0, 0), radius=0.0190, segments=40, ring_count=24)
    for v in sack.data.vertices:
        z = v.co.z
        if z < -0.012: v.co.z = -0.012 - (z + 0.012) * 0.25  # flattened bottom
        if z > 0.006:  # gather towards the neck
            k = 1 - 0.75 * min(1, (z - 0.006) / 0.013) ** 0.8
            v.co.x *= k; v.co.y *= k; v.co.z += (z - 0.006) * 0.4
        v.co.x += 0.0006 * math.sin(v.co.z * 900 + v.co.y * 500)
    sack.location = sc + Vector((0, 0, 0.0125)); sack.rotation_euler = (0, 0.12, 0.3)
    sack.scale = (1.0, 0.9, 1.05)
    neck_z = sc.z + 0.0125 + 0.022 * 1.05
    xk.prim("torus", "Sack tie cord", cord, loc=(sc.x + 0.003, sc.y, neck_z - 0.003), major_radius=0.0045, minor_radius=0.0010, major_segments=24, minor_segments=8)
    # gathered ruffle above the tie
    ru = xk.lathe("Sack ruffle", [(0.0035, 0), (0.0055, 0.004), (0.0068, 0.0075), (0.0060, 0.0080), (0.0042, 0.0045), (0.0025, 0.0005)], sackm, segments=24)
    for v in ru.data.vertices:
        an = math.atan2(v.co.y, v.co.x); k = 1 + 0.18 * math.cos(an * 9) * v.co.z / 0.008
        v.co.x *= k; v.co.y *= k
    ru.location = (sc.x + 0.003, sc.y, neck_z - 0.002)
