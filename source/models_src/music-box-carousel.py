"""Wind-up musical carousel: turned lacquered base (houses the cylinder movement) on four brass bun
feet, brass butterfly winding key on the side, rotating deck, octagonal centre column with gilt
rings, four carved horses on brass barley-twist poles (alternating up/down positions, facing the
direction of travel), red/white striped tent canopy with scalloped valance, gilt rope trim and finial."""
import math, bmesh, bpy
import numpy as np
from mathutils import Vector, Matrix, Euler
import xk

META = dict(name="Music Box Carousel", category="Music Boxes & Toys",
            real_size="190 mm tall, 132 mm canopy diameter, 124 mm base",
            description="Wind-up carousel music box with four prancing horses on brass barley-twist poles, a red and "
                        "ivory striped canopy with scalloped valance and a brass butterfly winding key.",
            reference="Tabletop wind-up musical carousels ~6.5-7.5 in tall (e.g. Kurt Adler 7\" wind-up musical carousel, "
                      "Northlight 6.5\" musical carousel); 18-note cylinder movement with side butterfly key")

DECK = 0.046
CEIL = 0.135


def striped_lathe(name, profile, mats, n_gores=16, seg_per=6, ripple=None):
    """Lathe whose faces alternate material per gore. profile: (r, z) list."""
    SEG = n_gores * seg_per
    bm = bmesh.new()
    rings = []
    for (r, z) in profile:
        if r <= 1e-7:
            rings.append([bm.verts.new((0, 0, z))])
            continue
        ring = []
        for i in range(SEG):
            a = 2 * math.pi * i / SEG
            rr = r * (ripple(a, z) if ripple else 1)
            ring.append(bm.verts.new((rr * math.cos(a), rr * math.sin(a), z)))
        rings.append(ring)
    for r0, r1 in zip(rings, rings[1:]):
        for i in range(SEG):
            g = (i // seg_per) % 2
            if len(r0) == 1: f = bm.faces.new((r0[0], r1[i], r1[(i + 1) % SEG]))
            elif len(r1) == 1: f = bm.faces.new((r0[i], r1[0], r0[(i + 1) % SEG]))
            else: f = bm.faces.new((r0[i], r0[(i + 1) % SEG], r1[(i + 1) % SEG], r1[i]))
            f.material_index = g; f.smooth = True
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, None)
    for m in mats: o.data.materials.append(m)
    return o


def barley_pole(name, x, y, z0, z1, r0, m):
    bm = bmesh.new()
    SEG = 16
    nz = int((z1 - z0) / 0.0015) + 1
    rings = []
    for k in range(nz + 1):
        z = z0 + (z1 - z0) * k / nz
        ring = []
        for i in range(SEG):
            a = 2 * math.pi * i / SEG
            r = r0 * (1 + 0.22 * math.cos(2 * a - (z - z0) * 2 * math.pi / 0.011))
            ring.append(bm.verts.new((x + r * math.cos(a), y + r * math.sin(a), z)))
        rings.append(ring)
    for r0_, r1_ in zip(rings, rings[1:]):
        for i in range(SEG):
            bm.faces.new((r0_[i], r0_[(i + 1) % SEG], r1_[(i + 1) % SEG], r1_[i]))
    bm.faces.new(list(reversed(rings[0]))); bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m)


def ell(name, m, loc, scale, rot=(0, 0, 0), seg=24, rings=14):
    o = xk.prim("uv_sphere", name, m, loc=loc, radius=1, segments=seg, ring_count=rings)
    o.scale = scale; o.rotation_euler = rot
    return o


def horse(paint, saddle_m, gold, dark):
    """Carousel horse in local space: +X forward, +Z up, pole through origin. ~52 mm nose to tail."""
    P = []
    P.append(ell("Horse body", paint, (0, 0, 0), (0.0165, 0.0072, 0.0085)))
    P.append(ell("Horse chest", paint, (0.010, 0, 0.001), (0.0075, 0.0068, 0.0080)))
    P.append(ell("Horse rump", paint, (-0.010, 0, 0.0005), (0.0075, 0.0072, 0.0082)))
    P.append(ell("Horse neck", paint, (0.0155, 0, 0.0115), (0.0055, 0.0048, 0.0115), rot=(0, math.radians(32), 0)))
    P.append(ell("Horse head", paint, (0.0245, 0, 0.0185), (0.0090, 0.0038, 0.0042), rot=(0, math.radians(38), 0)))
    P.append(ell("Horse jaw", paint, (0.0215, 0, 0.0195), (0.0045, 0.0042, 0.0040)))
    for s in (-1, 1):
        ear = xk.prim("cone", "Horse ear", paint, loc=(0.0190, s * 0.0020, 0.0275), radius1=0.0012, radius2=0.0002,
                      depth=0.005, vertices=10)
        ear.rotation_euler = (s * 0.25, math.radians(-15), 0); P.append(ear)
        P.append(ell("Horse eye", dark, (0.0225, s * 0.0034, 0.0222), (0.0008, 0.0006, 0.0008), seg=10, rings=6))
        nost = ell("Nostril", dark, (0.0300, s * 0.0018, 0.0128), (0.0006, 0.0004, 0.0006), seg=8, rings=5)
        P.append(nost)
        # legs: front pair tucked (prancing), hind pair extended; hooves gilt
        y = s * 0.0038
        fl = [(0.011, y, -0.003), (0.015, y, -0.010), (0.021, y, -0.012), (0.019, y, -0.018)]
        if s > 0: fl = [(0.011, y, -0.003), (0.017, y, -0.008), (0.024, y, -0.009), (0.023, y, -0.015)]
        hl = [(-0.011, y, -0.003), (-0.016, y, -0.010), (-0.019, y, -0.014), (-0.027, y, -0.019)]
        for pts in (fl, hl):
            P.append(xk.tube("Leg", pts, 0.0019, paint, res=6, bevel_res=3))
            end = Vector(pts[-1]); d = (end - Vector(pts[-2])).normalized()
            hoof = xk.prim("cylinder", "Hoof", gold, loc=end + d * 0.0012, radius=0.0021, depth=0.0028, vertices=14)
            hoof.rotation_euler = d.to_track_quat('Z', 'Y').to_euler(); P.append(hoof)
        # bridle side straps + reins
        P.append(xk.tube("Bridle", [(0.0275, s * 0.0040, 0.0150), (0.0225, s * 0.0043, 0.0215), (0.0195, s * 0.0036, 0.0265)],
                         0.00045, gold, res=6, bevel_res=2))
        P.append(xk.tube("Rein", [(0.0285, s * 0.0040, 0.0145), (0.020, s * 0.0058, 0.0100), (0.006, s * 0.0068, 0.0085)],
                         0.00040, gold, res=8, bevel_res=2))
        # stirrup hanging from saddle
        P.append(xk.tube("Stirrup strap", [(-0.001, s * 0.0076, 0.004), (-0.0005, s * 0.0083, -0.002), (0.0, s * 0.0084, -0.006)],
                         0.00035, gold, res=6, bevel_res=2))
        st = xk.prim("torus", "Stirrup", gold, loc=(0.0, s * 0.0085, -0.0075), major_radius=0.0016, minor_radius=0.00035,
                     major_segments=14, minor_segments=6)
        st.rotation_euler = (math.pi / 2, 0, 0); P.append(st)
    # noseband
    nb = xk.prim("torus", "Noseband", gold, loc=(0.0282, 0, 0.0148), major_radius=0.0038, minor_radius=0.0005,
                 major_segments=20, minor_segments=6)
    nb.rotation_euler = (0, math.radians(-52), 0); nb.scale = (1, 1.05, 1); P.append(nb)
    # mane (carved, gilt) along neck crest and forelock
    P.append(xk.tube("Mane", [(0.0175, 0, 0.0262), (0.0135, 0, 0.0215), (0.0095, 0, 0.0145), (0.0060, 0, 0.0085)],
                     0.0019, gold, res=8, bevel_res=3))
    # tail: carved flowing tail
    P.append(xk.tube("Tail", [(-0.0160, 0, 0.0035), (-0.0215, 0, 0.0020), (-0.0245, 0, -0.0045), (-0.0235, 0, -0.0115)],
                     0.0021, gold, res=8, bevel_res=3))
    # saddle blanket (band round the barrel), saddle seat with cantle and pommel
    P.append(ell("Saddle blanket", saddle_m, (-0.0005, 0, 0.0005), (0.0062, 0.0080, 0.0092)))
    P.append(ell("Saddle seat", gold, (-0.0010, 0, 0.0078), (0.0058, 0.0058, 0.0022)))
    P.append(ell("Cantle", gold, (-0.0058, 0, 0.0090), (0.0016, 0.0050, 0.0024)))
    P.append(ell("Pommel", gold, (0.0040, 0, 0.0092), (0.0014, 0.0032, 0.0022)))
    return P


def butterfly_key(brass):
    """Flat two-lobed winding key; returns parts in local space (shaft along +X from origin)."""
    P = []
    P.append(xk.prim("cylinder", "Key shaft", brass, loc=(0.0055, 0, 0), rot=(0, math.pi / 2, 0), radius=0.0022, depth=0.011, vertices=20))
    P.append(xk.prim("cylinder", "Key collar", brass, loc=(0.0115, 0, 0), rot=(0, math.pi / 2, 0), radius=0.0034, depth=0.002, vertices=24))
    # wing outline (two lobes), extruded 1.6 mm, in XZ plane
    bm = bmesh.new()
    outline = []
    N = 64
    for i in range(N):
        t = 2 * math.pi * i / N
        # figure-of-eight-ish butterfly: wide lobes top/bottom, narrow waist at the shaft
        rr = 0.0105 * (0.38 + 0.62 * abs(math.sin(t)) ** 0.8)
        outline.append((0.0185 + 0.62 * rr * math.cos(t) * 0.9, rr * math.sin(t)))
    top = [bm.verts.new((x, 0.0008, z)) for (x, z) in outline]
    bot = [bm.verts.new((x, -0.0008, z)) for (x, z) in outline]
    bm.faces.new(top); bm.faces.new(list(reversed(bot)))
    for i in range(N):
        bm.faces.new((top[i], bot[i], bot[(i + 1) % N], top[(i + 1) % N]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    w = xk.from_bmesh("Key wings", bm, brass, smooth=False)
    xk.bevel(w, 0.0004, 2, 40)
    P.append(w)
    P.append(xk.prim("uv_sphere", "Key boss", brass, loc=(0.0135, 0, 0), radius=0.0030, segments=20, ring_count=12))
    return P


def place(parts, M):
    bpy.context.view_layer.update()
    for o in parts:
        o.matrix_world = M @ o.matrix_world


def build():
    ivory = xk.mat("Ivory lacquer", (0.86, 0.80, 0.66), rough=0.30, coat=0.6)
    red = xk.mat("Red lacquer", (0.36, 0.012, 0.018), rough=0.30, coat=0.6)
    canvas_red = xk.mat("Canopy red", (0.40, 0.015, 0.022), rough=0.45, coat=0.2)
    canvas_wht = xk.mat("Canopy ivory", (0.88, 0.84, 0.74), rough=0.45, coat=0.2)
    gilt = xk.mat("Gilt", (0.85, 0.63, 0.28), rough=0.25, metal=1.0)
    brass = xk.mat("Polished brass", (0.88, 0.70, 0.38), rough=0.18, metal=1.0)
    white = xk.mat("Horse white paint", (0.90, 0.88, 0.83), rough=0.28, coat=0.5)
    dapple = xk.mat("Horse grey paint", (0.55, 0.52, 0.50), rough=0.30, coat=0.5)
    dark = xk.mat("Eye black", (0.02, 0.02, 0.02), rough=0.2, coat=1.0)
    blue = xk.mat("Saddle blue", (0.05, 0.12, 0.40), rough=0.35, coat=0.4)
    green = xk.mat("Saddle green", (0.03, 0.28, 0.10), rough=0.35, coat=0.4)
    mirror = xk.mat("Column mirror", (0.9, 0.9, 0.9), rough=0.05, metal=1.0)

    # --- four brass bun feet
    for k in range(4):
        a = math.radians(45 + 90 * k)
        xk.lathe("Bun foot", [(0, 0), (0.0055, 0.0004), (0.0075, 0.0030), (0.0060, 0.0060), (0.0040, 0.0068), (0, 0.0068)],
                 brass, segments=32).location = (0.050 * math.cos(a), 0.050 * math.sin(a), 0)
    # --- turned base: plinth, cove, drum (movement housing), ogee top moulding
    base_prof = [(0, 0.0065), (0.0615, 0.0065), (0.0620, 0.0075), (0.0620, 0.0105), (0.0600, 0.0110),
                 (0.0585, 0.0125), (0.0580, 0.0140), (0.0580, 0.0330), (0.0590, 0.0345), (0.0612, 0.0360),
                 (0.0620, 0.0380), (0.0615, 0.0400), (0.0600, 0.0405), (0, 0.0405)]
    b = xk.lathe("Base", base_prof, red, segments=96)
    xk.bevel(b, 0.0004, 2, 30)
    for z in (0.0145, 0.0325):
        xk.prim("torus", "Base gilt bead", gilt, loc=(0, 0, z), major_radius=0.0582, minor_radius=0.0009,
                major_segments=96, minor_segments=8)
    # gilt panel frames on the drum (8 rounded rectangular cartouches)
    for k in range(8):
        a = 2 * math.pi * k / 8
        pts = []
        for i in range(33):
            t = 2 * math.pi * i / 32
            u, v = 0.0110 * math.cos(t), 0.0058 * math.sin(t)
            pts.append(((0.0584) * math.cos(a + u / 0.0584), 0.0584 * math.sin(a + u / 0.0584), 0.0235 + v))
        xk.tube("Panel frame", pts, 0.0005, gilt, res=4, bevel_res=2)
    # --- winding key on the side of the base (square arbor of the movement)
    kp = butterfly_key(brass)
    ka = math.radians(-35)
    place(kp, Matrix.Translation((0.0580 * math.cos(ka), 0.0580 * math.sin(ka), 0.0235)) @ Matrix.Rotation(ka, 4, 'Z'))

    # --- rotating deck (separate turned platter with gilt rim, small gap above the base)
    deck = xk.lathe("Deck", [(0, 0.0410), (0.0560, 0.0410), (0.0565, 0.0420), (0.0565, 0.0450), (0.0555, DECK), (0, DECK)],
                    ivory, segments=96)
    xk.prim("torus", "Deck rim", gilt, loc=(0, 0, 0.0435), major_radius=0.0566, minor_radius=0.0010,
            major_segments=96, minor_segments=8)

    # --- centre column: octagonal mirrored drum with gilt rings
    col = xk.prim("cylinder", "Column", mirror, loc=(0, 0, (DECK + CEIL) / 2), radius=0.0115, depth=CEIL - DECK, vertices=8)
    col.data.polygons.foreach_set("use_smooth", [False] * len(col.data.polygons))
    xk.bevel(col, 0.0005, 2, 30)
    for z, r in ((DECK + 0.004, 0.0135), (CEIL - 0.004, 0.0135), ((DECK + CEIL) / 2, 0.0125)):
        xk.lathe("Column ring", [(0, z - 0.004), (r, z - 0.004), (r + 0.0012, z - 0.002), (r + 0.0012, z + 0.002),
                                 (r, z + 0.004), (0, z + 0.004)], gilt, segments=48)

    # --- horses on barley-twist poles (facing anticlockwise travel)
    R = 0.040
    horses = [(white, red), (dapple, blue), (white, green), (dapple, red)]
    for k in range(4):
        a = math.radians(20 + 90 * k)
        x, y = R * math.cos(a), R * math.sin(a)
        barley_pole("Pole", x, y, DECK, CEIL, 0.0016, brass)
        for z in (DECK + 0.0015, CEIL - 0.0015):
            xk.prim("cylinder", "Pole cup", brass, loc=(x, y, z), radius=0.0032, depth=0.003, vertices=20)
        paint, sm = horses[k]
        hz = 0.083 + (0.008 if k % 2 == 0 else -0.004)
        parts = horse(paint, sm, gilt, dark)
        heading = a + math.pi / 2   # tangent, anticlockwise
        place(parts, Matrix.Translation((x, y, hz)) @ Matrix.Rotation(heading, 4, 'Z'))

    # --- ceiling under the canopy + canopy
    ceil = xk.lathe("Canopy ceiling", [(0, CEIL), (0.0640, CEIL), (0.0640, CEIL + 0.003), (0, CEIL + 0.003)], ivory, segments=96)
    rim = CEIL + 0.003
    # tent roof: slightly concave, striped gores, with small scallop sag between rib lines
    prof = []
    for i in range(25):
        t = i / 24
        r = 0.0660 * (1 - t)
        z = rim + 0.040 * (t ** 1.35)
        prof.append((r, z))
    prof[-1] = (0, prof[-1][1])
    roof = striped_lathe("Canopy roof", prof, [canvas_red, canvas_wht], n_gores=16, seg_per=6,
                         ripple=lambda a, z: 1 - 0.035 * abs(math.sin(a * 8)) * min(1, (z - rim) / 0.01) * max(0, 1 - (z - rim) / 0.04))
    md = roof.modifiers.new("Solid", 'SOLIDIFY'); md.thickness = 0.0008; md.offset = 1
    # scalloped valance: 16 scallops, alternating colours, 0.8 mm thick
    SEG = 16 * 12
    bm = bmesh.new()
    top = []; bot = []
    for i in range(SEG):
        a = 2 * math.pi * i / SEG
        ph = (i % 12) / 12
        drop = 0.0085 + 0.0075 * math.sin(math.pi * ph)
        top.append(bm.verts.new((0.0662 * math.cos(a), 0.0662 * math.sin(a), rim + 0.0005)))
        bot.append(bm.verts.new((0.0662 * math.cos(a), 0.0662 * math.sin(a), rim - drop)))
    for i in range(SEG):
        f = bm.faces.new((bot[i], bot[(i + 1) % SEG], top[(i + 1) % SEG], top[i]))
        f.material_index = (i // 12) % 2; f.smooth = True
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    val = xk.from_bmesh("Valance", bm, None)
    val.data.materials.append(canvas_red); val.data.materials.append(canvas_wht)
    md = val.modifiers.new("Solid", 'SOLIDIFY'); md.thickness = 0.0008
    # gilt rope trim at the eave and small gilt bead at each scallop point
    xk.prim("torus", "Eave trim", gilt, loc=(0, 0, rim + 0.0008), major_radius=0.0666, minor_radius=0.0012,
            major_segments=128, minor_segments=10)
    for k in range(16):
        a = 2 * math.pi * (k * 12) / SEG
        xk.prim("uv_sphere", "Tassel bead", gilt, loc=(0.0664 * math.cos(a), 0.0664 * math.sin(a), rim - 0.0095),
                radius=0.0014, segments=12, ring_count=8)
    # finial: collar, ball, spire
    zt = rim + 0.040
    xk.lathe("Finial", [(0, zt - 0.002), (0.0050, zt - 0.002), (0.0050, zt + 0.001), (0.0030, zt + 0.003),
                        (0.0022, zt + 0.004)] +
             [(0.0050 * math.sin(math.pi * i / 12) + 0.0001, zt + 0.004 + 0.0050 - 0.0050 * math.cos(math.pi * i / 12)) for i in range(1, 12)] +
             [(0.0012, zt + 0.0145), (0.0010, zt + 0.0160), (0.0002, zt + 0.0240), (0, zt + 0.0242)], brass, segments=40)
