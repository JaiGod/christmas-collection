"""Tabletop snowman figurine (approx. 7.5 in / 19 cm).
Reference: classic three-ball snowman as made in resin/ceramic tabletop figurines — base:middle:head ball
ratio ~ 1 : 0.75 : 0.55, coal eyes/mouth/buttons, carrot nose, knit scarf with fringe, twig arms, felt top hat."""
import math, random
import numpy as np
import bmesh
from mathutils import Vector
import xk

META = dict(name="Snowman Figurine", category="Christmas Decor", real_size="approx. 190 mm tall, 95 mm wide body",
            description="Three packed-snow balls with lumpy surface, coal eyes, mouth and buttons, carrot nose, "
                        "ribbed red-and-white knit scarf with fringed tail, forked twig arms and a black felt top hat with red band and holly.",
            reference="Traditional three-ball snowman (tabletop resin figurine proportions ~ 1:0.75:0.55)")


def snowball(name, r, loc, seed, m, flat_bottom=None):
    o = xk.prim("ico_sphere", name, m, loc=(0, 0, 0), radius=r, subdivisions=5)
    rnd = random.Random(seed)
    dirs = [Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-1, 1))).normalized() for _ in range(9)]
    ph = [rnd.uniform(0, 6.28) for _ in dirs]
    fr = [rnd.uniform(3.5, 7.5) for _ in dirs]
    for v in o.data.vertices:
        n = v.co.normalized()
        d = sum(math.sin(n.dot(dd) * f + p) for dd, f, p in zip(dirs, fr, ph)) / len(dirs)
        # small packed-snow clumps
        d2 = sum(math.sin(n.dot(dd) * f * 4.3 + p * 2) for dd, f, p in zip(dirs[:5], fr, ph)) / 5
        v.co = n * r * (1 + 0.04 * d + 0.018 * d2)
        if flat_bottom is not None and v.co.z < -flat_bottom:
            v.co.z = -flat_bottom - (v.co.z + flat_bottom) * 0.05
    o.location = loc
    return o


def knit_tex(n=256):
    # ribbed knit: vertical V-stitch columns + horizontal colour stripes (red / cream)
    y = np.arange(n)[:, None].repeat(n, 1)
    x = np.arange(n)[None, :].repeat(n, 0)
    stripe = ((y // 32) % 4 == 3)
    red = np.array([0.55, 0.03, 0.04]); cream = np.array([0.85, 0.82, 0.74])
    col = np.where(stripe[..., None], cream, red)
    cx = (x % 16) / 16.0
    cy = ((y + (x % 16 < 8) * 4) % 8) / 8.0
    v = 1 - np.abs(cx - 0.5) * 2
    shade = 0.65 + 0.35 * np.clip(np.sin(cy * math.pi) * (0.6 + 0.4 * v), 0, 1)
    gap = (np.abs(cx - 0.5) < 0.06) * 0.25 + ((x % 16) == 0) * 0.25
    rgb = col * (shade - gap)[..., None]
    return np.dstack([np.clip(rgb, 0, 1), np.ones((n, n))]).astype(np.float32)


def twig(points, r, bark):
    return xk.tube("Twig", points, r, bark, res=8, bevel_res=2)


def build():
    import bpy
    snow = xk.mat("Packed snow", (0.90, 0.92, 0.95), rough=0.65, sss=0.25)
    coal = xk.mat("Coal", (0.02, 0.02, 0.022), rough=0.45)
    carrot = xk.mat("Carrot", (0.85, 0.28, 0.03), rough=0.55)
    bark = xk.mat("Twig bark", (0.17, 0.10, 0.055), rough=0.85)
    felt = xk.mat("Hat felt", (0.012, 0.012, 0.014), rough=0.55, sheen=0.0)
    band = xk.mat("Hat band", (0.5, 0.02, 0.03), rough=0.4, sheen=0.3)
    holly = xk.mat("Holly leaf", (0.02, 0.17, 0.05), rough=0.35)
    berry = xk.mat("Holly berry", (0.6, 0.01, 0.01), rough=0.2, coat=0.6)
    knit = xk.image_mat("Knit scarf", knit_tex(), rough=0.9)

    # ---------------- three balls (r1 : r2 : r3 = 1 : 0.75 : 0.55), overlapping like packed snow
    r1, r2, r3 = 0.046, 0.0345, 0.0255
    z1 = r1 * 0.88
    snowball("Base ball", r1, (0, 0, z1), 1, snow, flat_bottom=r1 * 0.88)
    z2 = z1 + r1 * 0.72 + r2 * 0.72
    snowball("Middle ball", r2, (0, 0, z2), 2, snow)
    z3 = z2 + r2 * 0.74 + r3 * 0.74
    snowball("Head", r3, (0, 0, z3), 3, snow)

    rnd = random.Random(7)
    def coal_lump(name, loc, size):
        o = xk.prim("ico_sphere", name, coal, loc=loc, radius=size, subdivisions=2,
                    scale=(rnd.uniform(0.8, 1.15), rnd.uniform(0.6, 0.85), rnd.uniform(0.8, 1.15)))
        for v in o.data.vertices:
            v.co *= 1 + rnd.uniform(-0.12, 0.12)
        o.rotation_euler = (rnd.uniform(0, 1), rnd.uniform(0, 1), rnd.uniform(0, 1))
        return o

    def on_sphere(c, r, az, el, inset=0.25, size=0.0):
        d = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
        return Vector(c) + d * (r + size * (1 - inset) - r * 0.01), d

    # eyes
    for s in (-1, 1):
        p, _ = on_sphere((0, 0, z3), r3, s * math.radians(22), math.radians(18), size=0.0035)
        coal_lump("Coal eye", p, 0.0035)
    # mouth: arc of coal pieces
    for i in range(5):
        az = math.radians(-26 + 13 * i)
        el = math.radians(-24 - 6 * math.cos((i - 2) / 2 * math.pi / 2) + 4)
        p, _ = on_sphere((0, 0, z3), r3, az, el, inset=-0.2, size=0.0021)
        coal_lump("Coal mouth", p, 0.0021)
    # buttons
    for i, el in enumerate((math.radians(30), math.radians(2), math.radians(-28))):
        c, r = ((0, 0, z2), r2) if i < 2 else ((0, 0, z1), r1)
        if i == 2:
            el = math.radians(38)
        p, _ = on_sphere(c, r, 0, el, size=0.0042)
        coal_lump("Coal button", p, 0.0042)

    # carrot nose: lathe with growth ridges, slightly bent, pointing forward (-Y)
    L = 0.034
    prof = [(0.0055, 0)]
    for i in range(1, 15):
        t = i / 14
        rr = 0.0055 * (1 - t) ** 0.85 * (1 - 0.06 * (i % 2))
        prof.append((max(rr, 0.0002) if i < 14 else 0, L * t))
    nose = xk.lathe("Carrot nose", prof, carrot, segments=20)
    for v in nose.data.vertices:
        v.co.x += 0.04 * (v.co.z / L) ** 2 * L * 0.25
    nose.rotation_euler = (math.radians(90 + 6), 0, math.radians(4))
    nose.location = (0, -r3 * 0.88, z3 - 0.001)

    # ---------------- scarf: ribbed ring around neck + hanging tail with fringe
    nz = z2 + r2 * 0.72
    sc = xk.prim("torus", "Scarf wrap", knit, loc=(0, 0, nz), major_radius=0.0205, minor_radius=0.0068,
                 major_segments=48, minor_segments=16, scale=(1, 1, 0.85))
    for v in sc.data.vertices:
        a = math.atan2(v.co.y, v.co.x)
        v.co.z += 0.0018 * math.sin(a * 2 + 0.6)
    # tail: subdivided strip, drapes down the front-right of the body
    bm = bmesh.new()
    W, T = 0.016, 0.004
    rows = 14
    vrows = []
    for i in range(rows + 1):
        t = i / rows
        zz = nz - 0.002 - t * 0.058
        # follow body surface: radius of middle ball at that height
        dz = zz - z2
        rad = math.sqrt(max(0, r2 * r2 - dz * dz)) if abs(dz) < r2 else 0
        out = max(rad, r2 * 0.55) + 0.006 + 0.004 * t
        ang = math.radians(-35 - 8 * t)
        cx, cy = math.sin(-ang) * out * 0.0 + out * math.sin(math.radians(35)), -out * math.cos(math.radians(35 + 6 * t))
        row = []
        for (ux, uy) in ((-W / 2, -T / 2), (W / 2, -T / 2), (W / 2, T / 2), (-W / 2, T / 2)):
            row.append(bm.verts.new((cx + ux * math.cos(math.radians(35)) , cy + ux * math.sin(math.radians(35)) + uy, zz)))
        vrows.append(row)
    for a, b in zip(vrows, vrows[1:]):
        for k in range(4):
            bm.faces.new((a[k], a[(k + 1) % 4], b[(k + 1) % 4], b[k]))
    bm.faces.new(list(reversed(vrows[0]))); bm.faces.new(vrows[-1])
    end_c = sum((v.co for v in vrows[-1]), Vector()) / 4
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    uvl = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for lp in f.loops:
            co = lp.vert.co
            lp[uvl].uv = ((co.x * math.cos(math.radians(35)) + co.y * math.sin(math.radians(35))) / W * 0.5 + 0.5, (nz - co.z) / 0.06 * 2.5)
    tail = xk.from_bmesh("Scarf tail", bm, knit)
    xk.bevel(tail, 0.0012, 2, angle=60)
    # fringe yarn tassels at tail end
    for i in range(7):
        u = (i / 6 - 0.5) * W * 0.9
        p0 = end_c + Vector((u * math.cos(math.radians(35)), u * math.sin(math.radians(35)), 0))
        xk.tube("Fringe", [p0, p0 + Vector((0.0005 * (i % 2), -0.0012, -0.006)), p0 + Vector((0.001 * ((i + 1) % 2), -0.002, -0.011))],
                0.0011, xk.mat("Yarn red", (0.55, 0.03, 0.04), rough=0.95, sheen=0.5), res=6, bevel_res=1)

    # ---------------- twig arms (forked)
    for s in (-1, 1):
        sh = Vector((s * r2 * 0.88, 0.0, z2 + r2 * 0.25))
        el = Vector((s * 0.058, -0.004, z2 + 0.028 + (0.01 if s > 0 else -0.006)))
        tip = Vector((s * 0.082, -0.008, z2 + 0.048 + (0.016 if s > 0 else -0.012)))
        mid = sh.lerp(el, 0.5) + Vector((0, 0.002, 0.003))
        twig([sh, mid, el, tip], 0.0022, bark)
        f1 = el.lerp(tip, 0.35)
        twig([f1, f1 + Vector((s * 0.008, -0.002, 0.012)), f1 + Vector((s * 0.011, -0.003, 0.02))], 0.0012, bark)
        f2 = sh.lerp(el, 0.7)
        twig([f2, f2 + Vector((s * 0.009, 0.001, -0.007)), f2 + Vector((s * 0.015, 0.002, -0.01))], 0.001, bark)
        # fingers at tip
        for k, dv in enumerate((Vector((s * 0.006, 0, 0.008)), Vector((s * 0.009, -0.002, 0.001)), Vector((s * 0.004, -0.003, -0.006)))):
            twig([tip - (tip - el).normalized() * 0.002, tip + dv * 0.6, tip + dv], 0.0008, bark)

    # ---------------- top hat (felt), tilted slightly
    hz = z3 + r3 * 0.80
    hat_prof = [(0, 0.0), (0.0335, 0.0), (0.0350, 0.0015), (0.0345, 0.0032), (0.0330, 0.0030),
                (0.0310, 0.0024), (0.0205, 0.0030), (0.0196, 0.012), (0.0200, 0.026), (0.0212, 0.034),
                (0.0206, 0.0352), (0, 0.0356)]
    hat = xk.lathe("Top hat", hat_prof, felt, segments=64)
    # brim curls up at the sides (real top hats): lift brim along X
    for v in hat.data.vertices:
        rr = math.hypot(v.co.x, v.co.y)
        if rr > 0.021:
            v.co.z += 0.004 * ((rr - 0.021) / 0.014) ** 2 * (v.co.x / rr) ** 2
    hb = xk.lathe("Hat band", [(0.0200, 0.0035), (0.02035, 0.0035), (0.0201, 0.0115), (0.0197, 0.0115)], band, segments=64)
    holly_parts = []
    for k, (a, rz) in enumerate(((-0.35, 0.5), (-0.6, -0.4))):
        lf = xk.prim("uv_sphere", "Holly leaf", holly, loc=(0, 0, 0), radius=0.006, segments=16, ring_count=8, scale=(1, 0.42, 0.08))
        for v in lf.data.vertices:
            v.co.y *= 1 + 0.25 * math.sin(v.co.x * 1200)  # spiky lobes
        lf.location = (0.0205 * math.sin(a + 0.2 * k) + 0.002, -0.0205 * math.cos(a + 0.2 * k) - 0.0015, 0.0075)
        lf.rotation_euler = (math.radians(90), 0, a + rz)
        holly_parts.append(lf)
    for k in range(3):
        a = -0.45 + 0.05 * k
        holly_parts.append(xk.prim("uv_sphere", "Holly berry", berry, loc=(0.0215 * math.sin(a), -0.0215 * math.cos(a) - 0.0012 + 0.0008 * k, 0.0085 + 0.002 * (k % 2)), radius=0.0021, segments=12, ring_count=8))
    from mathutils import Matrix
    M = Matrix.Translation((0.002, 0.002, hz)) @ Matrix.Rotation(math.radians(-9), 4, 'Y') @ Matrix.Rotation(math.radians(5), 4, 'X')
    for o in [hat, hb] + holly_parts:
        o.matrix_basis = M @ o.matrix_basis
