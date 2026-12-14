"""Three hot cocoa bombs on a white ceramic plate; one cracked open to show cocoa mix and mini marshmallows.
Reference: the common 2.5 in (63-64 mm) half-sphere polycarbonate/silicone mold used for hot chocolate bombs.
Two tempered-chocolate hemispheres (~3 mm wall) are sealed at the equator, leaving a slight seam lip, then
decorated with a piped zig-zag drizzle (white chocolate) and crushed candy cane. Inside: ~2 tbsp cocoa mix and
a handful of mini marshmallows (~10 mm dia x 12 mm). Plate: 25 cm stoneware dinner plate with foot ring."""
import math, random
import bpy, bmesh
from mathutils import Vector, Euler
import xk

META = dict(name="Hot Cocoa Bombs", category="Christmas Food",
            real_size="Bombs 64 mm diameter; plate 254 mm diameter; overall height 74 mm",
            description="Three tempered-chocolate hot cocoa bombs with sealed equator seams, white-chocolate zig-zag "
                        "drizzle and crushed candy cane, on a white stoneware plate. One is cracked open showing "
                        "its 3 mm shell, cocoa mix and mini marshmallows, with shards and marshmallows spilled.",
            reference="Standard 2.5 in (63 mm) hot cocoa bomb mold; homemade bombs with mini marshmallows and cocoa mix")

random.seed(11)
R = 0.032          # outer radius
T = 0.003          # shell thickness
PLATE_TOP = 0.0075


def plate():
    m = xk.mat("Stoneware glaze", (0.86, 0.85, 0.82), rough=0.18, coat=0.4)
    prof = [(0, 0.0032), (0.070, 0.0032), (0.0715, 0.0006), (0.073, 0.0), (0.079, 0.0), (0.0805, 0.0012),
            (0.083, 0.0030), (0.100, 0.0052), (0.112, 0.0090), (0.121, 0.0145), (0.1255, 0.0172),
            (0.1272, 0.0186), (0.1268, 0.0198), (0.1250, 0.0200), (0.1205, 0.0178), (0.111, 0.0128),
            (0.100, 0.0092), (0.092, 0.0079), (0.080, PLATE_TOP), (0, PLATE_TOP)]
    xk.lathe("Plate", prof, m, segments=128)


def shell(name, ctr, m, cut=None):
    """Hollow chocolate sphere. cut(theta)->local z above which the shell is broken away."""
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=72, v_segments=40, radius=R)
    if cut:
        kill = []
        for f in bm.faces:
            c = f.calc_center_median()
            th = math.atan2(c.y, c.x)
            if c.z > cut(th): kill.append(f)
        bmesh.ops.delete(bm, geom=kill, context='FACES')
        # snap boundary verts onto the jagged break line (on the sphere)
        for v in bm.verts:
            if v.is_boundary:
                th = math.atan2(v.co.y, v.co.x)
                z = min(cut(th), R * 0.98)
                rr = math.sqrt(max(R * R - z * z, 0))
                v.co = Vector((rr * math.cos(th), rr * math.sin(th), z))
    o = xk.from_bmesh(name, bm, m)
    md = o.modifiers.new("Wall", 'SOLIDIFY'); md.thickness = T; md.offset = -1; md.use_rim = True
    o.location = ctr
    return o


def seam(name, ctr, m):
    s = xk.prim("torus", name, m, loc=ctr, major_radius=R + 0.0002, minor_radius=0.0009,
                major_segments=96, minor_segments=8)
    s.scale = (1, 1, 0.7)
    return s


def drizzle(name, ctr, m, seed, zmin=0.22):
    rnd = random.Random(seed)
    pts = []
    n = 9
    rot = rnd.uniform(0, math.pi)
    for i in range(n):
        y = -0.72 * R + 1.44 * R * i / (n - 1) + rnd.uniform(-0.002, 0.002)
        xs = 0.82 * R * (1 if i % 2 == 0 else -1)
        for k in range(7):  # stroke across the dome
            x = (xs * (1 - 2 * k / 6)) + rnd.uniform(-0.0008, 0.0008)
            yy = y + (k / 6) * 1.44 * R / (n - 1) * 0.9
            d2 = x * x + yy * yy
            rr = R + 0.0007
            if d2 > (rr * 0.97) ** 2:
                f = rr * 0.97 / math.sqrt(d2); x *= f; yy *= f; d2 = (rr * 0.97) ** 2
            z = math.sqrt(rr * rr - d2)
            if z < zmin * R: z = zmin * R
            xr = x * math.cos(rot) - yy * math.sin(rot); yr = x * math.sin(rot) + yy * math.cos(rot)
            p = Vector((xr, yr, z)).normalized() * rr
            pts.append(tuple(Vector(ctr) + p))
    o = xk.tube(name, pts, 0.0011, m, res=4, bevel_res=2)
    return o


def candy_bits(ctr, seed, n=40):
    rnd = random.Random(seed)
    red = xk.mat("Candy red", (0.6, 0.02, 0.03), rough=0.15, coat=0.8)
    wht = xk.mat("Candy white", (0.9, 0.88, 0.86), rough=0.2, coat=0.6, sss=0.2)
    base = None
    for i in range(n):
        # concentrated near the top of the dome
        a = rnd.uniform(0, 2 * math.pi); el = math.radians(rnd.uniform(48, 90))
        p = Vector((math.cos(el) * math.cos(a), math.cos(el) * math.sin(a), math.sin(el))) * (R + 0.0009)
        s = rnd.uniform(0.0012, 0.0024)
        o = xk.prim("cube", f"Candy_{i}", red if i % 3 else wht, loc=tuple(Vector(ctr) + p),
                    rot=(rnd.uniform(0, 3), rnd.uniform(0, 3), rnd.uniform(0, 3)),
                    scale=(s, s * rnd.uniform(0.6, 1.2), s * rnd.uniform(0.4, 0.8)), size=1.0)
        xk.bevel(o, 0.0002, 1)


def marshmallow(name, loc, rot, m, s=1.0):
    o = xk.prim("cylinder", name, m, loc=loc, rot=rot, radius=0.0052 * s, depth=0.0115 * s, vertices=18)
    xk.bevel(o, 0.0016 * s, 2, angle=40)
    return o


def build():
    milk = xk.mat("Milk chocolate", (0.085, 0.036, 0.017), rough=0.3, coat=0.25)
    dark = xk.mat("Dark chocolate", (0.03, 0.013, 0.007), rough=0.28, coat=0.3)
    white = xk.mat("White chocolate", (0.86, 0.79, 0.64), rough=0.35, coat=0.2)
    cocoa = xk.mat("Cocoa mix", (0.17, 0.085, 0.045), rough=0.95)
    mallow = xk.mat("Marshmallow", (0.95, 0.93, 0.9), rough=0.75, sss=0.15)
    plate()
    zc = PLATE_TOP + R
    # bomb A: milk chocolate, white drizzle
    A = (-0.050, 0.030, zc)
    shell("Bomb_A", A, milk); seam("Seam_A", A, milk); drizzle("Drizzle_A", A, white, 1)
    # bomb B: dark chocolate, white drizzle + crushed candy cane
    B = (0.052, 0.036, zc)
    shell("Bomb_B", B, dark); seam("Seam_B", B, dark); drizzle("Drizzle_B", B, white, 2)
    candy_bits(B, 3, n=30)
    # bomb C: cracked open
    C = (0.004, -0.050, zc)

    def cut(th):
        return R * (0.22 + 0.10 * math.sin(3 * th + 0.4) + 0.06 * math.sin(7 * th + 1.3)
                    + 0.035 * math.sin(13 * th + 2.1))
    shell("Bomb_C", C, milk, cut=cut)
    # seam lip only where shell remains (equator is below the lowest break)
    seam("Seam_C", C, milk)
    # cocoa mix pile inside
    ri = R - T - 0.0003
    zl = -0.42 * R
    rl = math.sqrt(ri * ri - zl * zl) - 0.0004
    prof = [(0, -ri + 0.0005)]
    for i in range(1, 12):
        a = -math.pi / 2 + (math.asin(zl / ri) + math.pi / 2) * i / 11
        prof.append((ri * 0.985 * math.cos(a), ri * 0.985 * math.sin(a)))
    prof += [(rl * 0.7, zl + 0.0035), (rl * 0.35, zl + 0.0055), (0, zl + 0.006)]
    pile = xk.lathe("Cocoa_mix", prof, cocoa, segments=48)
    pile.location = C
    # mini marshmallows heaped inside (kept inside the inner radius)
    rnd = random.Random(7)
    placed = 0; tries = 0
    spots = []
    while placed < 13 and tries < 400:
        tries += 1
        zz = rnd.uniform(zl + 0.007, 0.12 * R)
        rmax = math.sqrt(max(ri * ri - zz * zz, 0)) - 0.0072
        if rmax <= 0: continue
        rr = rmax * math.sqrt(rnd.random()); a = rnd.uniform(0, 2 * math.pi)
        p = Vector((rr * math.cos(a), rr * math.sin(a), zz))
        if any((p - q).length < 0.0098 for q in spots): continue
        spots.append(p); placed += 1
        marshmallow(f"Mallow_in_{placed}", tuple(Vector(C) + p),
                    (rnd.uniform(0, 3.1), rnd.uniform(0, 3.1), rnd.uniform(0, 3.1)), mallow)
    # spilled marshmallows lying on the plate (on their sides or ends)
    for i, (x, y, side, a) in enumerate([(0.040, -0.020, True, 0.4), (-0.045, -0.068, False, 0),
                                         (-0.012, -0.092, True, 1.9)]):
        if side:
            marshmallow(f"Mallow_out_{i}", (x, y, PLATE_TOP + 0.0052), (math.pi / 2, 0, a), mallow)
        else:
            marshmallow(f"Mallow_out_{i}", (x, y, PLATE_TOP + 0.00575), (0, 0, a), mallow)
    # broken-off shell shards lying on the plate, concave side up / down
    for i, (x, y, rot, size) in enumerate([(-0.059, -0.036, (math.pi, 0, 0.3), 0.5),
                                           (0.066, -0.042, (0.0, 0.0, 1.2), 0.42)]):
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=72, v_segments=40, radius=R)
        rs = random.Random(20 + i)
        ph = [rs.uniform(0, 6) for _ in range(3)]
        kill = []
        for f in bm.faces:
            c = f.calc_center_median()
            th = math.atan2(c.y, c.x)
            lim = R * (1 - size * (0.75 + 0.15 * math.sin(3 * th + ph[0]) + 0.1 * math.sin(5 * th + ph[1])))
            if c.z < lim: kill.append(f)
        bmesh.ops.delete(bm, geom=kill, context='FACES')
        sh = xk.from_bmesh(f"Shard_{i}", bm, milk)
        md = sh.modifiers.new("Wall", 'SOLIDIFY'); md.thickness = T; md.offset = -1
        # move cap so its lowest point rests on the plate
        zs = [v.co.z for v in sh.data.vertices]
        if rot[0] > 1:   # flipped: dome down, rim up -> lowest point is the dome apex at +R
            sh.rotation_euler = rot
            sh.location = (x, y, PLATE_TOP + R + 0.0001)
        else:            # dome up, resting on its broken rim; tilt slightly
            sh.rotation_euler = (0.25, 0, rot[2])
            sh.location = (x, y, PLATE_TOP - min(zs) + 0.002)
