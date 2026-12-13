"""Pair of gold Christmas bells hung from a red velvet bow with holly leaves and berries (door / tree decoration).
Reference: classic door-hanger 'twin bells' decoration - two ~70 mm spun-metal bells with clappers, each hanging
on a gathered velvet ribbon threaded through its crown ring, a two-loop bow with swallowtail tails, and a
sprig of English holly (Ilex aquifolium: spiny, wavy glossy leaves 40-70 mm, 6-10 mm red drupes)."""
import math, bmesh
import bpy
from mathutils import Vector, Matrix
import xk

META = dict(name="Gold Bell Ornament Pair", category="Bells", real_size="approx. 135 mm wide x 245 mm tall, bells 72 mm tall / 64 mm mouth",
            description="Two gold metal bells with clappers hanging at staggered heights from gathered red velvet ribbons, "
                        "tied with a two-loop velvet bow with swallowtail ends, three spiny holly leaves and red berries.",
            reference="Traditional twin gold bell door / tree hanger with velvet bow and holly sprig")

MM = 0.001


def catmull(ctrl, n):
    P = [Vector(c) for c in ctrl]
    P = [P[0] + (P[0] - P[1])] + P + [P[-1] + (P[-1] - P[-2])]
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for k in range(n):
            t = k / n
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2])
    return out


def ribbon(name, pts, widths, wdir_fn, t, m, notch=0.0):
    """Flat ribbon with thickness t swept through pts. widths: per-point width. wdir_fn(i, tangent)->Vector width axis."""
    bm = bmesh.new()
    secs = []
    n = len(pts)
    for i, p in enumerate(pts):
        a = pts[max(i - 1, 0)]; b = pts[min(i + 1, n - 1)]
        tg = (b - a).normalized()
        wd = wdir_fn(i, tg)
        nrm = tg.cross(wd).normalized()
        wd = nrm.cross(tg).normalized()
        w = widths[i]
        sec = []
        for s in (-1, 1):
            row = []
            for c in (-1, 0, 1):
                q = p + wd * (c * w / 2) + nrm * (s * t / 2)
                if notch and i == n - 1 and c == 0:
                    q = q - tg * notch
                row.append(bm.verts.new(q))
            sec.append(row)
        secs.append(sec)
    for s0, s1 in zip(secs, secs[1:]):
        for side in (0, 1):
            for c in (0, 1):
                bm.faces.new((s0[side][c], s0[side][c + 1], s1[side][c + 1], s1[side][c]))
        for c in (0, 2):
            bm.faces.new((s0[0][c], s0[1][c], s1[1][c], s1[0][c]))
    for sec in (secs[0], secs[-1]):
        for c in (0, 1):
            bm.faces.new((sec[0][c], sec[0][c + 1], sec[1][c + 1], sec[1][c]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m, smooth=True)


def holly_leaf(name, m, L=0.056, W=0.026, spines=4, seed=0):
    """Leaf along +X from petiole at origin, spiny scalloped margin, V-fold along midrib, wavy surface."""
    rows, cols = 72, 9
    bm = bmesh.new()
    grid = []
    for i in range(rows + 1):
        s = i / rows
        base = math.sin(math.pi * min(1.0, s * 1.08)) ** 0.75 if s < 0.97 else 0.0
        # scalloped margin between spine points (concave arcs), spines at nodes
        f = (s - 0.12) / 0.85 * spines
        if 0 < f < spines:
            fr = f - math.floor(f)
            scal = 1 - 0.32 * math.sin(math.pi * fr) ** 1.5
        else:
            scal = 1.0
        hw = W / 2 * base * scal
        row = []
        for j in range(cols + 1):
            c = -1 + 2 * j / cols
            x = s * L
            y = c * hw
            # wave: neighbouring spines bend alternately up/down, plus midrib V-fold
            wave = 0.0035 * math.sin(math.pi * f) * abs(c) ** 1.5 * (1 if c > 0 else -1) if 0 < f < spines else 0
            z = abs(y) * 0.28 + wave
            row.append(bm.verts.new((x, y, z)))
        grid.append(row)
    for i in range(rows):
        for j in range(cols):
            bm.faces.new((grid[i][j], grid[i][j + 1], grid[i + 1][j + 1], grid[i + 1][j]))
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    o = xk.from_bmesh(name, bm, m, smooth=True)
    md = o.modifiers.new("Solid", 'SOLIDIFY'); md.thickness = 0.0006; md.offset = 0
    xk.apply_mods(o)
    xk.shade_smooth(o)
    # petiole
    return o


def make_bell(name, gold, gold_in):
    """Bell with its crown ring top at origin, hanging down -Z. Returns (objects, inner crown point)."""
    outer = [(32.0, -0.3), (32.3, 0.8), (31.6, 2.4), (29.0, 6.0), (27.6, 8.2), (27.8, 9.2), (27.2, 10.4),
             (24.0, 16), (21.0, 24), (19.2, 33), (18.4, 42), (18.0, 50), (17.2, 56), (15.0, 61.5), (11.0, 65.5),
             (6.0, 67.6), (0, 68.0)]
    inner = [(0, 66.8), (6.0, 66.4), (10.6, 64.3), (14.4, 60.6), (16.4, 55.8), (17.0, 50), (17.3, 42), (18.0, 33),
             (19.8, 24.5), (22.8, 16.5), (26.2, 10.0), (29.0, 5.0), (30.6, 1.5), (30.8, -0.3)]
    prof = [(r * MM, z * MM) for r, z in inner + outer]
    shell = xk.lathe(name + "Shell", prof, gold, segments=80)
    shell.data.materials.append(gold_in)
    for p in shell.data.polygons:
        c = p.center
        if p.normal.x * c.x + p.normal.y * c.y < 0 or (p.normal.z < -0.5 and c.z > 0.002):
            p.material_index = 1
    cap = xk.lathe(name + "CrownCap", [(r * MM, z * MM) for r, z in [(0, 67.0), (7.5, 67.0), (7.5, 68.4), (6.0, 70.0), (0, 70.4)]], gold, segments=48)
    ring = xk.prim("torus", name + "Ring", gold, loc=(0, 0, 73.1 * MM), rot=(math.pi / 2, 0, 0),
                   major_radius=6.5 * MM, minor_radius=1.4 * MM, major_segments=32, minor_segments=10)
    objs = [shell, cap, ring]
    for o in objs:
        o.location.z -= 81.0 * MM
    return objs, Vector((0, 0, (66.8 - 81.0) * MM))


def join(objs, name):
    for o in bpy.context.selected_objects: o.select_set(False)
    for o in objs: o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    objs[0].name = name
    return objs[0]


def build():
    gold = xk.mat("Bell gold", (0.92, 0.70, 0.30), rough=0.18, metal=1.0)
    gold_in = xk.mat("Bell gold inside", (0.70, 0.50, 0.2), rough=0.45, metal=1.0)
    velvet = xk.mat("Red velvet", (0.19, 0.003, 0.007), rough=0.8, sheen=0.12)
    leafm = xk.mat("Holly leaf", (0.018, 0.10, 0.03), rough=0.22, coat=0.6)
    berrym = xk.mat("Holly berry", (0.55, 0.015, 0.02), rough=0.15, coat=0.8)
    calyx = xk.mat("Berry calyx", (0.03, 0.02, 0.015), rough=0.6)
    iron = xk.mat("Clapper", (0.55, 0.45, 0.25), rough=0.35, metal=1.0)

    X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))
    T = 0.9 * MM

    # ---- bells, hanging from their ring tops, splayed outwards and staggered
    bells = [(-26, 2, -50, math.radians(14)), (24, -2, -64, math.radians(-12))]
    tops = []
    for k, (bx, by, bz, ang) in enumerate(bells):
        objs, crown_in = make_bell(f"Bell{k}", gold, gold_in)
        b = join(objs, f"Bell{k}")
        b.location = (bx * MM, by * MM, bz * MM)
        b.rotation_euler = (0, ang, 0)
        R = Matrix.Rotation(ang, 3, 'Y')
        top = Vector((bx, by, bz)) * MM
        tops.append(top)
        # clapper hangs plumb from the staple under the crown
        cin = top + R @ crown_in
        xk.prim("torus", f"Staple{k}", iron, loc=cin - Vector((0, 0, 2.2 * MM)), rot=(math.pi / 2, 0, 0),
                major_radius=2.0 * MM, minor_radius=0.6 * MM, major_segments=16, minor_segments=6)
        wire_top = cin - Vector((0, 0, 3.8 * MM))
        ball_c = cin - Vector((0, 0, 50 * MM))
        xk.tube(f"ClapperWire{k}", [wire_top, (wire_top + ball_c) / 2, ball_c], 0.6 * MM, iron, res=2, bevel_res=2)
        xk.prim("uv_sphere", f"ClapperBall{k}", iron, loc=ball_c, radius=6.5 * MM, segments=24, ring_count=12)

    # ---- velvet ribbons from the knot down to each bell ring: threaded through, folded back up behind
    def flat_front(i, tg):          # width along X -> face toward viewer
        return X
    for k, top in enumerate(tops):
        ring_c = top - Vector((0, 0, 7.9 * MM))   # ring centre
        sx = 1 if top.x > 0 else -1
        ctrl = [Vector((sx * 3, -1.0, -6)) * MM,
                Vector((top.x * 0.45 / MM, -1.6, (top.z / MM) * 0.45 - 6)) * MM,
                ring_c + Vector((0, -2.6 * MM, 13 * MM)),
                ring_c + Vector((0, -2.0 * MM, 2.5 * MM)),
                ring_c + Vector((0, 0, -0.3 * MM)) + Vector((0, 0, 0)) - Vector((0, 0, 0)),
                ring_c + Vector((0, 2.0 * MM, 2.5 * MM)),
                ring_c + Vector((0, 2.8 * MM, 18 * MM))]
        # pass around the ring's top wire: ring top wire at ring_c.z + 5mm; go down in front, under? -> through hole
        ctrl[3] = ring_c + Vector((0, -2.4 * MM, 7.5 * MM))
        ctrl[4] = ring_c + Vector((0, 0.0, 3.6 * MM))
        ctrl[5] = ring_c + Vector((0, 2.4 * MM, 7.5 * MM))
        pts = catmull(ctrl, 10)
        n = len(pts)
        widths = []
        for i, p in enumerate(pts):
            d = (p - ring_c).length
            g = min(1.0, max(0.0, (d - 0.008) / 0.03))
            widths.append((6.4 + (22 - 6.4) * g) * MM * (0.6 + 0.4 * min(1, i / 8)))
        ribbon(f"BellRibbon{k}", pts, widths, flat_front, T, velvet)

    # ---- bow loops: ribbon folded back on itself (front + back layer, fold at outer tip), width vertical, tilted up
    for sx in (-1, 1):
        cx, a, b, tilt = 30, 27, 6.5, math.radians(14) * sx
        R = Matrix.Rotation(-tilt, 3, 'Y')
        pts = []
        N = 64
        for i in range(N + 1):
            ph = math.radians(180 + 14) + math.radians(360 - 28) * i / N
            lx, ly = a * math.cos(ph), b * math.sin(ph)
            # slight cupping: the loop bulges a little towards the outer fold
            pts.append(R @ Vector((sx * (cx + lx), ly, 0)) * MM + Vector((0, 0, 5 * MM)))
        widths = [(25 - 11 * (1 - min(1, min(i, N - i) / 12)) ** 2) * MM for i in range(N + 1)]
        wz = R @ Z
        ribbon(f"BowLoop{sx}", pts, widths, lambda i, tg, wz=wz: wz, T, velvet)

    # ---- swallowtail tails behind, between the bells
    for sx in (-1, 1):
        ctrl = [Vector((sx * 2, 4, -4)), Vector((sx * 6, 6, -22)), Vector((sx * 9, 7, -42)), Vector((sx * 12, 7.5, -58))]
        pts = catmull([c * MM for c in ctrl], 10)
        widths = [(20 + 4 * min(1, i / 6)) * MM * (0.7 + 0.3 * min(1, i / 5)) for i in range(len(pts))]
        ribbon(f"Tail{sx}", pts, widths, flat_front, T, velvet, notch=9 * MM)

    # ---- knot: ribbon band wrapped around the gathered centre (width vertical)
    kp = []
    for i in range(49):
        a = 2 * math.pi * i / 48 * 1.08 - math.pi / 2
        kp.append(Vector((9.5 * math.cos(a), 7.5 * math.sin(a), 0)) * MM)
    ribbon("Knot", kp, [19 * MM] * len(kp), lambda i, tg: Z, 1.0 * MM, velvet)
    core = xk.prim("uv_sphere", "KnotCore", velvet, loc=(0, 0, 0), radius=1, segments=24, ring_count=12,
                   scale=(9.0 * MM, 7.0 * MM, 9.2 * MM))

    # ---- hanging loop (gathered velvet cord) for the door hook / tree branch
    hl = [Vector((-3, 1, 9)), Vector((-7, 2, 24)), Vector((-4, 2, 40)), Vector((0, 2, 44)), Vector((4, 2, 40)),
          Vector((7, 2, 24)), Vector((3, 1, 9))]
    xk.tube("HangingLoop", [p * MM for p in hl], 2.2 * MM, velvet, res=10, bevel_res=3)

    # ---- holly sprig on the knot front: three leaves + three berries
    leaves = [(math.radians(150), -0.25, 0.55), (math.radians(28), 0.2, -0.45), (math.radians(-95), 0.1, 0.35)]
    for k, (ang, roll, lift) in enumerate(leaves):
        lf = holly_leaf(f"HollyLeaf{k}", leafm, L=(0.054, 0.05, 0.046)[k], W=(0.026, 0.024, 0.022)[k], spines=4, seed=k)
        # leaf plane faces viewer (-Y): rotate leaf normal (+Z) to -Y, then spin about Y by ang
        lf.rotation_mode = 'XYZ'
        Mx = Matrix.Rotation(math.radians(90) + lift * 0.3, 4, 'X')
        My = Matrix.Rotation(-ang, 4, 'Y')
        Mr = Matrix.Rotation(roll, 4, 'X')
        lf.matrix_world = Matrix.Translation((0, -9.0 * MM, 0)) @ My @ Mx @ Mr
        # petiole stub
    for k, (bx, bz) in enumerate([(-4.5, 2.5), (4.0, 3.5), (0.0, -4.0)]):
        c = Vector((bx * MM, -15.5 * MM + abs(bx) * 0.2 * MM, bz * MM))
        xk.prim("uv_sphere", f"Berry{k}", berrym, loc=c, radius=4.6 * MM, segments=24, ring_count=12)
        xk.prim("uv_sphere", f"Calyx{k}", calyx, loc=c + Vector((0, -4.3 * MM, 0)), radius=0.9 * MM,
                segments=10, ring_count=6, scale=(1, 0.5, 1))

    # ---- rest the hanging arrangement on Z=0, centred on X/Y
    bpy.context.view_layer.update()
    mn = Vector((1e9,) * 3); mx = Vector((-1e9,) * 3)
    for o in bpy.context.scene.objects:
        if o.type != 'MESH': continue
        for c in o.bound_box:
            w = o.matrix_world @ Vector(c)
            mn = Vector(map(min, mn, w)); mx = Vector(map(max, mx, w))
    off = Vector((-(mn.x + mx.x) / 2, -(mn.y + mx.y) / 2, -mn.z))
    for o in bpy.context.scene.objects:
        if o.parent is None:
            o.matrix_world = Matrix.Translation(off) @ o.matrix_world
