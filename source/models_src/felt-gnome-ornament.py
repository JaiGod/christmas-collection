"""Scandinavian felt tomte (nisse) hanging ornament.
Construction: stuffed grey wool-felt cone body, two small felt boots peeking out at the front,
tall red felt hat with a back seam whose tip flops forward, a round wooden-bead-sized felt nose tucked
under the brim, a long wool-roving beard of individual locks, and a red/white baker's-twine hanging loop."""
import math, random, bmesh
import numpy as np
import xk
from mathutils import Vector

META = dict(name="Felt Gnome Ornament", category="Tree Ornaments", real_size="~117 mm tall to hat tip (155 mm incl. twine loop), 47 mm wide",
            description="Swedish tomte ornament: grey felt body, long floppy red felt hat with back seam, round pink nose, "
                        "white wool-roving beard made of individual locks, felt boots and a twine hanging loop.",
            reference="Handmade Scandinavian felt tomte/nisse tree ornaments (typically 10-15 cm, wool felt + wool roving beard)")

mm = 0.001

def felt_tex(rgb, seed, n=256):
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 1, (n, n))
    k = np.ones(5) / 5
    a = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 0, a)
    a = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 1, a)
    a = a / (a.std() + 1e-6)
    fine = rng.normal(0, 1, (n, n))
    img = np.ones((n, n, 4), np.float32)
    for c in range(3):
        img[..., c] = np.clip(rgb[c] * (1 + 0.07 * a + 0.05 * fine), 0, 1)
    return img

def cyl_uv(o, zmin, zmax):
    me = o.data
    uv = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        us = []
        for li in poly.loop_indices:
            v = me.vertices[me.loops[li].vertex_index].co
            us.append((math.atan2(v.y, v.x) / (2 * math.pi)) % 1.0)
        fix = max(us) - min(us) > 0.5
        for li, u in zip(poly.loop_indices, us):
            v = me.vertices[me.loops[li].vertex_index].co
            if fix and u < 0.5: u += 1.0
            uv.data[li].uv = (u * 3, (v.z - zmin) / (zmax - zmin) * 3)

BODY = [(0, 2), (10, 2.2), (17, 4), (21, 9), (22.5, 17), (21.5, 27), (19.5, 36), (17.5, 44), (13, 50), (0, 52)]

def body_r(z):
    z = z / mm
    for (r0, z0), (r1, z1) in zip(BODY, BODY[1:]):
        if z0 <= z <= z1:
            return (r0 + (r1 - r0) * (z - z0) / (z1 - z0)) * mm
    return 0.0

def build():
    random.seed(11)
    body_m = xk.image_mat("Grey wool felt", felt_tex((0.30, 0.31, 0.33), 1), rough=0.95)
    hat_m = xk.image_mat("Red wool felt", felt_tex((0.50, 0.035, 0.045), 2), rough=0.92)
    boot_m = xk.image_mat("Brown wool felt", felt_tex((0.18, 0.11, 0.07), 3), rough=0.95)
    nose_m = xk.mat("Nose felt", (0.72, 0.36, 0.30), rough=0.9, sheen=0.3)
    wool = xk.mat("Wool roving", (0.86, 0.84, 0.78), rough=0.95, sheen=1.0)
    wool2 = xk.mat("Wool roving shade", (0.76, 0.74, 0.69), rough=0.95, sheen=1.0)
    stitch = xk.mat("Seam thread", (0.40, 0.02, 0.03), rough=0.8)
    twine_r = xk.mat("Twine red", (0.55, 0.03, 0.04), rough=0.85)
    twine_w = xk.mat("Twine white", (0.85, 0.83, 0.78), rough=0.85)

    # --- body (stuffed felt cone)
    body = xk.lathe("Body", [(r * mm, z * mm) for r, z in BODY], body_m, segments=48)
    cyl_uv(body, 0, 0.052)
    # vertical side seams pinch (two panels sewn) -> subtle crease at x=0 back
    for v in body.data.vertices:
        a = math.atan2(v.co.y, v.co.x)
        d = abs(((a - math.pi / 2) + math.pi) % (2 * math.pi) - math.pi)
        if d < 0.2:
            k = 1 - 0.04 * (1 - d / 0.2)
            v.co.x *= k; v.co.y *= k

    # --- boots peeking out front
    for sx in (-1, 1):
        b = xk.prim("uv_sphere", f"Boot_{'L' if sx < 0 else 'R'}", boot_m, loc=(sx * 8.5 * mm, -16 * mm, 4.2 * mm),
                    scale=(6.2 * mm, 9.5 * mm, 4.4 * mm), radius=1.0, segments=24, ring_count=12)
        cyl_uv(b, -1, 1)
        # flatten the sole
        for v in b.data.vertices:
            if v.co.z < -0.82: v.co.z = -0.82 - (v.co.z + 0.82) * 0.15

    # --- hat: tall cone with a little flare at the brim, tip flops forward
    zb = 40.5
    hat_prof = [(0, zb + 2.5), (19.0, zb + 1.2), (22.8, zb), (23.6, zb + 1.2), (22.4, zb + 6), (20.2, zb + 14),
                (16.8, zb + 26), (12.6, zb + 40), (8.6, zb + 54), (5.2, zb + 67), (2.6, zb + 78), (0.9, zb + 85), (0, zb + 86.5)]
    hat = xk.lathe("Hat", [(r * mm, z * mm) for r, z in hat_prof], hat_m, segments=56)
    cyl_uv(hat, zb * mm, (zb + 86) * mm)
    # soft flop: the cone's centre line bends forward (-Y) along an arc, cross-sections stay perpendicular
    z_bend = (zb + 34) * mm
    L = (zb + 86.5) * mm - z_bend
    th_max = 1.35
    N = 200
    cl = [(0.0, 0.0, 0.0)]  # (s, y, z) along centreline
    y = z = 0.0
    for i in range(1, N + 1):
        s0 = L * i / N
        th = th_max * (s0 / L) ** 2
        y -= math.sin(th) * L / N; z += math.cos(th) * L / N
        cl.append((s0, y, z))
    for v in hat.data.vertices:
        if v.co.z > z_bend:
            s0 = v.co.z - z_bend
            i = min(int(s0 / L * N), N)
            _, cy, cz = cl[i]
            th = th_max * (s0 / L) ** 2
            ly = v.co.y
            v.co.y = cy + ly * math.cos(th)
            v.co.z = z_bend + cz + ly * math.sin(th)
    hat.data.update()
    # back seam: running stitches along the hat's back (+Y) generator
    pts = []
    me = hat.data
    back = [v.co.copy() for v in me.vertices if abs(math.atan2(v.co.y, v.co.x) - math.pi / 2) < 0.06]
    back.sort(key=lambda c: c.z)
    for c in back[1:-3]:
        n = Vector((c.x, c.y, 0)).normalized() if c.length > 0 else Vector((0, 1, 0))
        pts.append(tuple(c + n * 0.25 * mm))
    if len(pts) > 3:
        xk.tube("HatSeam", pts, 0.35 * mm, stitch, res=3, bevel_res=1)

    # --- nose: round felt ball tucked under the brim
    nose = xk.prim("uv_sphere", "Nose", nose_m, loc=(0, -21.5 * mm, 38.0 * mm), radius=6.8 * mm, segments=28, ring_count=14)

    # --- beard: individual wool locks hanging from under the brim, V-shaped
    beard_objs = []
    n_locks = 95
    for i in range(n_locks):
        a = -math.pi / 2 + random.uniform(-1.25, 1.25)        # front arc
        side = abs(a + math.pi / 2) / 1.25                    # 0 centre .. 1 sides
        layer = random.random()
        z0 = (zb - 0.5 - random.uniform(0, 3)) * mm
        z1 = (9 + 22 * side ** 1.4 + random.uniform(-3, 3)) * mm
        if abs(a + math.pi / 2) < 0.35 and z0 > 36 * mm:
            z0 = 35.5 * mm - random.uniform(0, 1.5) * mm       # start below the nose in the middle
        pts = []
        steps = 7
        wob = random.uniform(0, 6.28)
        for s in range(steps + 1):
            f = s / steps
            z = z0 + (z1 - z0) * f
            r = body_r(max(z, 3 * mm)) + (2.0 + 2.5 * layer + 2.5 * math.sin(math.pi * f) * (1 - side)) * mm
            aa = a + 0.08 * math.sin(f * 5 + wob) * (1 - 0.5 * f) + 0.15 * f * (-1 if a < -math.pi / 2 else 1) * -side
            pts.append((r * math.cos(aa), r * math.sin(aa), z))
        rad = random.uniform(0.9, 1.5) * mm * (1 - 0.3 * side)
        o = xk.tube(f"BeardLock_{i}", pts, rad, wool if random.random() > 0.3 else wool2, res=4, bevel_res=2)
        # taper the lock tip
        zz = [v.co.z for v in o.data.vertices]
        lo, hi = min(zz), max(zz)
        for v in o.data.vertices:
            f = (v.co.z - lo) / max(hi - lo, 1e-6)
            if f < 0.3:
                cen = Vector(pts[-1]) if True else None
                k = 0.35 + 0.65 * f / 0.3
                c = Vector((pts[-1][0], pts[-1][1], v.co.z))
                v.co = c + (v.co - c) * k
        beard_objs.append(o)
    # join locks into one mesh
    import bpy
    for ob in bpy.context.selected_objects: ob.select_set(False)
    for o in beard_objs: o.select_set(True)
    bpy.context.view_layer.objects.active = beard_objs[0]
    bpy.ops.object.join()
    beard = bpy.context.active_object; beard.name = "Beard"
    xk.shade_smooth(beard)

    # --- hanging loop of red/white baker's twine from the hat's highest point
    top = max(hat.data.vertices, key=lambda v: v.co.z).co.copy()
    for j, m in enumerate((twine_r, twine_w)):
        ph = j * math.pi
        pts = []
        for i in range(41):
            f = i / 40
            ang = f * 2 * math.pi
            x = 10 * mm * math.sin(ang) * 0.75
            z = top.z - 1.5 * mm + 38 * mm * (0.5 - 0.5 * math.cos(ang)) ** 0.8
            tw = ph + f * 2 * math.pi * 9
            pts.append((top.x + x + 0.45 * mm * math.cos(tw), top.y + 0.45 * mm * math.sin(tw), z))
        xk.tube(f"Twine_{j}", pts, 0.42 * mm, m, res=6, bevel_res=2)
    xk.prim("uv_sphere", "TwineKnot", twine_r, loc=(top.x, top.y, top.z + 0.3 * mm), radius=1.6 * mm, segments=12, ring_count=8)
