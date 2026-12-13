"""Christmas village accessory: frozen skating pond with skater figurines.
Reference: village scene accessories such as Lemax / Dept-56 'skating pond' pieces (oval resin base roughly
9 x 7 in, figurines about 2-2.25 in tall, 4 in Victorian lamp posts): sculpted snow base with a recessed glossy
ice pond scored with skate tracks, raised snow banks, flocked-look fir trees, a park bench and a gas-style lamp post,
hand-painted skaters in winter coats, scarves and hats on figure skates."""
import math, random
import bpy, bmesh
import numpy as np
from mathutils import Vector, Matrix
import xk

META = dict(name="Village Skating Pond", category="Christmas Village",
            real_size="232 x 172 mm oval base (about 9.1 x 6.8 in), 114 mm tall to the lamp finial; adult skaters 52 mm",
            description="Village accessory: sculpted snowy oval base with a recessed glossy ice pond scored with skate tracks, "
                        "raised snow banks, three snow-laden fir trees, a snow-covered slatted park bench, a Victorian lamp post "
                        "with glowing lantern and ladder bar, and three skaters on figure skates (woman with fur-trimmed coat and "
                        "outstretched arms, man in top hat skating hands-behind-back, child mid-glide) with knit hats and scarves.",
            reference="Generic Christmas village skating-pond accessory (Lemax/Dept-56 style scale, ~1:32 figures)")

RNG = random.Random(33)
Z0 = 0.0135           # nominal snow surface
ZI = 0.0085           # ice top surface
PC = (0.008, -0.004); PA, PB = 0.068, 0.046   # pond centre and semi-axes


# ------------------------------------------------------------------ helpers (self-contained)
def box(name, x0, x1, y0, y1, z0, z1, m=None):
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector(((x0 + x1) / 2 + v.co.x * (x1 - x0), (y0 + y1) / 2 + v.co.y * (y1 - y0), (z0 + z1) / 2 + v.co.z * (z1 - z0)))
    return xk.from_bmesh(name, bm, m, smooth=False)


def prism(name, pts, axis, a0, a1, m=None, smooth=False):
    """Extrude polygon pts=(u,v) (v = z). axis 'y': x=u, extruded along y. axis 'x': y=u, extruded along x."""
    bm = bmesh.new()
    P = (lambda u, v, w: (u, w, v)) if axis == 'y' else (lambda u, v, w: (w, u, v))
    f = [bm.verts.new(P(u, v, a0)) for u, v in pts]
    b = [bm.verts.new(P(u, v, a1)) for u, v in pts]
    bm.faces.new(f); bm.faces.new(list(reversed(b)))
    n = len(pts)
    for i in range(n):
        bm.faces.new((f[i], f[(i + 1) % n], b[(i + 1) % n], b[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m, smooth=smooth)


def arch(w, h, kind='gothic', n=10, cx=0.0, z=0.0):
    """Closed outline of an arched opening: width w, springing height h above z."""
    pts = [(cx - w / 2, z), (cx + w / 2, z), (cx + w / 2, z + h)]
    pts += arc_pts(w, h, kind, n, cx, z)[1:-1]
    pts += [(cx - w / 2, z + h)]
    return pts


def arc_pts(w, h, kind, n, cx, z):
    """Arc from right springing point over the top to the left springing point."""
    out = []
    if kind == 'round':
        r = w / 2
        for i in range(n + 1):
            a = math.pi * i / n
            out.append((cx + r * math.cos(a), z + h + r * math.sin(a)))
    else:  # equilateral gothic arch: two arcs of radius w
        for i in range(n + 1):  # right half: centre at left springer
            a = math.radians(60) * i / n
            out.append((cx - w / 2 + w * math.cos(a), z + h + w * math.sin(a)))
        for i in range(1, n + 1):
            a = math.radians(120) + math.radians(60) * i / n
            out.append((cx + w / 2 + w * math.cos(a), z + h + w * math.sin(a)))
    return out


def hood(w, h, kind, t, cx, z, drop=0.003, n=10):
    """U-shaped label moulding polygon hugging the arch (outer offset t)."""
    outer = arc_pts(w + 2 * t, h, kind, n, cx, z)
    inner = arc_pts(w, h, kind, n, cx, z)
    return [(cx + w / 2 + t, z + h - drop)] + outer + [(cx - w / 2 - t, z + h - drop), (cx - w / 2, z + h - drop)] \
        + list(reversed(inner)) + [(cx + w / 2, z + h - drop)]


def cut(t, c):
    md = t.modifiers.new("Cut", 'BOOLEAN'); md.operation = 'DIFFERENCE'; md.object = c; md.solver = 'EXACT'
    bpy.context.view_layer.objects.active = t
    bpy.ops.object.modifier_apply(modifier=md.name)
    bpy.data.objects.remove(c, do_unlink=True)


def planar_uv(o, s):
    """Per-face planar UVs in metres / s (horizontal tangent + up-slope tangent)."""
    me = o.data
    if not me.uv_layers: me.uv_layers.new(name="UVMap")
    uvl = me.uv_layers.active.data
    mw = o.matrix_world
    for p in me.polygons:
        n = p.normal
        if abs(n.z) > 0.9: t1 = Vector((1, 0, 0))
        else: t1 = Vector((0, 0, 1)).cross(n).normalized()
        t2 = n.cross(t1).normalized()
        for li in p.loop_indices:
            co = mw @ me.vertices[me.loops[li].vertex_index].co
            uvl[li].uv = (co.dot(t1) / s, co.dot(t2) / s)


def noise1(x, seed, amp=1.0):
    r = random.Random(seed)
    s = 0
    for k in range(4):
        f = (k + 1) * 1.9 * r.uniform(0.8, 1.2); ph = r.uniform(0, 6.28)
        s += math.sin(x * f + ph) / (k + 1)
    return s * amp / 1.6


def glow_mat(name, rgba, strength):
    h, w = rgba.shape[:2]
    img = bpy.data.images.new(name + "_img", w, h, alpha=True)
    img.pixels.foreach_set(np.ascontiguousarray(rgba, dtype=np.float32).ravel()); img.pack()
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; b = nt.nodes.get("Principled BSDF")
    t = nt.nodes.new("ShaderNodeTexImage"); t.image = img
    nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
    nt.links.new(t.outputs["Color"], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = strength
    b.inputs["Roughness"].default_value = 0.15
    return m


def snow_sheet(name, origin, eu, ev, en, L, Ls, thick, seed, m, hang=0.004, nu=36, nv=9):
    """Glazed snow layer lying on a roof plane. origin = ridge centre on roof top surface,
    eu along ridge, ev down-slope, en outward normal. Ls = slope length to the eave edge.
    The lower edge wanders and curls over the eave; thickness tapers at the borders."""
    origin, eu, ev, en = Vector(origin), Vector(eu), Vector(ev), Vector(en)
    bm = bmesh.new(); top = []; bot = []
    for i in range(nu + 1):
        u = -L / 2 + L * i / nu
        vmax = Ls + hang * (0.55 + 0.45 * noise1(u * 260, seed))
        rt, rb = [], []
        for j in range(nv + 1):
            v = vmax * (j / nv) ** 0.8
            edge = min(1.0, (L / 2 - abs(u)) / 0.004, (vmax - v) / 0.004 + 0.25)
            th = thick * (0.85 + 0.3 * noise1(u * 300 + v * 170, seed + 3)) * (0.35 + 0.65 * max(0, edge))
            over = max(0.0, v - Ls)
            p = origin + eu * u + ev * v - en * (over * 1.1 + over * over * 60)
            rb.append(bm.verts.new(p + en * 0.0003))
            rt.append(bm.verts.new(p + en * (0.0003 + th)))
        top.append(rt); bot.append(rb)
    for i in range(nu):
        for j in range(nv):
            bm.faces.new((top[i][j], top[i + 1][j], top[i + 1][j + 1], top[i][j + 1]))
            bm.faces.new((bot[i][j], bot[i][j + 1], bot[i + 1][j + 1], bot[i + 1][j]))
    for i in range(nu):
        for g in (0, nv):
            bm.faces.new((top[i][g], bot[i][g], bot[i + 1][g], top[i + 1][g]))
    for j in range(nv):
        for g in (0, nu):
            bm.faces.new((top[g][j], top[g][j + 1], bot[g][j + 1], bot[g][j]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, m)
    xk.subsurf(o, 1)
    # icicle drips along the eave
    edge_pts = []
    for k in range(int(L / 0.009)):
        u = -L / 2 + 0.004 + (L - 0.008) * (k + RNG.uniform(0.2, 0.8)) / int(L / 0.009)
        vmax = Ls + hang * (0.55 + 0.45 * noise1(u * 260, seed))
        over = vmax - Ls
        p = origin + eu * u + ev * vmax - en * (over * 1.1 + over * over * 60) + en * 0.0008
        edge_pts.append(p)
    return o, edge_pts


def icicles(name, pts, m, lmin=0.003, lmax=0.008, r=0.0011):
    objs = []
    for k, p in enumerate(pts):
        l = RNG.uniform(lmin, lmax)
        prof = [(0, -l), (r * 0.35, -l * 0.7), (r * 0.8, -l * 0.3), (r, -0.0005), (r * 0.7, 0.0006), (0, 0.0009)]
        o = xk.lathe(f"{name}{k}", prof, m, segments=10)
        o.location = p
        objs.append(o)
    return objs


def lump(name, loc, rx, ry, rz, m):
    o = xk.prim("uv_sphere", name, m, loc=loc, segments=20, ring_count=10, radius=1)
    o.scale = (rx, ry, rz)
    return o


def fir_tree(name, x, y, z, h, rad, green, snow, trunk):
    xk.prim("cylinder", name + "_trunk", trunk, loc=(x, y, z + h * 0.06), radius=rad * 0.14, depth=h * 0.14, vertices=12)
    tiers = 4
    for t in range(tiers):
        zb = z + h * (0.1 + 0.21 * t); zt = zb + h * (0.42 - 0.04 * t)
        r = rad * (1.0 - 0.2 * t)
        prof = [(0, zb + 0.002), (r * 0.6, zb + 0.0005), (r, zb), (r * 0.55, zb + (zt - zb) * 0.45), (0, zt)]
        o = xk.lathe(f"{name}_t{t}", prof, green, segments=24)
        for v in o.data.vertices:  # drooping branch tips
            rr = math.hypot(v.co.x, v.co.y)
            if rr > r * 0.8:
                a = math.atan2(v.co.y, v.co.x)
                v.co.z -= 0.0012 * (0.5 + 0.5 * math.cos(a * 9 + t))
        o.location = (x, y, 0)
        # snow resting on the upper face of each tier (follows the surface, 0.5 mm clearance underneath)
        mid = zb + (zt - zb) * 0.45
        def zup(rr):
            return zt + (mid - zt) * rr / (r * 0.55) if rr <= r * 0.55 else mid + (zb - mid) * (rr - r * 0.55) / (r * 0.45)
        rs = [r * 0.64 * k / 6 for k in range(1, 7)]
        outer = [(rr, zup(rr) + 0.0013 - 0.0006 * rr / r) for rr in rs]
        inner = [(rr, zup(rr) + 0.0003) for rr in reversed(rs[:-1])]
        sp = [(0, zt + 0.0018)] + outer + [(rs[-1] + 0.0004, zup(rs[-1]) + 0.0002)] + inner + [(0, zt + 0.0003)]
        s = xk.lathe(f"{name}_s{t}", sp, snow, segments=24)
        for v in s.data.vertices:
            rr = math.hypot(v.co.x, v.co.y)
            if rr > r * 0.5:
                a = math.atan2(v.co.y, v.co.x)
                v.co.z += 0.0012 * math.sin(a * 5 + t * 2) * (rr / r)
        s.location = (x, y, 0)


def lamp_post(name, x, y, z, h, iron, glow, snow):
    bo = xk.lathe(name + "_base", [(0.004, z), (0.0035, z + 0.002), (0.0018, z + 0.004), (0.0012, z + 0.006), (0, z + 0.006)], iron, segments=16)
    bo.location = (x, y, 0)
    xk.prim("cylinder", name + "_pole", iron, loc=(x, y, z + h * 0.45), radius=0.0009, depth=h * 0.85, vertices=12)
    zl = z + h * 0.86
    # lantern: glass box, iron frame posts, pyramidal cap and finial
    box(name + "_glass", x - 0.0028, x + 0.0028, y - 0.0028, y + 0.0028, zl, zl + 0.0075, glow)
    box(name + "_floor", x - 0.0033, x + 0.0033, y - 0.0033, y + 0.0033, zl - 0.0008, zl, iron)
    for sx in (-1, 1):
        for sy in (-1, 1):
            box(name + f"_p{sx}{sy}", x + sx * 0.0029 - 0.00045, x + sx * 0.0029 + 0.00045,
                y + sy * 0.0029 - 0.00045, y + sy * 0.0029 + 0.00045, zl, zl + 0.0075, iron)
    c = xk.prim("cone", name + "_cap", iron, loc=(x, y, zl + 0.0075 + 0.002), radius1=0.0048, radius2=0.0006, depth=0.004, vertices=4,
                rot=(0, 0, math.pi / 4))
    lump(name + "_capsnow", (x, y, zl + 0.0075 + 0.0028), 0.0034, 0.0034, 0.0016, snow)
    xk.prim("uv_sphere", name + "_fin", iron, loc=(x, y, zl + 0.0075 + 0.0048), radius=0.0009, segments=10, ring_count=6)


# ------------------------------------------------------------------ pond shape
def pmod(th):
    return 1 + 0.07 * math.sin(3 * th + 0.7) + 0.04 * math.sin(5 * th + 2.0)


def pond_q(x, y):
    dx, dy = (x - PC[0]) / PA, (y - PC[1]) / PB
    return math.hypot(dx, dy) / pmod(math.atan2(dy, dx))


def snow_h(x, y):
    n = (math.sin(x * 140 + 1.3) * math.sin(y * 170 + 0.4) + 0.6 * math.sin(x * 310 + y * 260 + 2.1)
         + 0.4 * math.sin(x * 520 - y * 450))
    return Z0 + 0.0011 * n


def height(x, y):
    q = pond_q(x, y)
    if q < 1.0: return ZI - 0.0012
    s = snow_h(x, y)
    if q < 1.3:
        t = (q - 1.0) / 0.3
        sm = t * t * (3 - 2 * t)
        crest = 0.0018 * math.sin(math.pi * min(1, t * 1.15))
        return (ZI - 0.0004) + (s - ZI + 0.0004) * sm + crest
    return s


def base_mesh(name, A, B, m):
    """Sculpted oval base: heightfield top (snow + bank + pond recess), rounded rim, flat bottom."""
    nr, na = 46, 128
    bm = bmesh.new()
    rings = []
    rads = [k / nr * 0.955 for k in range(1, nr + 1)]
    for rn in rads:
        ring = []
        for i in range(na):
            a = 2 * math.pi * i / na
            x, y = A * rn * math.cos(a), B * rn * math.sin(a)
            ring.append(bm.verts.new((x, y, height(x, y))))
        rings.append(ring)
    # rounded rim then vertical skirt
    for rn, dz in ((0.975, -0.0012), (0.99, -0.0035), (1.0, -0.0075), (1.0, None)):
        ring = []
        for i in range(na):
            a = 2 * math.pi * i / na
            x, y = A * rn * math.cos(a), B * rn * math.sin(a)
            xs, ys = A * 0.955 * math.cos(a), B * 0.955 * math.sin(a)
            z = 0.0 if dz is None else height(xs, ys) + dz
            ring.append(bm.verts.new((x, y, z)))
        rings.append(ring)
    c = bm.verts.new((0, 0, height(0, 0)))
    for i in range(na):
        bm.faces.new((c, rings[0][i], rings[0][(i + 1) % na]))
    for r0, r1 in zip(rings, rings[1:]):
        for i in range(na):
            bm.faces.new((r0[i], r1[i], r1[(i + 1) % na], r0[(i + 1) % na]))
    bm.faces.new(list(reversed(rings[-1])))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m)


def tex_ice(n=512, s=0.2):
    """Ice: pale blue-grey, frosted near the banks, criss-crossed by scored skate tracks (whitish arcs)."""
    r = np.random.default_rng(2)
    yy, xx = np.mgrid[0:n, 0:n] / n
    u = ((xx + 0.5) % 1.0 - 0.5) * s; v = ((yy + 0.5) % 1.0 - 0.5) * s    # metres, centred on world 0
    img = np.zeros((n, n, 4), np.float32); img[..., 3] = 1
    dx, dy = (u - PC[0]) / PA, (v - PC[1]) / PB
    q = np.hypot(dx, dy) / (1 + 0.07 * np.sin(3 * np.arctan2(dy, dx) + 0.7) + 0.04 * np.sin(5 * np.arctan2(dy, dx) + 2.0))
    frost = np.clip((q - 0.7) / 0.35, 0, 1) ** 2
    base = np.array([0.55, 0.72, 0.86])
    for c in range(3):
        img[..., c] = base[c] * (1 - frost) + 0.9 * frost
    tracks = np.zeros((n, n), np.float32)
    for k in range(26):  # elliptical skating loops around the pond
        cx = PC[0] + r.normal(0, 0.008); cy = PC[1] + r.normal(0, 0.006)
        a = r.uniform(0.25, 0.85) * PA; b = a * PB / PA * r.uniform(0.85, 1.15)
        rot = r.uniform(-0.3, 0.3)
        X = (u - cx) * math.cos(rot) + (v - cy) * math.sin(rot); Y = -(u - cx) * math.sin(rot) + (v - cy) * math.cos(rot)
        d = np.abs(np.hypot(X / a, Y / b) - 1) * a
        tracks = np.maximum(tracks, np.clip(1 - d / 0.00045, 0, 1) * r.uniform(0.25, 0.6))
    for k in range(12):  # straight glides
        p = np.array([r.uniform(-0.05, 0.06), r.uniform(-0.035, 0.03)]); ang = r.uniform(0, math.pi)
        dvec = np.array([math.cos(ang), math.sin(ang)]); L = r.uniform(0.02, 0.05)
        t = np.clip((u - p[0]) * dvec[0] + (v - p[1]) * dvec[1], 0, L)
        d = np.hypot(u - p[0] - t * dvec[0], v - p[1] - t * dvec[1])
        tracks = np.maximum(tracks, np.clip(1 - d / 0.0004, 0, 1) * r.uniform(0.2, 0.45))
    for c in range(3):
        img[..., c] = img[..., c] * (1 - tracks) + 0.95 * tracks
    return np.clip(img, 0, 1)


# ------------------------------------------------------------------ props
def victorian_lamp(name, x, y, z, iron, glow, snow):
    k = 1.0
    b = xk.lathe(name + "_plinth", [(0.0062, z - 0.001), (0.0062, z + 0.002), (0.0052, z + 0.0035), (0.0034, z + 0.006),
                                    (0.0028, z + 0.009), (0.0034, z + 0.0105), (0.0024, z + 0.0115), (0, z + 0.0115)], iron, segments=24)
    col = xk.lathe(name + "_column", [(0.0022, z + 0.011), (0.0021, z + 0.06), (0.0016, z + 0.075), (0, z + 0.075)], iron, segments=32, cap=True)
    for v in col.data.vertices:  # fluting
        rr = math.hypot(v.co.x, v.co.y)
        if rr > 1e-5:
            a = math.atan2(v.co.y, v.co.x); f = 1 - 0.08 * max(0, math.cos(a * 8)) ** 2
            v.co.x *= f; v.co.y *= f
    rings = [xk.lathe(name + f"_collar{i}", [(0.003, z + zc - 0.001), (0.003, z + zc + 0.001), (0, z + zc + 0.001)], iron, segments=24)
             for i, zc in enumerate((0.028, 0.062, 0.0745))]
    zl = z + 0.077
    # ladder bar with ball ends
    lb = box(name + "_ladderbar", -0.0065, 0.0065, -0.0005, 0.0005, zl - 0.0072, zl - 0.0062, iron)
    balls = [xk.prim("uv_sphere", name + f"_lbball{s}", iron, loc=(s * 0.0067, 0, zl - 0.0067), radius=0.0008, segments=10, ring_count=6)
             for s in (-1, 1)]
    # tapered square lantern (wider at top), glass + corner bars + pyramid cap + finial
    lg = xk.lathe(name + "_glass", [(0.0034, zl + 0.0015), (0.0058, zl + 0.0125), (0, zl + 0.0125)], glow, segments=4)
    lb2 = xk.lathe(name + "_bottom", [(0.0018, zl - 0.0005), (0.0036, zl + 0.0012), (0.0036, zl + 0.0018), (0, zl + 0.0018)], iron, segments=4)
    corners = []
    for i in range(4):
        a = math.pi / 2 * i
        corners.append(xk.tube(name + f"_bar{i}", [(0.0036 * math.cos(a), 0.0036 * math.sin(a), zl + 0.0015),
                                                  (0.0060 * math.cos(a), 0.0060 * math.sin(a), zl + 0.0125)], 0.0004, iron, res=2, bevel_res=1))
    cap = xk.lathe(name + "_cap", [(0.0072, zl + 0.0122), (0.0072, zl + 0.0135), (0.0045, zl + 0.017), (0.0012, zl + 0.0205), (0, zl + 0.0205)],
                   iron, segments=4)
    fin = xk.prim("uv_sphere", name + "_finial", iron, loc=(0, 0, zl + 0.0222), radius=0.0013, segments=12, ring_count=8)
    sn = xk.lathe(name + "_capsnow", [(0.0068, zl + 0.0137), (0.0058, zl + 0.0158), (0.0038, zl + 0.0185), (0.0015, zl + 0.0207),
                                      (0, zl + 0.021), (0, zl + 0.0185), (0.0044, zl + 0.0166), (0.0066, zl + 0.0134)], snow, segments=4)
    for o in [lg, lb2, cap, sn] + corners:
        o.rotation_euler.z = math.pi / 4 if o not in corners else 0
    for o in corners:
        o.data.transform(Matrix.Rotation(math.pi / 4, 4, 'Z'))
    for o in [b, col, lb, fin, lg, lb2, cap, sn] + rings + balls + corners:
        o.location.x += x; o.location.y += y


def bench(name, x, y, rot, wood, iron, snow):
    objs = []
    L, D, HS = 0.038, 0.011, 0.0135
    for s in (-1, 1):  # cast iron end frames
        ex = s * (L / 2 - 0.003)
        objs.append(box(f"{name}_legF{s}", ex - 0.0007, ex + 0.0007, -D / 2, -D / 2 + 0.0014, Z0 - 0.002, HS, iron))
        objs.append(xk.tube(f"{name}_legB{s}", [(ex, D / 2 - 0.001, Z0 - 0.002), (ex, D / 2 - 0.0025, HS), (ex, D / 2 + 0.0005, HS + 0.011)], 0.0007, iron, res=6, bevel_res=2))
        objs.append(xk.tube(f"{name}_arm{s}", [(ex, -D / 2 + 0.0007, HS - 0.0005), (ex, -D / 2 + 0.0012, HS + 0.0055),
                                              (ex, D / 2 - 0.002, HS + 0.006)], 0.0007, iron, res=6, bevel_res=2))
    for i in range(4):  # seat slats
        yy = -D / 2 + 0.0018 + i * (D - 0.0032) / 3
        o = box(f"{name}_seat{i}", -L / 2, L / 2, yy - 0.0011, yy + 0.0011, HS, HS + 0.0012, wood); xk.bevel(o, 0.0003, 1); objs.append(o)
    for i in range(3):  # back slats, reclined
        zz = HS + 0.004 + i * 0.0028
        o = box(f"{name}_back{i}", -L / 2, L / 2, -0.0006, 0.0006, -0.0011, 0.0011, wood); xk.bevel(o, 0.0003, 1)
        o.location = (0, D / 2 - 0.0018 + (zz - HS) * 0.25, zz); o.rotation_euler.x = math.radians(-14); objs.append(o)
    objs.append(lump(f"{name}_seatsnow", (0.002, 0, HS + 0.0014), L / 2 - 0.004, D / 2 - 0.0012, 0.0016, snow))
    objs.append(lump(f"{name}_backsnow", (0, D / 2 - 0.0018 + 0.0028 * 2 * 0.25 + 0.0005, HS + 0.0108), L / 2 - 0.006, 0.0014, 0.0009, snow))
    bpy.context.view_layer.update()
    M = Matrix.Translation((x, y, 0)) @ Matrix.Rotation(rot, 4, 'Z')
    for o in objs:
        o.matrix_world = M @ o.matrix_world


def skater(name, x, y, z, rot, H, coat_c, trim_c, hat, scarf_c, legs_c, pose, mats):
    """Hand-painted village figurine on figure skates, built facing -Y with feet on z=0, then placed."""
    k = H / 0.052
    before = set(bpy.data.objects)
    skin, boot, blade, dark, white = mats
    coat = xk.mat(name + " coat", coat_c, rough=0.4, coat=0.5)
    trimm = xk.mat(name + " trim", trim_c, rough=0.5, coat=0.3)
    scarf = xk.mat(name + " scarf", scarf_c, rough=0.55, coat=0.2)
    legm = xk.mat(name + " legs", legs_c, rough=0.45, coat=0.4)

    def skate(nm, pos, pitch):
        parts = [box(nm + "_boot", -0.0016 * k, 0.0016 * k, -0.0036 * k, 0.0026 * k, 0.0013 * k, 0.0042 * k, boot),
                 xk.prim("cylinder", nm + "_cuff", boot, loc=(0, 0.0006 * k, 0.0052 * k), radius=0.0016 * k, depth=0.0026 * k, vertices=16),
                 box(nm + "_blade", -0.00022 * k, 0.00022 * k, -0.0046 * k, 0.0034 * k, 0.0001 * k, 0.0014 * k, blade),
                 box(nm + "_heel", -0.0005 * k, 0.0005 * k, 0.0014 * k, 0.0024 * k, 0.0012 * k, 0.0016 * k, blade)]
        xk.bevel(parts[0], 0.0006 * k, 2, 50)
        tip = xk.tube(nm + "_curl", [(0, -0.0044 * k, 0.0003 * k), (0, -0.0051 * k, 0.0009 * k), (0, -0.0047 * k, 0.0015 * k)],
                      0.00022 * k, blade, res=4, bevel_res=1)
        parts.append(tip)
        bpy.context.view_layer.update()
        Mk = Matrix.Translation(pos) @ Matrix.Rotation(pitch, 4, 'X')
        for p in parts: p.matrix_world = Mk @ p.matrix_world

    # legs + skates
    stand = Vector((-0.0021 * k, 0, 0))
    if pose == "glide_back":
        free = Vector((0.0024 * k, 0.012 * k, 0.0055 * k)); fp = math.radians(-12)
    elif pose == "lunge":
        free = Vector((0.0028 * k, 0.009 * k, 0.0012 * k)); fp = math.radians(-6)
    else:
        free = Vector((0.0022 * k, 0.0015 * k, 0.0)); fp = 0.0
    skate("SkL", stand, 0.0); skate("SkR", free, fp)
    hip_z = 0.022 * k
    for nm, f in (("L", stand), ("R", free)):
        hip = Vector((math.copysign(0.0021 * k, f.x), 0.0006 * k, hip_z))
        ank = f + Vector((0, 0.0006 * k, 0.0055 * k))
        knee = (hip + ank) / 2 + Vector((0, -0.0012 * k, 0))
        xk.tube(f"{name}_leg{nm}", [tuple(hip), tuple(knee), tuple(ank)], 0.0019 * k, legm, res=6, bevel_res=3)
    # coat body (oval section), hem trim, buttons
    hem = {"woman": 0.0125, "man": 0.0165, "child": 0.019}[hat[0]] * k
    flare = {"woman": 0.0078, "man": 0.0064, "child": 0.0062}[hat[0]] * k
    prof = [(flare, hem), ((flare + 0.0054 * k) / 2, hem + (0.027 * k - hem) * 0.5), (0.0049 * k, 0.027 * k), (0.0057 * k, 0.033 * k),
            (0.0054 * k, 0.0385 * k), (0.0038 * k, 0.0405 * k), (0.0021 * k, 0.0415 * k), (0, 0.042 * k)]
    body = xk.lathe(name + "_coat", prof, coat, segments=28)
    for v in body.data.vertices: v.co.y *= 0.8
    if hat[0] == "woman":
        t = xk.prim("torus", name + "_furhem", trimm, loc=(0, 0, hem + 0.0006 * k), major_radius=flare - 0.0002 * k, minor_radius=0.0011 * k,
                    major_segments=32, minor_segments=8)
        t.scale = (1, 0.8, 1)
        c = xk.prim("torus", name + "_furcuffs", trimm, loc=(0, 0.0004 * k, 0.0405 * k), major_radius=0.0028 * k, minor_radius=0.0009 * k,
                    major_segments=20, minor_segments=6)
    else:
        bx = xk.prim("cube", name + "_belt", trimm, loc=(0, 0, 0.0272 * k), scale=(0.0052 * k, 0.0042 * k, 0.0009 * k))
        for i in range(3):
            zz = 0.03 * k + i * 0.0035 * k
            r_ = 0.0051 * k + (0.0006 * k if i else 0)
            xk.prim("uv_sphere", f"{name}_btn{i}", dark, loc=(0, -r_ * 0.8 - 0.0002 * k, zz), radius=0.00045 * k, segments=8, ring_count=5)
    # arms with mittens/gloves
    sh = {s: Vector((s * 0.0052 * k, 0.0002 * k, 0.0378 * k)) for s in (-1, 1)}
    arms = {}
    if pose == "glide_back":   # arms out for balance
        for s in (-1, 1): arms[s] = (Vector((s * 0.0105 * k, -0.0012 * k, 0.0335 * k)), Vector((s * 0.0155 * k, -0.0026 * k, 0.0318 * k)))
    elif pose == "lunge":      # hands clasped behind the back
        for s in (-1, 1): arms[s] = (Vector((s * 0.0064 * k, 0.0042 * k, 0.0305 * k)), Vector((s * 0.0012 * k, 0.0058 * k, 0.0262 * k)))
    else:                      # child: one arm waving, one out front
        arms[-1] = (Vector((-0.0095 * k, -0.002 * k, 0.0405 * k)), Vector((-0.0112 * k, -0.0025 * k, 0.0478 * k)))
        arms[1] = (Vector((0.0085 * k, -0.0045 * k, 0.034 * k)), Vector((0.0098 * k, -0.0088 * k, 0.0335 * k)))
    for s in (-1, 1):
        e, h = arms[s]
        xk.tube(f"{name}_arm{s}", [tuple(sh[s]), tuple(e), tuple(h)], 0.0015 * k, coat, res=6, bevel_res=3)
        xk.prim("uv_sphere", f"{name}_mitt{s}", trimm if hat[0] != "woman" else scarf, loc=tuple(h), radius=0.0015 * k, segments=12, ring_count=8)
    # head and painted face
    hz = 0.0465 * k
    xk.prim("cylinder", name + "_neck", skin, loc=(0, 0, 0.0425 * k), radius=0.0015 * k, depth=0.003 * k, vertices=12)
    xk.prim("uv_sphere", name + "_head", skin, loc=(0, 0, hz), radius=0.0042 * k, segments=24, ring_count=14)
    xk.prim("uv_sphere", name + "_nose", skin, loc=(0, -0.0042 * k, hz - 0.0004 * k), radius=0.0006 * k, segments=8, ring_count=5)
    for s in (-1, 1):
        xk.prim("uv_sphere", f"{name}_eye{s}", dark, loc=(s * 0.0015 * k, -0.0038 * k, hz + 0.0006 * k), radius=0.00042 * k, segments=8, ring_count=5)
        ck = xk.prim("uv_sphere", f"{name}_cheek{s}", xk.mat("Rosy cheek", (0.9, 0.45, 0.42), rough=0.5), loc=(s * 0.0022 * k, -0.0033 * k, hz - 0.0008 * k),
                     radius=0.0009 * k, segments=8, ring_count=5)
        ck.scale = (1, 0.5, 0.8)
    # hats
    if hat[1] == "tophat":
        xk.prim("cylinder", name + "_brim", dark, loc=(0, 0, hz + 0.003 * k), radius=0.0062 * k, depth=0.0006 * k, vertices=28)
        xk.prim("cylinder", name + "_crown", dark, loc=(0, 0, hz + 0.0066 * k), radius=0.0038 * k, depth=0.0068 * k, vertices=28)
        xk.prim("cylinder", name + "_band", trimm, loc=(0, 0, hz + 0.0042 * k), radius=0.00385 * k, depth=0.0014 * k, vertices=28)
        xk.prim("uv_sphere", name + "_hair", xk.mat("Hair grey-brown", (0.25, 0.18, 0.12), rough=0.6), loc=(0, 0.0012 * k, hz + 0.0006 * k),
                radius=0.0042 * k, segments=16, ring_count=10).scale = (1.03, 1.0, 0.85)
    else:
        hm = scarf
        xk.lathe(name + "_beanie", [(0.0045 * k, hz + 0.0008 * k), (0.0045 * k, hz + 0.0022 * k), (0.004 * k, hz + 0.0042 * k),
                                    (0.0024 * k, hz + 0.0058 * k), (0, hz + 0.0063 * k)], hm, segments=24).location = (0, 0, 0)
        xk.prim("torus", name + "_cuff", hm, loc=(0, 0, hz + 0.0012 * k), major_radius=0.0044 * k, minor_radius=0.0009 * k, major_segments=24, minor_segments=6)
        xk.prim("uv_sphere", name + "_pompom", white, loc=(0, 0, hz + 0.0071 * k), radius=0.0016 * k, segments=12, ring_count=8)
        if hat[0] == "woman":
            hair = xk.mat("Hair auburn", (0.35, 0.12, 0.05), rough=0.55)
            xk.prim("uv_sphere", name + "_bun", hair, loc=(0, 0.0039 * k, hz - 0.0006 * k), radius=0.0021 * k, segments=12, ring_count=8)
            for s in (-1, 1):
                xk.prim("uv_sphere", f"{name}_hairside{s}", hair, loc=(s * 0.0033 * k, 0.0012 * k, hz - 0.0002 * k), radius=0.0018 * k,
                        segments=10, ring_count=6).scale = (0.7, 1.2, 1.3)
    # knitted scarf: wrap + two tails streaming behind
    xk.prim("torus", name + "_scarf", scarf, loc=(0, 0, 0.0412 * k), major_radius=0.0027 * k, minor_radius=0.0012 * k, major_segments=24, minor_segments=8)
    for i, (sx, zz) in enumerate(((0.0017, 0.0405), (0.0008, 0.0398))):
        xk.tube(f"{name}_tail{i}", [(sx * k, -0.0022 * k, zz * k), ((sx + 0.002) * k, 0.003 * k, (zz - 0.0012) * k),
                                    ((sx + 0.0032) * k, (0.0085 + i * 0.002) * k, (zz - 0.0005 - i * 0.002) * k)], 0.0007 * k, scarf, res=6, bevel_res=2)
    bpy.context.view_layer.update()
    new = [o for o in bpy.data.objects if o not in before]
    M = Matrix.Translation((x, y, z)) @ Matrix.Rotation(rot, 4, 'Z')
    for o in new:
        o.matrix_world = M @ o.matrix_world


# ------------------------------------------------------------------ build
def build():
    snow = xk.mat("Glazed snow", (0.93, 0.95, 0.98), rough=0.35, coat=0.4)
    ice = xk.image_mat("Pond ice", tex_ice(), rough=0.05, coat=1.0)
    green = xk.mat("Fir green glaze", (0.04, 0.2, 0.09), rough=0.35, coat=0.6)
    bark = xk.mat("Bark brown", (0.22, 0.12, 0.06), rough=0.5, coat=0.3)
    iron = xk.mat("Black iron paint", (0.03, 0.03, 0.035), rough=0.35, metal=0.3, coat=0.4)
    warm = xk.mat("Lamp glow", (1.0, 0.8, 0.45), rough=0.2, emit=(1.0, 0.72, 0.35), emit_strength=6.0)
    wood = xk.mat("Bench slat green", (0.08, 0.2, 0.12), rough=0.4, coat=0.4)
    skin = xk.mat("Painted skin", (0.9, 0.68, 0.55), rough=0.45, coat=0.4)
    boot = xk.mat("Skate boot white", (0.92, 0.9, 0.86), rough=0.35, coat=0.6)
    blade = xk.mat("Steel blade", (0.8, 0.8, 0.82), rough=0.2, metal=1.0)
    dark = xk.mat("Painted black", (0.02, 0.02, 0.025), rough=0.35, coat=0.6)
    white = xk.mat("Wool white", (0.9, 0.9, 0.88), rough=0.7)

    base_mesh("Snow base", 0.116, 0.086, snow)
    # ice sheet: slab following the pond outline, tucked under the bank
    pts = []
    for i in range(96):
        th = 2 * math.pi * i / 96; r = 1.06 * pmod(th)
        pts.append((PC[0] + PA * r * math.cos(th), PC[1] + PB * r * math.sin(th)))
    bm = bmesh.new()
    top = [bm.verts.new((x, y, ZI)) for x, y in pts]; bot = [bm.verts.new((x, y, ZI - 0.0025)) for x, y in pts]
    bm.faces.new(top); bm.faces.new(list(reversed(bot)))
    for i in range(len(pts)):
        j = (i + 1) % len(pts); bm.faces.new((top[i], bot[i], bot[j], top[j]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    ic = xk.from_bmesh("Ice", bm, ice, smooth=False)
    planar_uv(ic, 0.2)
    # snow clumps pushed up along the bank
    for i in range(30):
        th = RNG.uniform(0, 2 * math.pi); r = pmod(th) * RNG.uniform(1.12, 1.22)
        x, y = PC[0] + PA * r * math.cos(th), PC[1] + PB * r * math.sin(th)
        if (x / 0.116) ** 2 + (y / 0.086) ** 2 > 0.8: continue
        lump(f"Bank clump{i}", (x, y, height(x, y) - 0.0008), RNG.uniform(0.004, 0.008), RNG.uniform(0.003, 0.006), RNG.uniform(0.0015, 0.0028), snow)

    fir_tree("FirA", -0.085, 0.042, height(-0.085, 0.042) - 0.001, 0.072, 0.0125, green, snow, bark)
    fir_tree("FirB", -0.058, 0.064, height(-0.058, 0.064) - 0.001, 0.05, 0.0092, green, snow, bark)
    fir_tree("FirC", 0.088, 0.038, height(0.088, 0.038) - 0.001, 0.06, 0.011, green, snow, bark)
    victorian_lamp("Lamp", 0.07, -0.058, height(0.07, -0.058) - 0.0005, iron, warm, snow)
    bench("Bench", -0.03, 0.066, 0.0, wood, iron, snow)

    mats = (skin, boot, blade, dark, white)
    skater("Woman", -0.03, 0.0, ZI, 0.45, 0.052, (0.55, 0.04, 0.06), (0.93, 0.91, 0.86), ("woman", "beanie"), (0.92, 0.9, 0.85),
           (0.12, 0.08, 0.1), "glide_back", mats)
    skater("Man", 0.04, 0.014, ZI, 0.1, 0.054, (0.07, 0.14, 0.3), (0.12, 0.1, 0.08), ("man", "tophat"), (0.7, 0.05, 0.05),
           (0.15, 0.15, 0.17), "lunge", mats)
    skater("Child", 0.016, -0.03, ZI, 1.15, 0.036, (0.1, 0.38, 0.2), (0.85, 0.75, 0.2), ("child", "beanie"), (0.85, 0.12, 0.1),
           (0.3, 0.22, 0.15), "wave", mats)

    bpy.context.view_layer.update()
    mn, mx = xk._bounds()
    off = Vector(((mn.x + mx.x) / 2, (mn.y + mx.y) / 2, mn.z))
    for o in bpy.context.scene.objects:
        if o.parent is None: o.location -= off
