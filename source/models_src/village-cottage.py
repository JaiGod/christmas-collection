"""Collectible lighted porcelain Christmas village cottage (Tudor / half-timbered English style).
Reference: lighted village cottages (Lemax Caddington, Dept-56 Dickens/Snow Village style, typically 6-7 in tall,
5-7 in wide): hollow hand-painted porcelain lit by a C7 bulb through a round hole in the back wall; brick ground
floor, jettied half-timbered upper storey (dark oak studs, rails and diagonal braces on white plaster), steep gable
roof under thick glazed snow with icicles, external brick chimney with pots, leaded diamond-pane windows glowing
amber, plank door with wreath and lantern, snowy base with path, picket fence, fir tree and shrubs."""
import math, random
import bpy, bmesh
import numpy as np
from mathutils import Vector, Matrix
import xk

META = dict(name="Village Cottage", category="Christmas Village",
            real_size="171 mm tall x 169 mm wide x 125 mm deep (about 6.7 x 6.7 x 4.9 in)",
            description="Lighted porcelain village cottage: hollow brick ground floor and jettied half-timbered upper storey "
                        "(joist ends, studs, rails and braces), leaded diamond-pane windows glowing amber with oak mullions and "
                        "snowy sills, plank door with strap hinges, wreath and wall lantern under a snow-topped porch hood, steep "
                        "shingle roof under thick glazed snow and icicles, external brick chimney with two clay pots, snowy base "
                        "with shovelled path, picket fence, fir tree and shrubs; cord hole in the back wall.",
            reference="Generic lighted Tudor-style Christmas village cottage (Lemax Caddington / Dept-56 style, ~6.5 in tall)")

RNG = random.Random(21)
Z0 = 0.010            # top of snowy base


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


# ------------------------------------------------------------------ textures
def tex_brick(n=256):
    r = np.random.default_rng(4)
    img = np.zeros((n, n, 4), np.float32); img[..., 3] = 1
    rows, cols = 12, 5
    yy, xx = np.mgrid[0:n, 0:n]
    row = yy * rows // n
    off = (row % 2) * (n // cols // 2)
    col = ((xx + off) % n) * cols // n
    t = r.uniform(0.78, 1.12, (rows, cols))[row, col]
    hue = r.uniform(-0.05, 0.05, (rows, cols))[row, col]
    img[..., 0] = 0.55 * t + hue
    img[..., 1] = 0.22 * t
    img[..., 2] = 0.13 * t - hue * 0.5
    img[..., :3] *= 1 + r.normal(0, 0.03, (n, n))[..., None]
    mort = ((yy % (n // rows)) < 3) | ((((xx + off) % n) % (n // cols)) < 3)
    img[mort, :3] = [0.72, 0.7, 0.66]
    return np.clip(img, 0, 1)


def tex_shingle(n=256):
    r = np.random.default_rng(8)
    img = np.zeros((n, n, 4), np.float32); img[..., 3] = 1
    rows, cols = 8, 7
    yy, xx = np.mgrid[0:n, 0:n]
    row = yy * rows // n
    off = (row % 2) * (n // cols // 2)
    col = ((xx + off) % n) * cols // n
    t = r.uniform(0.75, 1.15, (rows, cols))[row, col]
    fy = (yy % (n // rows)) / (n // rows)
    shade = 0.65 + 0.35 * fy
    for c, b in enumerate([0.33, 0.19, 0.1]):
        img[..., c] = b * t * shade
    img[(((xx + off) % n) % (n // cols)) < 2, :3] *= 0.45
    img[(yy % (n // rows)) < 2, :3] *= 0.4
    return np.clip(img, 0, 1)


def tex_planks(n=128):
    r = np.random.default_rng(9)
    img = np.zeros((n, n, 4), np.float32); img[..., 3] = 1
    yy, xx = np.mgrid[0:n, 0:n]
    plank = xx * 4 // n
    grain = 0.9 + 0.1 * np.sin(yy * 0.35 + plank * 2.1 + 3 * np.sin(xx * 0.2 + plank))
    t = r.uniform(0.85, 1.1, 4)[plank] * grain
    for c, b in enumerate([0.2, 0.36, 0.22]):   # painted green door
        img[..., c] = b * t * 0.55
    img[(xx % (n // 4)) < 2, :3] *= 0.35
    return np.clip(img, 0, 1)


def tex_leaded(n=128):
    """Amber-lit leaded diamond panes (window lit from the bulb inside)."""
    img = np.zeros((n, n, 4), np.float32); img[..., 3] = 1
    yy, xx = np.mgrid[0:n, 0:n] / n
    a = xx * 3 + yy * 2; b = xx * 3 - yy * 2
    img[..., 0] = 1.0; img[..., 1] = 0.68; img[..., 2] = 0.28
    lead = (np.abs(a - np.round(a)) < 0.05) | (np.abs(b - np.round(b)) < 0.05)
    img[lead, :3] = [0.06, 0.04, 0.02]
    return img


# ------------------------------------------------------------------ facade helpers
class Face:
    """Wall face: axis 'y' (normal along y) or 'x'; face = coordinate of wall surface; sgn = outward direction.
    Local coords: u along the wall, d = outward distance from the surface, z height."""
    def __init__(self, axis, face, sgn):
        self.axis, self.face, self.sgn = axis, face, sgn

    def w(self, u, d, z):
        c = self.face + self.sgn * d
        return (u, c, z) if self.axis == 'y' else (c, u, z)

    def box(self, name, u0, u1, d0, d1, z0, z1, m=None):
        a = self.w(u0, d0, z0); b = self.w(u1, d1, z1)
        x0, x1 = sorted((a[0], b[0])); y0, y1 = sorted((a[1], b[1]))
        return box(name, x0, x1, y0, y1, z0, z1, m)

    def strut(self, name, p0, p1, wdt, d0, d1, m):
        (u0, z0), (u1, z1) = p0, p1
        L = math.hypot(u1 - u0, z1 - z0)
        dd = (d0 + d1) / 2; th = abs(d1 - d0)
        if self.axis == 'y':
            o = box(name, -wdt / 2, wdt / 2, -th / 2, th / 2, -L / 2, L / 2, m)
            o.rotation_euler.y = math.atan2(u1 - u0, z1 - z0)
        else:
            o = box(name, -th / 2, th / 2, -wdt / 2, wdt / 2, -L / 2, L / 2, m)
            o.rotation_euler.x = -math.atan2(u1 - u0, z1 - z0)
        o.location = self.w((u0 + u1) / 2, dd, (z0 + z1) / 2)
        return o


def window(F, walls, name, u, z0, w, h, glass, oak, trim, snow, sill=True):
    for wall in walls:
        cut(wall, F.box("c_" + name, u - w / 2, u + w / 2, -0.007, 0.003, z0, z0 + h))
    g = F.box(name + "_glass", u - w / 2 - 0.0003, u + w / 2 + 0.0003, -0.0032, -0.0022, z0 - 0.0003, z0 + h + 0.0003, glass)
    planar_uv(g, 0.012)
    # oak casement frame, mullion and transom in front of the leaded glass
    fw = 0.0012
    for nm, (a, b, c, d) in {"L": (u - w / 2, u - w / 2 + fw, z0, z0 + h), "R": (u + w / 2 - fw, u + w / 2, z0, z0 + h),
                             "T": (u - w / 2, u + w / 2, z0 + h - fw, z0 + h), "B": (u - w / 2, u + w / 2, z0, z0 + fw),
                             "M": (u - fw / 2, u + fw / 2, z0, z0 + h), "X": (u - w / 2, u + w / 2, z0 + h * 0.66 - fw / 2, z0 + h * 0.66 + fw / 2)}.items():
        F.box(f"{name}_{nm}", a, b, -0.0022, -0.0009, c, d, oak)
    if sill:
        F.box(name + "_sill", u - w / 2 - 0.0018, u + w / 2 + 0.0018, -0.0005, 0.0026, z0 - 0.0022, z0, trim)
        lump(name + "_sillsnow", F.w(u, 0.0012, z0 + 0.0001), *((w / 2 + 0.001, 0.0017) if F.axis == 'y' else (0.0017, w / 2 + 0.001)), 0.0011, snow)
        F.box(name + "_lintel", u - w / 2 - 0.0018, u + w / 2 + 0.0018, -0.0005, 0.0012, z0 + h, z0 + h + 0.0022, oak)


def fence(name, pts, white, snow):
    """Picket fence along a polyline (x, y) on the base: posts, two rails, pointed pickets, snow on rails."""
    for k in range(len(pts) - 1):
        (x0, y0), (x1, y1) = pts[k], pts[k + 1]
        L = math.hypot(x1 - x0, y1 - y0); ang = math.atan2(y1 - y0, x1 - x0)
        for zc in (Z0 + 0.005, Z0 + 0.013):
            r = box(f"{name}_rail{k}{zc}", -L / 2, L / 2, -0.0006, 0.0006, zc - 0.0008, zc + 0.0008, white)
            r.location = ((x0 + x1) / 2, (y0 + y1) / 2, 0); r.rotation_euler.z = ang
            s = lump(f"{name}_rs{k}{zc}", ((x0 + x1) / 2, (y0 + y1) / 2, zc + 0.0009), L / 2, 0.0011, 0.0007, snow)
            s.rotation_euler.z = ang
        n = int(L / 0.0042)
        for i in range(n):
            t = (i + 0.5) / n
            px, py = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            prof = [(-0.0011, Z0 - 0.001), (0.0011, Z0 - 0.001), (0.0011, Z0 + 0.016), (0, Z0 + 0.0177), (-0.0011, Z0 + 0.016)]
            p = prism(f"{name}_pk{k}_{i}", prof, 'y', -0.0005, 0.0005, white)
            p.data.transform(Matrix.Rotation(ang, 4, 'Z')); p.location = (px, py, 0)
    for k, (x, y) in enumerate(pts):
        box(f"{name}_post{k}", x - 0.0016, x + 0.0016, y - 0.0016, y + 0.0016, Z0 - 0.001, Z0 + 0.019, white)
        lump(f"{name}_ps{k}", (x, y, Z0 + 0.0192), 0.0019, 0.0019, 0.001, snow)


def shrub(name, x, y, r, green, snow):
    for k in range(3):
        a = 2.1 * k
        lump(f"{name}_g{k}", (x + 0.35 * r * math.cos(a), y + 0.35 * r * math.sin(a), Z0 + r * 0.45), r * 0.75, r * 0.7, r * 0.6, green)
        lump(f"{name}_s{k}", (x + 0.35 * r * math.cos(a), y + 0.35 * r * math.sin(a), Z0 + r * 0.82), r * 0.55, r * 0.5, r * 0.28, snow)


# ------------------------------------------------------------------ build
def build():
    brick = xk.image_mat("Painted brick", tex_brick(), rough=0.35, coat=0.6)
    plaster = xk.mat("White plaster glaze", (0.9, 0.86, 0.76), rough=0.35, coat=0.5)
    oak = xk.mat("Dark oak timber", (0.13, 0.07, 0.035), rough=0.4, coat=0.5)
    shingle = xk.image_mat("Wood shingles", tex_shingle(), rough=0.4, coat=0.5)
    snow = xk.mat("Glazed snow", (0.93, 0.95, 0.98), rough=0.3, coat=0.5)
    ice = xk.mat("Icicle glaze", (0.9, 0.95, 1.0), rough=0.12, coat=1.0)
    glass = glow_mat("Leaded window lit", tex_leaded(), 4.0)
    trim = xk.mat("Stone trim", (0.78, 0.76, 0.72), rough=0.35, coat=0.5)
    door_m = xk.image_mat("Green plank door", tex_planks(), rough=0.4, coat=0.5)
    iron = xk.mat("Black iron paint", (0.03, 0.03, 0.035), rough=0.35, metal=0.3, coat=0.4)
    brass = xk.mat("Brass", (0.85, 0.65, 0.3), rough=0.25, metal=1.0)
    warm = xk.mat("Lamp glow", (1.0, 0.8, 0.45), rough=0.2, emit=(1.0, 0.72, 0.35), emit_strength=6.0)
    clay = xk.mat("Clay chimney pot", (0.62, 0.3, 0.16), rough=0.45, coat=0.4)
    green = xk.mat("Fir green glaze", (0.04, 0.2, 0.09), rough=0.35, coat=0.6)
    bark = xk.mat("Bark brown", (0.22, 0.12, 0.06), rough=0.5, coat=0.3)
    path = xk.mat("Flagstone path", (0.52, 0.51, 0.52), rough=0.5, coat=0.3)
    white = xk.mat("White fence paint", (0.88, 0.87, 0.84), rough=0.35, coat=0.5)
    wreath_g = xk.mat("Wreath green", (0.03, 0.17, 0.06), rough=0.45, coat=0.4)
    red = xk.mat("Bow red", (0.6, 0.02, 0.03), rough=0.3, coat=0.6)

    WX, DY, H1, H2, J = 0.056, 0.035, 0.046, 0.034, 0.003
    T = 0.004
    pitch = math.radians(55); tp, cp, sp = math.tan(pitch), math.cos(pitch), math.sin(pitch)

    # ---- base
    b = box("Base", -0.082, 0.087, -0.072, 0.053, 0.0, Z0, snow)
    xk.bevel(b, 0.0055, 5, 50)

    # ---- ground floor (brick, hollow)
    g = box("Ground floor", -WX, WX, -DY, DY, Z0 - 0.002, Z0 + H1, brick)
    cut(g, box("c_in", -WX + T, WX - T, -DY + T, DY - T, Z0 - 0.01, Z0 + H1 + 0.01))
    # ---- jettied upper storey (plaster, pentagon gables, hollow)
    DU = DY + J
    zb = Z0 + H1 + 0.003; ze = zb + H2; zr = ze + DU * tp
    up = prism("Upper storey", [(-DU, zb), (DU, zb), (DU, ze), (0, zr), (-DU, ze)], 'x', -WX, WX, plaster)
    cut(up, box("c_in2", -WX + T, WX - T, -DU + T, DU - T, zb - 0.01, ze))

    front, back = Face('y', -DY, -1), Face('y', DY, 1)
    ufront, uback = Face('y', -DU, -1), Face('y', DU, 1)
    right, left = Face('x', WX, 1), Face('x', -WX, -1)

    # ground floor openings
    window(front, [g], "WinGF_L", -0.031, Z0 + 0.015, 0.021, 0.019, glass, oak, trim, snow)
    window(front, [g], "WinGF_R", 0.037, Z0 + 0.015, 0.016, 0.019, glass, oak, trim, snow)
    window(right, [g], "WinGS", -0.022, Z0 + 0.015, 0.012, 0.019, glass, oak, trim, snow)
    window(back, [g], "WinGB", -0.02, Z0 + 0.015, 0.018, 0.019, glass, oak, trim, snow)
    window(left, [g], "WinGLft", 0.0, Z0 + 0.015, 0.016, 0.019, glass, oak, trim, snow)
    # door
    dx, dw, dh = 0.006, 0.0165, 0.031
    cut(g, front.box("c_door", dx - dw / 2, dx + dw / 2, -0.0025, 0.003, Z0 - 0.001, Z0 + dh))
    d = front.box("Door", dx - dw / 2, dx + dw / 2, -0.0026, -0.0011, Z0, Z0 + dh, door_m)
    planar_uv(d, 0.0165)
    cut(d, front.box("c_dlight", dx - 0.005, dx + 0.005, -0.004, 0.001, Z0 + dh - 0.0105, Z0 + dh - 0.0035))
    front.box("Door light", dx - 0.0052, dx + 0.0052, -0.0024, -0.0018, Z0 + dh - 0.0107, Z0 + dh - 0.0033, warm)
    for nm, (a, b_, c, e) in {"v": (dx - 0.0004, dx + 0.0004, Z0 + dh - 0.0105, Z0 + dh - 0.0035),
                             "h": (dx - 0.005, dx + 0.005, Z0 + dh - 0.0074, Z0 + dh - 0.0066)}.items():
        front.box("Door bar " + nm, a, b_, -0.0016, -0.0009, c, e, oak)
    for zz in (Z0 + 0.006, Z0 + 0.016):
        front.box(f"Hinge{zz}", dx - dw / 2 + 0.0004, dx + 0.002, -0.0011, -0.0005, zz - 0.0005, zz + 0.0005, iron)
    xk.prim("uv_sphere", "Door knob", brass, loc=front.w(dx + 0.0055, 0.0005, Z0 + 0.015), radius=0.0008, segments=12, ring_count=8)
    for nm, (a, b_, c, e) in {"L": (dx - dw / 2 - 0.0022, dx - dw / 2, Z0 - 0.001, Z0 + dh + 0.0022),
                             "R": (dx + dw / 2, dx + dw / 2 + 0.0022, Z0 - 0.001, Z0 + dh + 0.0022),
                             "T": (dx - dw / 2 - 0.0022, dx + dw / 2 + 0.0022, Z0 + dh, Z0 + dh + 0.0022)}.items():
        front.box("Door frame " + nm, a, b_, -0.0005, 0.0012, c, e, oak)
    st = front.box("Door step", dx - 0.012, dx + 0.012, -0.0005, 0.0075, Z0 - 0.001, Z0 + 0.0018, trim)
    xk.bevel(st, 0.0005, 2)
    wy = front.w(dx, 0.0018, Z0 + dh - 0.016)
    xk.prim("torus", "Wreath", wreath_g, loc=wy, rot=(math.pi / 2, 0, 0), major_radius=0.0034, minor_radius=0.0012, major_segments=28, minor_segments=8)
    for k in range(8):
        a = 2 * math.pi * k / 8 + 0.2
        xk.prim("uv_sphere", f"Berry{k}", red, loc=(wy[0] + 0.0036 * math.cos(a), wy[1] - 0.0011, wy[2] + 0.0036 * math.sin(a)),
                radius=0.0005, segments=8, ring_count=5)
    for s in (-1, 1):
        lump(f"Bow{s}", (wy[0] + s * 0.0014, wy[1] - 0.0012, wy[2] - 0.0034), 0.0014, 0.0006, 0.0009, red)
    # porch hood on oak brackets
    pz = Z0 + dh + 0.0035; pw = 0.0135; pd = 0.012; pp = math.radians(32)
    hood_pts = [(dx - pw, pz), (dx, pz + pw * math.tan(pp)), (dx + pw, pz),
                (dx + pw, pz + 0.0025 / math.cos(pp)), (dx, pz + pw * math.tan(pp) + 0.0025 / math.cos(pp)), (dx - pw, pz + 0.0025 / math.cos(pp))]
    ph = prism("Porch hood", hood_pts, 'y', -DY - pd, -DY + 0.001, shingle)
    planar_uv(ph, 0.03)
    for s in (-1, 1):
        bx_ = dx + s * (pw - 0.002)
        front.box(f"Bracket{s}", bx_ - 0.0008, bx_ + 0.0008, 0.0, pd - 0.001, pz - 0.0018, pz, oak)
        o = box(f"Knee brace{s}", -0.0007, 0.0007, -0.0047, 0.0047, -0.0006, 0.0006, oak)
        o.location = (bx_, -DY - 0.0035, pz - 0.0049); o.rotation_euler.x = math.atan2(-0.0062, 0.007)
        sh, edge = snow_sheet(f"Porch snow{s}", (dx, -DY - pd / 2 + 0.0005, pz + pw * math.tan(pp) + 0.0025 / math.cos(pp)),
                              (0, 1, 0), (s * math.cos(pp), 0, -math.sin(pp)), (s * math.sin(pp), 0, math.cos(pp)),
                              pd + 0.001, pw / math.cos(pp), 0.0026, 40 + s, snow, hang=0.0025, nu=12, nv=6)
        icicles(f"PorchIcicle{s}", edge[1:], ice, 0.002, 0.0045, 0.0008)
    # wall lantern beside door
    lx = dx - dw / 2 - 0.0065
    front.box("Lantern bracket", lx - 0.0004, lx + 0.0004, 0.0, 0.004, Z0 + 0.027, Z0 + 0.0278, iron)
    front.box("Lantern glass", lx - 0.0022, lx + 0.0022, 0.0018, 0.0062, Z0 + 0.0205, Z0 + 0.0265, warm)
    for su in (-1, 1):
        for sd in (0.0018, 0.0062):
            front.box(f"Lantern post{su}{sd}", lx + su * 0.0022 - 0.0004, lx + su * 0.0022 + 0.0004, sd - 0.0004, sd + 0.0004, Z0 + 0.0205, Z0 + 0.0265, iron)
    front.box("Lantern base", lx - 0.0027, lx + 0.0027, 0.0013, 0.0067, Z0 + 0.0198, Z0 + 0.0205, iron)
    xk.prim("cone", "Lantern cap", iron, loc=front.w(lx, 0.004, Z0 + 0.0279), radius1=0.0036, radius2=0.0004, depth=0.0028, vertices=4,
            rot=(0, 0, math.pi / 4))

    # upper storey openings
    for k, ux in enumerate((-0.03, 0.03)):
        window(ufront, [up], f"WinUF{k}", ux, zb + 0.009, 0.017, 0.016, glass, oak, trim, snow)
    window(uback, [up], "WinUB", 0.03, zb + 0.009, 0.017, 0.016, glass, oak, trim, snow)
    window(left, [up], "WinGable", 0.0, ze + 0.004, 0.012, 0.013, glass, oak, trim, snow)
    # cord / bulb hole in the back wall
    cut(g, xk.prim("cylinder", "c_cord", loc=(0.02, DY, Z0 + 0.016), rot=(math.pi / 2, 0, 0), radius=0.0105, depth=0.02, vertices=32))
    planar_uv(g, 0.03)

    # ---- jetty: bressumer beam + joist ends
    bm_ = box("Bressumer", -WX - 0.001, WX + 0.001, -DU - 0.0009, DU + 0.0009, Z0 + H1, zb, oak)
    xk.bevel(bm_, 0.0004, 1)
    for sgn in (-1, 1):
        for k in range(14):
            x = -WX + 0.004 + k * (2 * WX - 0.008) / 13
            y0, y1 = sorted((sgn * DY, sgn * (DU + 0.0004)))
            box(f"Joist{sgn}_{k}", x - 0.0011, x + 0.0011, y0, y1, Z0 + H1 - 0.0022, Z0 + H1, oak)

    # ---- half-timbering on the upper storey (studs, rails, braces), proud of the plaster by 0.8 mm
    tw, d0, d1 = 0.0024, -0.0004, 0.0008
    for F, nm in ((ufront, "F"), (uback, "B")):
        for u in (-WX + 0.0012, -0.042, -0.018, 0.0, 0.018, 0.042, WX - 0.0012):
            F.box(f"Stud{nm}{u}", u - tw / 2, u + tw / 2, d0, d1, zb, ze, oak)
        F.box(f"Plate{nm}", -WX, WX, d0, d1, ze - tw, ze, oak)
        F.box(f"Rail{nm}", -WX, WX, d0, d1, zb + 0.0066, zb + 0.0066 + tw * 0.8, oak)
        for s in (-1, 1):  # corner braces
            F.strut(f"BraceC{nm}{s}", (s * (WX - 0.002), zb + 0.008), (s * 0.043, ze - 0.003), tw * 0.85, d0, d1, oak)
            F.strut(f"BraceM{nm}{s}", (s * 0.0012, zb + 0.008), (s * 0.017, ze - 0.003), tw * 0.85, d0, d1, oak)
    for F, nm in ((right, "R"), (left, "L")):
        for u in (-DU + 0.0012, -0.0125, 0.0125, DU - 0.0012):
            F.box(f"GStud{nm}{u}", u - tw / 2, u + tw / 2, d0, d1, zb, ze, oak)
        F.box(f"GPlate{nm}", -DU, DU, d0, d1, ze - tw, ze, oak)
        F.box(f"GRail{nm}", -DU, DU, d0, d1, zb + 0.0066, zb + 0.0066 + tw * 0.8, oak)
        zc = ze + 0.024; hw = DU - 0.024 / tp
        F.box(f"Collar{nm}", -hw, hw, d0, d1, zc - tw / 2, zc + tw / 2, oak)
        F.box(f"King{nm}", -tw / 2, tw / 2, d0, d1, zc, zr - 0.002, oak)
        for s in (-1, 1):
            F.box(f"GPost{nm}{s}", s * 0.0085 - tw / 2, s * 0.0085 + tw / 2, d0, d1, ze, zc, oak)
            F.strut(f"GBrace{nm}{s}", (s * (DU - 0.006), ze + 0.001), (s * 0.011, zc - 0.002), tw * 0.85, d0, d1, oak)
            F.strut(f"SBrace{nm}{s}", (s * (DU - 0.002), zb + 0.008), (s * 0.014, ze - 0.003), tw * 0.85, d0, d1, oak)

    # ---- roof: shingles, bargeboards, snow, ridge, icicles
    t = 0.0035; oh = 0.0075; hs = DU + 0.0005; vo = 0.006
    under = lambda s_: ze + (hs - abs(s_)) * tp
    rp = [(-(hs + oh), under(hs + oh)), (0, under(0)), (hs + oh, under(hs + oh)),
          (hs + oh, under(hs + oh) + t / cp), (0, under(0) + t / cp), (-(hs + oh), under(hs + oh) + t / cp)]
    roof = prism("Roof", rp, 'x', -WX - vo, WX + vo, shingle)
    planar_uv(roof, 0.035); xk.bevel(roof, 0.0005, 2)
    rtop = under(0) + t / cp; Ls = (hs + oh) / cp
    for sx in (-1, 1):
        for s in (-1, 1):
            o = box(f"Bargeboard{sx}{s}", -0.0008, 0.0008, -Ls / 2, Ls / 2, -0.0035, 0.0)
            o.data.materials.append(oak)
            o.rotation_euler.x = -s * pitch
            mid = Ls / 2
            o.location = (sx * (WX + vo - 0.0008), s * cp * mid, under(0) - sp * mid + 0.0003)
    for k, s in enumerate((-1, 1)):
        sh, edge = snow_sheet(f"Roof snow {k}", (0, 0, rtop), (1, 0, 0), (0, s * cp, -sp), (0, s * sp, cp),
                              2 * (WX + vo), Ls, 0.0048, 5 + k, snow, hang=0.0045, nu=44, nv=10)
        icicles(f"Icicle{k}_", edge, ice)
    xk.tube("Ridge snow", [(-WX - vo + 0.001, 0, rtop + 0.0009), (0, 0, rtop + 0.0018), (WX + vo - 0.001, 0, rtop + 0.0009)], 0.0035, snow)

    # ---- external brick chimney on the right gable with clay pots
    cx0 = WX
    c1 = box("Chimney breast", cx0 - 0.001, cx0 + 0.012, -0.0115, 0.0115, Z0 - 0.002, ze + 0.004, brick)
    sh_pts = [(-0.0115, ze + 0.004), (0.0115, ze + 0.004), (0.0085, ze + 0.011), (-0.0085, ze + 0.011)]
    c2 = prism("Chimney weathering", sh_pts, 'x', cx0 + 0.0, cx0 + 0.012, brick)
    c3 = box("Chimney stack", cx0 + 0.0015, cx0 + 0.0115, -0.0085, 0.0085, ze + 0.01, zr + 0.013, brick)
    c4 = box("Chimney oversail", cx0 + 0.0005, cx0 + 0.0125, -0.0095, 0.0095, zr + 0.013, zr + 0.0155, brick)
    for o in (c1, c2, c3, c4): planar_uv(o, 0.03)
    xk.bevel(c4, 0.0004, 1)
    lump("Chimney shoulder snow", (cx0 + 0.006, 0, ze + 0.0105), 0.0064, 0.0095, 0.0012, snow)
    zc = zr + 0.0155
    for k, yy in enumerate((-0.0042, 0.0042)):
        pot = xk.lathe(f"Chimney pot{k}", [(0.0028, zc - 0.0005), (0.0024, zc + 0.002), (0.0021, zc + 0.0065), (0.0026, zc + 0.0072),
                                           (0.0026, zc + 0.0082), (0.0019, zc + 0.0082), (0.0017, zc + 0.002), (0, zc + 0.002)], clay, segments=20)
        pot.location = (cx0 + 0.0065, yy, 0)
    cs = box("Chimney cap snow", cx0 + 0.0007, cx0 + 0.0123, -0.0093, 0.0093, zc - 0.0003, zc + 0.0016, snow)
    xk.bevel(cs, 0.0007, 3, 60)

    # ---- grounds: flagstone path, fence, fir tree, shrubs, drifts
    for k in range(5):
        y = -DY - 0.012 - k * 0.0052
        f = box(f"Flag{k}", dx - 0.0065 + RNG.uniform(-0.001, 0.001), dx + 0.0065 + RNG.uniform(-0.001, 0.001),
                y - 0.0022, y + 0.0022, Z0 - 0.0006, Z0 + 0.0005, path)
        xk.bevel(f, 0.0007, 2)
    fence("Fence", [(-0.078, -0.066), (-0.054, -0.066), (-0.03, -0.066), (-0.009, -0.066)], white, snow)
    fence("Fence2", [(0.022, -0.066), (0.048, -0.066), (0.08, -0.066)], white, snow)
    fir_tree("Fir", -0.068, 0.04, Z0 - 0.0005, 0.07, 0.012, green, snow, bark)
    shrub("ShrubA", 0.07, -0.045, 0.0075, green, snow)
    shrub("ShrubB", -0.068, -0.045, 0.0065, green, snow)
    for k in range(8):
        x = RNG.uniform(-0.075, 0.08); y = RNG.choice([RNG.uniform(-0.06, -0.045), RNG.uniform(0.042, 0.048)])
        lump(f"Drift{k}", (x, y, Z0 - 0.001), RNG.uniform(0.006, 0.01), RNG.uniform(0.004, 0.007), RNG.uniform(0.002, 0.0035), snow)

    bpy.context.view_layer.update()
    mn, mx = xk._bounds()
    off = Vector(((mn.x + mx.x) / 2, (mn.y + mx.y) / 2, mn.z))
    for o in bpy.context.scene.objects:
        if o.parent is None: o.location -= off
