"""Collectible lighted porcelain Christmas village church.
Reference: typical lighted village church pieces (e.g. Lemax Caddington 'New Village Church' 9.3 x 5.1 x 4.7 in,
department-store ceramic churches 9-13 in tall): slip-cast hand-painted porcelain, hollow body lit from inside by a
C7 bulb through a round cord hole in the back wall, front bell tower with spire and cross, pointed (lancet) stained-glass
windows between buttresses, glazed 'snow' on roofs with drips/icicles, molded snowy base with trees and a lamp post."""
import math, random
import bpy, bmesh
import numpy as np
from mathutils import Vector, Matrix
import xk

META = dict(name="Village Church", category="Christmas Village",
            real_size="245 mm tall x 128 mm wide x 175 mm deep (about 9.6 x 5 x 6.9 in)",
            description="Lighted porcelain village church: stone-painted hollow nave with three lancet stained-glass windows "
                        "per side between stepped buttresses, front bell tower with arched oak door, wreath, rose window, clock, "
                        "louvred belfry, corner pinnacles, slate spire and gilt cross; glazed snow on every roof and ledge with "
                        "icicles, snowy base with shovelled path, lamp post and two fir trees; cord hole in the back wall.",
            reference="Generic lighted porcelain Christmas village church (Lemax/Dept-56 style collectible, ~9 in tall)")

RNG = random.Random(7)
Z0 = 0.012            # top of snowy base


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
def tex_stone(n=256):
    r = np.random.default_rng(3)
    img = np.zeros((n, n, 4), np.float32); img[..., 3] = 1
    rows, cols = 8, 5
    base = np.array([0.84, 0.79, 0.68])
    yy, xx = np.mgrid[0:n, 0:n]
    row = yy * rows // n
    off = (row % 2) * (n // cols // 2)
    col = ((xx + off) % n) * cols // n
    tint = r.uniform(0.88, 1.06, (rows, cols))
    warm = r.uniform(-0.03, 0.03, (rows, cols))
    t = tint[row, col]
    img[..., 0] = base[0] * t + warm[row, col]
    img[..., 1] = base[1] * t
    img[..., 2] = base[2] * t - warm[row, col]
    img[..., :3] *= 1 + r.normal(0, 0.025, (n, n))[..., None]
    mort = ((yy % (n // rows)) < 3) | ((((xx + off) % n) % (n // cols)) < 3)
    img[mort, :3] = [0.66, 0.64, 0.6]
    return np.clip(img, 0, 1)


def tex_slate(n=256):
    r = np.random.default_rng(5)
    img = np.zeros((n, n, 4), np.float32); img[..., 3] = 1
    rows, cols = 8, 6
    yy, xx = np.mgrid[0:n, 0:n]
    row = yy * rows // n
    off = (row % 2) * (n // cols // 2)
    col = ((xx + off) % n) * cols // n
    t = r.uniform(0.8, 1.15, (rows, cols))[row, col]
    fy = (yy % (n // rows)) / (n // rows)
    shade = 0.7 + 0.3 * fy          # lower edge of each course lighter, overlap shadow at top
    for c, b in enumerate([0.19, 0.21, 0.27]):
        img[..., c] = b * t * shade
    gap = (((xx + off) % n) % (n // cols)) < 2
    img[gap, :3] *= 0.45
    img[(yy % (n // rows)) < 2, :3] *= 0.4
    return np.clip(img, 0, 1)


def tex_planks(n=128):
    r = np.random.default_rng(9)
    img = np.zeros((n, n, 4), np.float32); img[..., 3] = 1
    yy, xx = np.mgrid[0:n, 0:n]
    plank = xx * 4 // n
    grain = 0.9 + 0.1 * np.sin(yy * 0.35 + plank * 2.1 + 3 * np.sin(xx * 0.2 + plank))
    t = r.uniform(0.85, 1.1, 4)[plank] * grain
    for c, b in enumerate([0.34, 0.15, 0.07]):
        img[..., c] = b * t
    img[(xx % (n // 4)) < 2, :3] *= 0.35
    return np.clip(img, 0, 1)


def tex_stained(n=128):
    """Leaded diamond quarries in ruby / cobalt / amber / emerald, black came lines."""
    img = np.zeros((n, n, 4), np.float32); img[..., 3] = 1
    yy, xx = np.mgrid[0:n, 0:n] / n
    a = (xx + yy) * 2; b = (xx - yy) * 2
    ca, cb = np.floor(a).astype(int), np.floor(b).astype(int)
    pal = np.array([[0.85, 0.08, 0.06], [0.12, 0.25, 0.95], [1.0, 0.62, 0.08], [0.1, 0.7, 0.25], [1.0, 0.85, 0.45]])
    idx = (ca * 3 + cb * 5 + (ca * cb) % 3) % 5
    img[..., :3] = pal[idx]
    lead = (np.abs(a - np.round(a)) < 0.05) | (np.abs(b - np.round(b)) < 0.05)
    img[lead, :3] = 0.03
    return img


# ------------------------------------------------------------------ build
def build():
    stone = xk.image_mat("Painted stone", tex_stone(), rough=0.32, coat=0.6)
    trim = xk.mat("Cream trim", (0.9, 0.87, 0.79), rough=0.3, coat=0.6)
    slate = xk.image_mat("Slate roof", tex_slate(), rough=0.35, coat=0.6)
    snow = xk.mat("Glazed snow", (0.93, 0.95, 0.98), rough=0.3, coat=0.5)
    ice = xk.mat("Icicle glaze", (0.9, 0.95, 1.0), rough=0.12, coat=1.0)
    wood = xk.image_mat("Oak door", tex_planks(), rough=0.45, coat=0.4)
    iron = xk.mat("Black iron paint", (0.03, 0.03, 0.035), rough=0.35, metal=0.3, coat=0.4)
    gold = xk.mat("Gilt", (0.92, 0.7, 0.32), rough=0.22, metal=1.0)
    stained = glow_mat("Stained glass lit", tex_stained(), 5.0)
    warm = xk.mat("Lamp glow", (1.0, 0.8, 0.45), rough=0.2, emit=(1.0, 0.72, 0.35), emit_strength=6.0)
    green = xk.mat("Fir green glaze", (0.04, 0.2, 0.09), rough=0.35, coat=0.6)
    bark = xk.mat("Bark brown", (0.22, 0.12, 0.06), rough=0.5, coat=0.3)
    path = xk.mat("Cobble path", (0.5, 0.5, 0.53), rough=0.5, coat=0.3)
    wreath_g = xk.mat("Wreath green", (0.03, 0.17, 0.06), rough=0.45, coat=0.4)
    red = xk.mat("Bow red", (0.6, 0.02, 0.03), rough=0.3, coat=0.6)
    dark = xk.mat("Belfry shadow", (0.02, 0.018, 0.02), rough=0.8)
    clockf = xk.mat("Clock face", (0.95, 0.93, 0.85), rough=0.25, coat=0.8)

    # ---- snowy molded base
    b = box("Base", -0.064, 0.064, -0.096, 0.079, 0.0, Z0, snow)
    xk.bevel(b, 0.006, 5, 50)
    for k in range(9):  # soft drifts on the base
        x = RNG.choice([-1, 1]) * RNG.uniform(0.04, 0.058); y = RNG.uniform(-0.09, 0.07)
        lump(f"Drift{k}", (x, y, Z0 - 0.001), RNG.uniform(0.006, 0.011), RNG.uniform(0.006, 0.012), RNG.uniform(0.0025, 0.004), snow)

    # ---- nave: pentagonal hollow body
    NX, NY0, NY1, EAVE = 0.036, -0.034, 0.064, 0.077
    pitch = math.radians(52)
    RIDGE = EAVE + NX * math.tan(pitch)
    nave = prism("Nave", [(-NX, Z0 - 0.002), (NX, Z0 - 0.002), (NX, EAVE), (0, RIDGE), (-NX, EAVE)], 'y', NY0, NY1, stone)
    cut(nave, box("c_in", -NX + 0.004, NX - 0.004, NY0 + 0.004, NY1 - 0.004, Z0 - 0.01, EAVE - 0.002))
    WY = [-0.016, 0.015, 0.046]
    ww, wh, wz = 0.011, 0.021, 0.031
    for s in (-1, 1):
        for i, y in enumerate(WY):
            cut(nave, prism("c_w", arch(ww, wh, 'gothic', 10, y, wz), 'x', s * (NX - 0.008), s * (NX + 0.004)))
            g = prism(f"Glass_{s}_{i}", arch(ww + 0.0004, wh, 'gothic', 10, y, wz - 0.0002), 'x', s * (NX - 0.0025), s * (NX - 0.0015), stained)
            planar_uv(g, 0.012)
            # Y-tracery mullion inside each lancet
            box(f"Mullion_{s}_{i}", s * (NX - 0.0011) - 0.0005, s * (NX - 0.0011) + 0.0005, y - 0.0005, y + 0.0005, wz, wz + wh + 0.006, trim)
            prism(f"Hood_{s}_{i}", hood(ww, wh, 'gothic', 0.0014, y, wz), 'x', s * NX, s * (NX + 0.0012), trim)
            x0s, x1s = sorted((s * NX, s * (NX + 0.0025)))
            box(f"Sill_{s}_{i}", x0s, x1s, y - ww / 2 - 0.0012, y + ww / 2 + 0.0012, wz - 0.002, wz, trim)
            lump(f"SillSnow_{s}_{i}", (s * (NX + 0.0012), y, wz + 0.0001), 0.0016, ww / 2 + 0.0008, 0.0011, snow)
    # back wall: round cord / bulb hole
    cut(nave, xk.prim("cylinder", "c_cord", loc=(0, NY1, 0.034), rot=(math.pi / 2, 0, 0), radius=0.0115, depth=0.02, vertices=32))
    planar_uv(nave, 0.04)

    # ---- stepped buttresses with snow caps
    for s in (-1, 1):
        for y in [0.0, 0.031, NY1 - 0.003]:
            x0, x1 = sorted((s * NX, s * (NX + 0.007)))
            bt = box(f"Buttress_{s}_{y}", x0, x1, y - 0.003, y + 0.003, Z0 - 0.001, 0.05, stone)
            x0b, x1b = sorted((s * NX, s * (NX + 0.0045)))
            bt2 = box(f"ButtressU_{s}_{y}", x0b, x1b, y - 0.0026, y + 0.0026, 0.05, 0.066, stone)
            for o in (bt, bt2):
                planar_uv(o, 0.04); xk.bevel(o, 0.0005, 2)
            lump(f"BSnowL_{s}_{y}", (s * (NX + 0.0055), y, 0.0502), 0.0022, 0.0034, 0.0013, snow)
            lump(f"BSnowU_{s}_{y}", (s * (NX + 0.0024), y, 0.0662), 0.0025, 0.0031, 0.0014, snow)

    # ---- nave roof (slate) + snow sheets + ridge snow + icicles
    t = 0.0035; oh = 0.006; tp = math.tan(pitch); cp, sp = math.cos(pitch), math.sin(pitch)
    hs = NX + 0.0005
    under = lambda s_: EAVE + (hs - abs(s_)) * tp
    rpts = []
    for s_ in (-(hs + oh), 0, hs + oh):
        rpts.append((s_, under(s_)))
    rpts += [(hs + oh, under(hs + oh) + t / cp), (0, under(0) + t / cp), (-(hs + oh), under(-(hs + oh)) + t / cp)]
    roof = prism("Nave roof", rpts, 'y', NY0 - 0.005, NY1 + 0.005, slate)
    planar_uv(roof, 0.04); xk.bevel(roof, 0.0006, 2)
    rtop = under(0) + t / cp
    Ls = (hs + oh) / cp
    for k, s in enumerate((-1, 1)):
        sh, edge = snow_sheet(f"Roof snow {k}", (0, (NY0 + NY1) / 2, rtop), (0, 1, 0), (s * cp, 0, -sp), (s * sp, 0, cp),
                              NY1 - NY0 + 0.010, Ls, 0.0042, 11 + k, snow)
        icicles(f"Icicle{k}_", edge, ice)
    xk.tube("Ridge snow", [(0, NY0 - 0.004, rtop + 0.0008), (0, (NY0 + NY1) / 2, rtop + 0.0016), (0, NY1 + 0.004, rtop + 0.0008)], 0.0032, snow)

    # ---- tower
    TX, TY0, TY1, TTOP = 0.021, -0.0745, NY0 + 0.004, 0.158
    tower = box("Tower", -TX, TX, TY0, TY1, Z0 - 0.002, TTOP, stone)
    # door (round arch), rose window, belfry openings
    dw, dh = 0.016, 0.019
    cut(tower, prism("c_door", arch(dw, dh, 'round', 12, 0, Z0 + 0.003), 'y', TY0 - 0.004, TY0 + 0.003))
    cut(tower, xk.prim("cylinder", "c_rose", loc=(0, TY0, 0.066), rot=(math.pi / 2, 0, 0), radius=0.0068, depth=0.008, vertices=32))
    bw, bh, bz = 0.012, 0.011, 0.126
    for f in range(4):
        if f == 0: c = prism("c_bf", arch(bw, bh, 'round', 10, 0, bz), 'y', TY0 - 0.004, TY0 + 0.004)
        elif f == 1: c = prism("c_bf", arch(bw, bh, 'round', 10, (TY0 + TY1) / 2, bz), 'x', TX - 0.004, TX + 0.004)
        elif f == 2: c = prism("c_bf", arch(bw, bh, 'round', 10, (TY0 + TY1) / 2, bz), 'x', -TX - 0.004, -TX + 0.004)
        else: c = prism("c_bf", arch(bw, bh, 'round', 10, 0, bz), 'y', TY1 - 0.004, TY1 + 0.004)
        cut(tower, c)
    planar_uv(tower, 0.04)
    # belfry: dark back wall + louvre slats in each opening
    TYc = (TY0 + TY1) / 2
    for f in range(4):
        for k in range(5):
            zz = bz + 0.0015 + k * 0.0028
            if f in (0, 3):
                yy = TY0 + 0.0025 if f == 0 else TY1 - 0.0025
                o = box(f"Louvre{f}{k}", -bw / 2, bw / 2, -0.0012, 0.0012, -0.0003, 0.0003, wood)
                o.location = (0, yy, zz); o.rotation_euler.x = math.radians(35) * (1 if f == 0 else -1)
            else:
                xx = TX - 0.0025 if f == 1 else -TX + 0.0025
                o = box(f"Louvre{f}{k}", -0.0012, 0.0012, -bw / 2, bw / 2, -0.0003, 0.0003, wood)
                o.location = (xx, TYc, zz); o.rotation_euler.y = math.radians(35) * (-1 if f == 1 else 1)
    box("Belfry dark", -TX + 0.0039, TX - 0.0039, TY0 + 0.0039, TY1 - 0.0039, bz - 0.001, bz + bh + bw / 2 + 0.001, dark)
    # string courses and cornice
    for zc, hgt, o_ in ((0.082, 0.0025, 0.0015), (0.106, 0.0025, 0.0015), (TTOP, 0.0045, 0.003)):
        c = box(f"Course{zc}", -TX - o_, TX + o_, TY0 - o_, TY1 + (o_ if zc == TTOP else 0), zc, zc + hgt, trim)
        xk.bevel(c, 0.0006, 2)
    for zc in (0.0845, 0.1085):
        for nm, (x0, x1, y0, y1) in {"f": (-TX - 0.001, TX + 0.001, TY0 - 0.0028, TY0 + 0.0006),
                                    "l": (-TX - 0.0028, -TX + 0.0006, TY0, TY1 - 0.003),
                                    "r": (TX - 0.0006, TX + 0.0028, TY0, TY1 - 0.003)}.items():
            lump(f"CourseSnow{zc}{nm}", ((x0 + x1) / 2, (y0 + y1) / 2, zc + 0.0002), (x1 - x0) / 2, (y1 - y0) / 2, 0.0011, snow)
    ZT = TTOP + 0.0045
    # snow blanket on the cornice around the spire
    sb = box("Cornice snow", -TX - 0.0028, TX + 0.0028, TY0 - 0.0028, TY1 + 0.0028, ZT - 0.0004, ZT + 0.0022, snow)
    xk.bevel(sb, 0.0011, 3, 60)
    ice_pts = [Vector((x, TY0 - 0.0026, ZT - 0.0004)) for x in np.linspace(-TX + 0.002, TX - 0.002, 5)]
    ice_pts += [Vector((s * (TX + 0.0026), y, ZT - 0.0004)) for s in (-1, 1) for y in np.linspace(TY0 + 0.003, TY1 - 0.004, 4)]
    icicles("TowerIcicle", ice_pts, ice, 0.002, 0.006, 0.0009)
    # corner pinnacles
    for sx in (-1, 1):
        for sy in (TY0 + 0.0005, TY1 - 0.0005):
            px, py = sx * (TX - 0.0005), sy
            box(f"PinBase{sx}{sy}", px - 0.0025, px + 0.0025, py - 0.0025, py + 0.0025, ZT, ZT + 0.006, trim)
            xk.prim("cone", f"Pinnacle{sx}{sy}", trim, loc=(px, py, ZT + 0.006 + 0.0065), radius1=0.0028, radius2=0.0,
                    depth=0.013, vertices=4, rot=(0, 0, math.pi / 4))
            lump(f"PinSnow{sx}{sy}", (px, py, ZT + 0.0062), 0.0029, 0.0029, 0.0012, snow)
    # octagonal slate spire + gilt ball and cross
    sh = 0.066
    spire = xk.prim("cone", "Spire", slate, loc=(0, TYc, ZT + 0.002 + sh / 2), radius1=0.0175, radius2=0.0007, depth=sh,
                    vertices=8, rot=(0, 0, math.pi / 8))
    for p in spire.data.polygons: p.use_smooth = False
    planar_uv(spire, 0.03)
    zs = ZT + 0.002 + sh
    xk.prim("uv_sphere", "Spire ball", gold, loc=(0, TYc, zs + 0.0008), radius=0.0016, segments=16, ring_count=8)
    box("Cross v", -0.0007, 0.0007, TYc - 0.0007, TYc + 0.0007, zs + 0.002, zs + 0.0145, gold)
    box("Cross h", -0.0042, 0.0042, TYc - 0.0007, TYc + 0.0007, zs + 0.0093, zs + 0.0107, gold)

    # rose window: stained glass disc + stone tracery
    xk.prim("cylinder", "Rose glass", stained, loc=(0, TY0 + 0.0035, 0.066), rot=(math.pi / 2, 0, 0), radius=0.0069, depth=0.001, vertices=32)
    xk.prim("torus", "Rose ring", trim, loc=(0, TY0 - 0.0002, 0.066), rot=(math.pi / 2, 0, 0), major_radius=0.0073, minor_radius=0.0009,
            major_segments=40, minor_segments=8)
    xk.prim("torus", "Rose hub", trim, loc=(0, TY0 + 0.003, 0.066), rot=(math.pi / 2, 0, 0), major_radius=0.0018, minor_radius=0.0005,
            major_segments=20, minor_segments=6)
    for k in range(6):
        a = math.pi * k / 6
        o = box(f"Rose spoke{k}", -0.0068, 0.0068, TY0 + 0.0026, TY0 + 0.0034, 0.066 - 0.0004, 0.066 + 0.0004, trim)
        o.data.transform(Matrix.Translation((0, 0, -0.066)))
        o.rotation_euler = (0, a, 0); o.location = (0, 0, 0.066)

    # clock
    cz = 0.0945
    xk.prim("cylinder", "Clock face", clockf, loc=(0, TY0 - 0.0006, cz), rot=(math.pi / 2, 0, 0), radius=0.0088, depth=0.0014, vertices=40)
    xk.prim("torus", "Clock bezel", gold, loc=(0, TY0 - 0.0013, cz), rot=(math.pi / 2, 0, 0), major_radius=0.0088, minor_radius=0.0006,
            major_segments=40, minor_segments=6)
    for k in range(12):
        a = 2 * math.pi * k / 12
        o = box(f"Tick{k}", -0.0003, 0.0003, -0.0003, 0.0003, -0.0009, 0.0009, iron)
        o.location = (0.0068 * math.sin(a), TY0 - 0.0014, cz + 0.0068 * math.cos(a)); o.rotation_euler = (0, a, 0)
    for nm, ln, a in (("Hour hand", 0.0042, math.radians(300)), ("Minute hand", 0.0062, math.radians(0))):
        o = box(nm, -0.00035, 0.00035, -0.0002, 0.0002, 0, ln, iron)
        o.location = (0, TY0 - 0.0015, cz); o.rotation_euler = (0, a, 0)

    # door: plank leaves in the arched recess, iron straps, ring pulls, stone arch, step, wreath
    prism("Door", arch(dw - 0.0004, dh, 'round', 12, 0, Z0 + 0.003), 'y', TY0 + 0.0014, TY0 + 0.0031, wood)
    for o in bpy.data.objects:
        if o.name == "Door": planar_uv(o, 0.02)
    box("Door split", -0.0003, 0.0003, TY0 + 0.0011, TY0 + 0.0015, Z0 + 0.003, Z0 + 0.003 + dh + dw / 2 - 0.0005, iron)
    for zz in (Z0 + 0.008, Z0 + 0.018):
        for s in (-1, 1):
            x0, x1 = sorted((s * 0.0012, s * 0.0075))
            box(f"Strap{zz}{s}", x0, x1, TY0 + 0.001, TY0 + 0.0015, zz - 0.0005, zz + 0.0005, iron)
    for s in (-1, 1):
        xk.prim("torus", f"Ring pull{s}", iron, loc=(s * 0.0022, TY0 + 0.0008, Z0 + 0.0135), rot=(math.pi / 2, 0, 0),
                major_radius=0.0011, minor_radius=0.00025, major_segments=16, minor_segments=6)
    prism("Door arch", hood(dw, dh, 'round', 0.0022, 0, Z0 + 0.003, drop=dh, n=12), 'y', TY0 - 0.0014, TY0 + 0.0004, trim)
    st1 = box("Step1", -0.014, 0.014, TY0 - 0.009, TY0 + 0.001, Z0 - 0.001, Z0 + 0.0015, trim)
    st2 = box("Step2", -0.011, 0.011, TY0 - 0.0045, TY0 + 0.001, Z0 + 0.0015, Z0 + 0.003, trim)
    for o in (st1, st2): xk.bevel(o, 0.0005, 2)
    lump("Step snow L", (-0.012, TY0 - 0.006, Z0 + 0.0015), 0.0035, 0.0035, 0.0014, snow)
    lump("Step snow R", (0.0125, TY0 - 0.003, Z0 + 0.003), 0.0028, 0.0025, 0.0012, snow)
    wz_ = Z0 + 0.003 + dh + dw / 2 + 0.0095
    xk.prim("torus", "Wreath", wreath_g, loc=(0, TY0 - 0.0016, wz_), rot=(math.pi / 2, 0, 0), major_radius=0.0042, minor_radius=0.0014,
            major_segments=32, minor_segments=10)
    for k in range(10):  # holly berries
        a = 2 * math.pi * k / 10 + 0.3
        xk.prim("uv_sphere", f"Berry{k}", red, loc=(0.0045 * math.cos(a), TY0 - 0.0029, wz_ + 0.0045 * math.sin(a)), radius=0.00055,
                segments=8, ring_count=5)
    for s in (-1, 1):
        lump(f"Bow loop{s}", (s * 0.0018, TY0 - 0.003, wz_ - 0.0042), 0.0017, 0.0007, 0.0011, red)
        tail = xk.tube(f"Bow tail{s}", [(s * 0.0004, TY0 - 0.003, wz_ - 0.0042), (s * 0.0013, TY0 - 0.0031, wz_ - 0.0068),
                                        (s * 0.0019, TY0 - 0.003, wz_ - 0.0088)], 0.00045, red)
    lump("Bow knot", (0, TY0 - 0.0033, wz_ - 0.0042), 0.0008, 0.0008, 0.0008, red)

    # ---- shovelled path, lamp post, fir trees
    pth = box("Path", -0.0085, 0.0085, -0.0945, TY0 - 0.008, Z0 - 0.0006, Z0 + 0.0004, path)
    xk.bevel(pth, 0.0008, 2)
    for s in (-1, 1):
        for k in range(4):
            lump(f"Bank{s}{k}", (s * 0.0108, -0.091 + k * 0.0045, Z0 + 0.0002), 0.0028, 0.0034, 0.0016, snow)
    lamp_post("Lamp", 0.016, -0.089, Z0, 0.042, iron, warm, snow)
    fir_tree("FirL", -0.044, -0.076, Z0 - 0.0005, 0.062, 0.0145, green, snow, bark)
    fir_tree("FirR", 0.047, -0.07, Z0 - 0.0005, 0.05, 0.012, green, snow, bark)
    fir_tree("FirB", 0.053, 0.069, Z0 - 0.0005, 0.044, 0.0092, green, snow, bark)

    # centre on X/Y
    bpy.context.view_layer.update()
    mn, mx = xk._bounds()
    off = Vector(((mn.x + mx.x) / 2, (mn.y + mx.y) / 2, mn.z))
    for o in bpy.context.scene.objects:
        if o.parent is None: o.location -= off
