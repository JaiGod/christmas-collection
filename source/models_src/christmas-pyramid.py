"""Erzgebirge 3-tier Christmas pyramid (Weihnachtspyramide).
Reference: traditional Seiffen/Erzgebirge 3-tier candle pyramids (~45-50 cm tall incl. propeller,
~30 cm base, 6 candles 14 mm on the base corners, propeller ~38 cm span). Fixed hexagonal frame of
turned spindles; a brass shaft standing in a glass-bead bearing carries three rotating discs with
turned figures and the angled-blade propeller (Flügelrad) driven by the candles' warm air."""
import math, bmesh
import numpy as np
import xk

META = dict(name="Erzgebirge Christmas Pyramid", category="Decorations",
            real_size="approx. 47 cm tall, 30 cm across the base, 38 cm propeller span",
            description="Three-tier German wooden candle pyramid: hexagonal frame on turned spindles, six candles, "
                        "brass shaft on a glass bearing, three rotating discs of turned figures and an 8-blade propeller.",
            reference="Traditional Erzgebirge (Seiffen) 3-tier Weihnachtspyramide with 14 mm candles")

# ---------------------------------------------------------------- helpers (own)
def wood_tex(base=(0.62, 0.45, 0.28), dark=(0.42, 0.27, 0.15), n=512, seed=1):
    rng = np.random.default_rng(seed)
    y = np.linspace(0, 1, n)[:, None]; x = np.linspace(0, 1, n)[None, :]
    warp = 0.03 * np.sin(x * 9 + rng.random() * 6) + 0.015 * np.sin(x * 23 + 1.3)
    rings = np.sin((y + warp) * 2 * math.pi * 26 + 3 * np.sin(x * 4)) * 0.5 + 0.5
    fine = rng.random((n, 1)) * 0.25
    t = np.clip(rings ** 3 * 0.75 + fine, 0, 1)
    img = np.zeros((n, n, 4), np.float32)
    for c in range(3): img[..., c] = base[c] * (1 - t) + dark[c] * t
    img[..., 3] = 1
    return img

def uv_cyl(o, scale=6.0):
    """Cylindrical UV: U around Z, V along Z (grain runs along the turned piece)."""
    me = o.data
    uvl = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        for li in poly.loop_indices:
            v = me.vertices[me.loops[li].vertex_index].co
            u = (math.atan2(v.y, v.x) / (2 * math.pi)) + 0.5
            uvl.data[li].uv = (u, v.z * scale)

def uv_plan(o, scale=4.0):
    me = o.data
    uvl = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        n = poly.normal
        for li in poly.loop_indices:
            v = me.vertices[me.loops[li].vertex_index].co
            if abs(n.z) > 0.5: uvl.data[li].uv = (v.y * scale, v.x * scale)
            else: uvl.data[li].uv = (v.z * scale * 3, (v.x + v.y) * scale)

def ngon_prism(name, pts2d, z0, z1, m=None, smooth=False):
    bm = bmesh.new()
    bot = [bm.verts.new((x, y, z0)) for x, y in pts2d]
    top = [bm.verts.new((x, y, z1)) for x, y in pts2d]
    bm.faces.new(list(reversed(bot))); bm.faces.new(top)
    k = len(pts2d)
    for i in range(k):
        bm.faces.new((bot[i], bot[(i + 1) % k], top[(i + 1) % k], top[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m, smooth)

def hex_pts(r, rot=0.0, n=6):
    return [(r * math.cos(rot + 2 * math.pi * i / n), r * math.sin(rot + 2 * math.pi * i / n)) for i in range(n)]

def hex_ring(name, r_out, r_in, z0, z1, m):
    """Hexagonal frame plate with round centre opening (shaft passes through)."""
    bm = bmesh.new()
    outer = hex_pts(r_out)
    seg = 36
    inner = []
    # build as 6 quads strips sampled: sample outer hex at 36 pts so it pairs with inner circle
    for i in range(seg):
        a = 2 * math.pi * i / seg
        # point on hexagon along ray a
        sector = math.floor(a / (math.pi / 3))
        a0 = sector * math.pi / 3
        apo = r_out * math.cos(math.pi / 6)
        rr = apo / math.cos(a - a0 - math.pi / 6)
        inner.append(((rr * math.cos(a), rr * math.sin(a)), (r_in * math.cos(a), r_in * math.sin(a))))
    vb = [(bm.verts.new((o[0], o[1], z0)), bm.verts.new((i[0], i[1], z0)),
           bm.verts.new((o[0], o[1], z1)), bm.verts.new((i[0], i[1], z1))) for o, i in inner]
    for k in range(seg):
        a, b = vb[k], vb[(k + 1) % seg]
        bm.faces.new((a[0], b[0], b[1], a[1]))  # bottom
        bm.faces.new((a[2], a[3], b[3], b[2]))  # top
        bm.faces.new((a[0], a[2], b[2], b[0]))  # outer wall
        bm.faces.new((a[1], b[1], b[3], a[3]))  # inner wall
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    o = xk.from_bmesh(name, bm, m, smooth=False)
    return o

def spindle(name, h, r, m, z0=0.0, seg=20):
    """Turned column: base bead, slim shaft with beads and a vase, top bead."""
    p = [(0, 0), (r * 1.25, 0), (r * 1.3, 0.04 * h), (r * 0.95, 0.07 * h), (r * 1.15, 0.10 * h), (r * 0.7, 0.14 * h),
         (r * 0.6, 0.30 * h), (r * 1.05, 0.42 * h), (r * 1.1, 0.48 * h), (r * 0.8, 0.56 * h), (r * 0.55, 0.62 * h),
         (r * 0.55, 0.80 * h), (r * 0.95, 0.86 * h), (r * 0.6, 0.90 * h), (r * 1.2, 0.95 * h), (r * 1.25, h), (0, h)]
    o = xk.lathe(name, [(a, b + z0) for a, b in p], m, segments=seg)
    return o

def wood_part(o, m):
    uv_cyl(o); xk.assign(o, m); return o

# ---------------------------------------------------------------- figures
def figure_person(name, x, y, z, rot, coat, hat, face, h=0.05):
    """Turned Erzgebirge figure: conical coat, ball head, hat; arms as small cylinders."""
    p = [(0, 0), (h * 0.24, 0), (h * 0.24, 0.05 * h), (h * 0.20, 0.25 * h), (h * 0.13, 0.62 * h), (h * 0.10, 0.70 * h), (0, 0.70 * h)]
    body = xk.lathe(name + "_coat", p, coat, segments=24)
    head = xk.prim("uv_sphere", name + "_head", face, loc=(0, 0, 0.79 * h), radius=h * 0.12, segments=16, ring_count=10)
    hatp = [(0, 0.86 * h), (h * 0.16, 0.86 * h), (h * 0.16, 0.88 * h), (h * 0.09, 0.89 * h), (h * 0.08, 1.0 * h), (0, 1.0 * h)]
    ht = xk.lathe(name + "_hat", hatp, hat, segments=20)
    arm = xk.prim("cylinder", name + "_arms", coat, loc=(0, 0, 0.55 * h), rot=(0, math.pi / 2, 0), radius=h * 0.045, depth=h * 0.36, vertices=10)
    parts = [body, head, ht, arm]
    for o in parts:
        o.rotation_euler.z += rot
        o.location = (o.location.x + x, o.location.y + y, o.location.z + z)
    return parts

def figure_tree(name, x, y, z, green, wood, h=0.06):
    # turned "Bäumchen": stacked shaved cones on a trunk
    trunk = xk.lathe(name + "_trunk", [(0, 0), (h * 0.12, 0), (h * 0.12, 0.04 * h), (h * 0.04, 0.06 * h), (h * 0.04, 0.2 * h), (0, 0.2 * h)], wood, segments=16)
    tiers = []
    for i, (zb, rb) in enumerate([(0.15, 0.30), (0.42, 0.24), (0.66, 0.17)]):
        tiers.append(xk.lathe(name + f"_t{i}", [(0, zb * h), (rb * h, zb * h), (rb * h * 0.85, (zb + 0.04) * h), (0, (zb + 0.36) * h)], green, segments=16))
    for o in [trunk] + tiers:
        o.location = (x, y, z)
    return [trunk] + tiers

def figure_sheep(name, x, y, z, rot, wool, dark):
    b = xk.prim("uv_sphere", name + "_body", wool, loc=(0, 0, 0.014), radius=0.011, segments=14, ring_count=8)
    b.scale = (1.35, 0.85, 0.8)
    hd = xk.prim("uv_sphere", name + "_head", dark, loc=(0.016, 0, 0.019), radius=0.0055, segments=10, ring_count=6)
    hd.scale = (1.3, 0.85, 0.9)
    legs = []
    for lx in (-0.008, 0.008):
        for ly in (-0.004, 0.004):
            legs.append(xk.prim("cylinder", name + "_leg", dark, loc=(lx, ly, 0.004), radius=0.0016, depth=0.008, vertices=6))
    parts = [b, hd] + legs
    c, s = math.cos(rot), math.sin(rot)
    for o in parts:
        lx, ly = o.location.x, o.location.y
        o.location = (x + lx * c - ly * s, y + lx * s + ly * c, z + o.location.z)
        o.rotation_euler.z += rot
    return parts

# ---------------------------------------------------------------- build
def build():
    wood = xk.image_mat("Linden wood", wood_tex(), rough=0.55)
    wood_dark = xk.image_mat("Stained beech", wood_tex((0.36, 0.20, 0.10), (0.22, 0.11, 0.05), seed=4), rough=0.45, coat=0.2)
    green = xk.mat("Painted green", (0.05, 0.22, 0.09), rough=0.5)
    red = xk.mat("Painted red", (0.45, 0.04, 0.03), rough=0.45, coat=0.2)
    brass = xk.mat("Brass", (0.85, 0.66, 0.33), rough=0.28, metal=1.0)
    glassb = xk.mat("Bearing glass", (0.9, 0.95, 1.0), rough=0.05, trans=1.0, ior=1.5)
    wax = xk.mat("Candle wax", (0.93, 0.88, 0.75), rough=0.4, sss=0.25)
    wick = xk.mat("Wick", (0.03, 0.03, 0.03), rough=0.9)
    flame = xk.mat("Flame", (1.0, 0.65, 0.2), rough=0.5, emit=(1.0, 0.6, 0.18), emit_strength=12)
    skin = xk.mat("Painted skin", (0.85, 0.62, 0.48), rough=0.5)
    black = xk.mat("Painted black", (0.02, 0.02, 0.02), rough=0.4)
    blue = xk.mat("Painted blue", (0.05, 0.12, 0.35), rough=0.5)
    cream = xk.mat("Painted cream", (0.85, 0.80, 0.68), rough=0.6)
    wool = xk.mat("Wool white", (0.88, 0.86, 0.80), rough=0.9, sheen=0.5)

    # --- base plate: hexagon 300 mm across corners, 20 mm thick, routed red edge band
    R0 = 0.15
    base = ngon_prism("Base plate", hex_pts(R0), 0.0, 0.016, None); uv_plan(base); xk.assign(base, wood_dark); xk.bevel(base, 0.002, 2)
    band = ngon_prism("Base top step", hex_pts(R0 - 0.008), 0.016, 0.020, None); uv_plan(band); xk.assign(band, wood); xk.bevel(band, 0.0012, 2)
    zb = 0.020

    # --- 6 candle holders + candles at base corners (on a hex slightly inside the corners)
    for i, (cx, cy) in enumerate(hex_pts(R0 - 0.016)):
        cup = xk.lathe(f"Candle holder {i}", [(0, zb), (0.012, zb), (0.012, zb + 0.004), (0.009, zb + 0.006), (0.0085, zb + 0.016),
                                              (0.0105, zb + 0.020), (0.0095, zb + 0.022), (0.0071, zb + 0.022), (0.0071, zb + 0.008), (0, zb + 0.008)],
                       red, segments=24)
        cup.location = (cx, cy, 0)
        # 14 mm x 100 mm pyramid candle
        cz = zb + 0.008
        cd = xk.lathe(f"Candle {i}", [(0, cz), (0.007, cz), (0.007, cz + 0.096), (0.0062, cz + 0.099), (0, cz + 0.0995)], wax, segments=20)
        cd.location = (cx, cy, 0)
        w = xk.prim("cylinder", f"Wick {i}", wick, loc=(cx, cy, cz + 0.1015), radius=0.0006, depth=0.005, vertices=6)
        fl = xk.lathe(f"Flame {i}", [(0, 0), (0.0028, 0.003), (0.0032, 0.006), (0.0022, 0.011), (0.0008, 0.016), (0, 0.019)], flame, segments=12)
        fl.location = (cx, cy, cz + 0.1025)

    # --- tier geometry: (ceiling hex radius, column height, column hex radius)
    tiers = [(0.108, 0.145, 0.094), (0.082, 0.115, 0.068), (0.062, 0.095, 0.049)]
    z = zb
    ceil_z = []
    for t, (rc, hcol, rp) in enumerate(tiers):
        for i, (px, py) in enumerate(hex_pts(rp)):
            sp = spindle(f"Spindle {t}-{i}", hcol, 0.0055 if t == 0 else 0.0048, None, z0=0.0)
            wood_part(sp, wood)
            sp.location = (px, py, z)
        zc = z + hcol
        ring = hex_ring(f"Tier ceiling {t}", rc, 0.010, zc, zc + 0.010, None)
        uv_plan(ring); xk.assign(ring, wood); xk.bevel(ring, 0.0015, 2)
        # painted green edge band (decor strip glued on the ceiling edge)
        edge = hex_ring(f"Ceiling edge band {t}", rc + 0.002, rc - 0.003, zc + 0.002, zc + 0.008, green)
        ceil_z.append(zc + 0.010)
        z = zc + 0.010
    ztop = z
    # finials on top-tier column heads
    for i, (px, py) in enumerate(hex_pts(tiers[2][0] - 0.007)):
        f = xk.lathe(f"Finial {i}", [(0, 0), (0.0055, 0), (0.0055, 0.003), (0.0035, 0.006), (0.0050, 0.011), (0.0025, 0.017), (0.0012, 0.022), (0, 0.024)], None, segments=16)
        wood_part(f, wood); f.location = (px, py, ztop)

    # --- rotating assembly: glass bearing + brass shaft
    xk.prim("uv_sphere", "Glass bearing", glassb, loc=(0, 0, zb + 0.004), radius=0.0045, segments=16, ring_count=10)
    shaft_top = ztop + 0.050
    xk.prim("cylinder", "Brass shaft", brass, loc=(0, 0, (zb + 0.006 + shaft_top) / 2), radius=0.0022, depth=shaft_top - zb - 0.006, vertices=12)
    # bearing bushes in each ceiling
    for t, zc in enumerate(ceil_z):
        xk.prim("cylinder", f"Bushing {t}", brass, loc=(0, 0, zc - 0.005), radius=0.0045, depth=0.011, vertices=16)

    # rotating discs (Teller) with turned hub
    disc_z = [zb + 0.012, ceil_z[0] + 0.010, ceil_z[1] + 0.010]
    disc_r = [0.086, 0.058, 0.040]
    for t, (dz, dr) in enumerate(zip(disc_z, disc_r)):
        d = xk.lathe(f"Rotating disc {t}", [(0.0022, dz), (dr, dz), (dr, dz + 0.006), (0.0022, dz + 0.006)], None, segments=64, smooth=False)
        uv_plan(d); xk.assign(d, wood); xk.bevel(d, 0.0012, 2)
        hub = xk.lathe(f"Disc hub {t}", [(0.0022, dz + 0.006), (0.010, dz + 0.006), (0.010, dz + 0.009), (0.006, dz + 0.016), (0.0022, dz + 0.018)], None, segments=24)
        wood_part(hub, wood_dark)
        # green painted ground ring (meadow) on disc top
        g = xk.lathe(f"Disc meadow {t}", [(0.012, dz + 0.0062), (dr - 0.004, dz + 0.0062), (dr - 0.004, dz + 0.0068), (0.012, dz + 0.0068)], green, segments=64, smooth=False)

    # figures — tier 0: carolers & trees ; tier 1: shepherd + sheep ; tier 2: small trees
    zf = disc_z[0] + 0.0068
    coats = [red, blue, green, red]
    k = 0
    for i in range(8):
        a = 2 * math.pi * i / 8 + 0.2
        x, y = 0.068 * math.cos(a), 0.068 * math.sin(a)
        if i % 2 == 0:
            figure_person(f"Caroler {i}", x, y, zf, a + math.pi / 2, coats[k % 4], black, skin, h=0.058); k += 1
        else:
            figure_tree(f"Tree A{i}", x, y, zf, green, wood_dark, h=0.062)
    zf = disc_z[1] + 0.0068
    figure_person("Shepherd", 0.044 * math.cos(0.3), 0.044 * math.sin(0.3), zf, 0.3 + math.pi / 2, cream, black, skin, h=0.050)
    for i in range(5):
        a = 0.3 + 2 * math.pi * (i + 1) / 6
        figure_sheep(f"Sheep {i}", 0.046 * math.cos(a), 0.046 * math.sin(a), zf, a + math.pi / 2, wool, black)
    zf = disc_z[2] + 0.0068
    for i in range(4):
        a = 2 * math.pi * i / 4 + 0.5
        figure_tree(f"Tree C{i}", 0.030 * math.cos(a), 0.030 * math.sin(a), zf, green, wood_dark, h=0.045)

    # --- propeller (Flügelrad): turned hub, 8 inclined thin blades on arms, top finial
    zh = shaft_top
    hub = xk.lathe("Propeller hub", [(0, zh - 0.012), (0.013, zh - 0.012), (0.016, zh - 0.006), (0.016, zh + 0.004), (0.010, zh + 0.008), (0, zh + 0.008)], None, segments=32)
    wood_part(hub, wood_dark)
    nbl = 8
    for i in range(nbl):
        a = 2 * math.pi * i / nbl
        # arm (round dowel) from hub to blade
        arm = xk.prim("cylinder", f"Blade arm {i}", None, loc=(0.045 * math.cos(a), 0.045 * math.sin(a), zh - 0.002),
                      rot=(0, math.pi / 2, a), radius=0.0022, depth=0.060, vertices=8)
        wood_part(arm, wood)
        # blade: thin slab 100 x 34 x 2.5 mm, pitched 30 deg about its radial axis
        bl = xk.prim("cube", f"Blade {i}", None, loc=(0, 0, 0), size=1.0)
        bl.scale = (0.110, 0.036, 0.0025)
        xk.apply_mods(bl)
        bpy_apply_scale(bl)
        # round the blade tip slightly
        uv_plan(bl, 6); xk.assign(bl, wood)
        xk.bevel(bl, 0.0009, 2)
        bl.rotation_euler = (math.radians(30), 0, a)
        bl.location = (0.130 * math.cos(a), 0.130 * math.sin(a), zh - 0.002)
    fin = xk.lathe("Top finial", [(0, zh + 0.008), (0.006, zh + 0.008), (0.0035, zh + 0.014), (0.0075, zh + 0.024), (0.004, zh + 0.034), (0.0015, zh + 0.044), (0, zh + 0.047)], red, segments=24)

def bpy_apply_scale(o):
    import bpy
    for ob in bpy.context.selected_objects: ob.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
