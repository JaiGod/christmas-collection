"""Christmas place setting: gold beaded charger, rimmed dinner + salad plate, rolled linen napkin
in a brass ring, sterling-style flatware (salad fork, dinner fork, knife, soup spoon) and a red-wine glass.
Sizes follow standard formal dinnerware: 13 in charger, 10.5 in dinner plate, 8 in salad plate,
~200 mm dinner fork, ~235 mm dinner knife, ~180 mm spoon, ~215 mm red-wine glass."""
import math, bmesh, bpy
import xk

META = dict(name="Christmas Place Setting", category="Table & Dining",
            real_size="approx. 48 x 40 cm footprint; 330 mm charger, 270 mm dinner plate, 205 mm salad plate, 215 mm tall wine glass",
            description="Formal holiday place setting: gold beaded charger, gilt-rimmed porcelain dinner and salad plates, "
                        "red linen napkin pulled through a brass ring, silver salad fork, dinner fork, knife and soup spoon, and a glass of red wine.",
            reference="Standard formal table-setting layout (forks left, knife blade-in and spoon right, glass above the knife); "
                      "13 in charger, 10.5 in dinner plate, 8 in salad plate, Old-English-style flatware proportions")

MM = 0.001

def interp(tab, x):
    if x <= tab[0][0]: return tab[0][1]
    for (x0, y0), (x1, y1) in zip(tab, tab[1:]):
        if x <= x1:
            t = (x - x0) / (x1 - x0); t = t * t * (3 - 2 * t)
            return y0 + (y1 - y0) * t
    return tab[-1][1]

def flat_piece(name, outline, thick, m, zfun, tfun, dish=None):
    """outline: [(x,y)] mm polygon in top view (x = along length). Extruded, then sliced and bent."""
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '2D'; cu.fill_mode = 'BOTH'
    cu.extrude = thick * MM / 2
    sp = cu.splines.new('POLY'); sp.points.add(len(outline) - 1)
    for p, (x, y) in zip(sp.points, outline): p.co = (x * MM, y * MM, 0, 1)
    sp.use_cyclic_u = True
    o = xk.link(bpy.data.objects.new(name, cu))
    o = xk.to_mesh(o)
    bm = bmesh.new(); bm.from_mesh(o.data)
    xs = [p[0] for p in outline]; ys = [p[1] for p in outline]
    x = min(xs) + 2.5
    while x < max(xs):
        g = bm.verts[:] + bm.edges[:] + bm.faces[:]
        bmesh.ops.bisect_plane(bm, geom=g, plane_co=(x * MM, 0, 0), plane_no=(1, 0, 0))
        x += 2.5
    if dish:
        y = min(ys) + 3
        while y < max(ys):
            g = bm.verts[:] + bm.edges[:] + bm.faces[:]
            bmesh.ops.bisect_plane(bm, geom=g, plane_co=(0, y * MM, 0), plane_no=(0, 1, 0))
            y += 3
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    for v in bm.verts:
        xm, ym = v.co.x / MM, v.co.y / MM
        zc = v.co.z / (thick * MM / 2)  # -1..1
        t = tfun(xm)
        z = zc * t / 2 + zfun(xm)
        if dish: z -= dish(xm, ym)
        v.co.z = z * MM
    bm.to_mesh(o.data); bm.free()
    xk.shade_smooth(o); xk.assign(o, m)
    return o

def handle_hw(x, neck):
    # Old-English style handle: wide rounded tip, tapering to the neck
    return interp([(0, 4.0), (2, 8.0), (8, 10.5), (25, 10.0), (70, 7.5), (neck - 8, 4.2), (neck, 3.0)], x)

def handle_outline(neck, step=4):
    up = []
    x = 0
    while x <= neck:
        up.append((x, handle_hw(x, neck))); x += step
    return up

def make_fork(name, L, neck, headw, m):
    up = handle_outline(neck)
    head_start = neck + 6
    xs = [neck + 2, neck + 6, neck + 12, neck + 18]
    for x in xs: up.append((x, interp([(neck, 3.0), (neck + 8, 6.0), (neck + 20, headw / 2)], x)))
    root = L - 36
    n, tw = 4, (headw - 3 * 2.2) / 4
    gap = 2.2
    # top edge to tip of first tine
    up.append((root - 4, headw / 2))
    pts = list(up)
    ytop = headw / 2
    for i in range(n):
        y0 = ytop - i * (tw + gap); y1 = y0 - tw
        pts += [(L - 3, y0), (L, y0 - tw * 0.45), (L - 3, y1 + 0.2)] if i in (0, n - 1) else [(L - 2, y0), (L - 0.5, y0 - tw * 0.5), (L - 2, y1)]
        if i < n - 1:
            pts += [(root + 1.2, y1), (root, y1 - gap / 2), (root + 1.2, y1 - gap)]
    pts[-1] = pts[-1]
    lo = [(x, -y) for (x, y) in reversed(up)]
    pts += lo
    zf = lambda x: 7.0 * max(0, (neck - 30 - x) / (neck - 30)) ** 2 + 11.0 * max(0, (x - neck) / (L - neck)) ** 1.6 + 1.6
    tf = lambda x: interp([(0, 2.6), (neck - 10, 3.2), (neck, 3.0), (neck + 15, 1.9), (L, 1.4)], x)
    return flat_piece(name, pts, 2.0, m, zf, tf)

def make_knife(name, L, m):
    hl = 128
    up = [(x, interp([(0, 4.5), (2, 8.5), (8, 10.0), (60, 9.5), (110, 7.6), (hl - 4, 6.0), (hl, 5.0)], x)) for x in range(0, hl + 1, 4)]
    up += [(hl + 4, 4.0), (hl + 8, 4.5)]
    bx = [hl + 14, hl + 40, L - 30, L - 14, L - 6, L - 2, L]
    spine = [(x, interp([(hl + 14, 5.0), (L - 30, 5.5), (L - 10, 3.0), (L, -2.0)], x)) for x in bx]
    edge = [(x, interp([(hl + 8, -4.5), (hl + 20, -10.5), (L - 40, -10.0), (L - 12, -6.5), (L - 1, -2.6)], x)) for x in reversed(bx[:-1])]
    lo = [(hl + 8, -4.5), (hl + 4, -4.0)] + [(x, -y) for (x, y) in reversed(up)]
    pts = up + spine + edge + lo
    pts = [(x, -y) for (x, y) in reversed(pts)]  # mirror: cutting edge faces the plate (left side when laid right of plate)
    zf = lambda x: 6.0 * max(0, (90 - x) / 90) ** 2 + 2.0
    tf = lambda x: interp([(0, 4.2), (60, 5.0), (hl, 4.0), (hl + 10, 2.0), (L - 20, 1.4), (L, 0.8)], x)
    return flat_piece(name, pts, 2.0, m, zf, tf)

def make_spoon(name, L, neck, bw, m):
    up = handle_outline(neck)
    bl = L - neck - 4
    cx = neck + 4 + bl * 0.55
    a1, a2 = bl * 0.55, bl * 0.45
    pts = list(up)
    bowl = []
    for i in range(0, 41):
        t = math.pi * i / 40
        # egg-shaped bowl: narrower toward the neck
        x = cx - a1 * math.cos(t) if t < math.pi / 2 else cx - a2 * math.cos(t)
        bowl.append((x, (bw / 2) * math.sin(t)))
    bowl = [p for p in bowl if p[0] > neck + 1.5 or p[1] > 3]
    pts += [b for b in bowl if b[1] >= 3.0 or b[0] > cx]
    pts += [(x, -y) for (x, y) in reversed(pts[len(up):][:-1])][:0]
    # mirror bowl + handle
    top = pts
    full = top + [(x, -y) for (x, y) in reversed(top) if y > 0.01]
    def dish(x, y):
        a = a1 if x < cx else a2
        r2 = ((x - cx) / a) ** 2 + (y / (bw / 2)) ** 2
        return 8.0 * max(0.0, 1 - r2) if r2 < 1 else 0.0
    zf = lambda x: 7.0 * max(0, (neck - 30 - x) / (neck - 30)) ** 2 + 9.0 + 0.0 * x if x > neck + 4 else 7.0 * max(0, (neck - 30 - x) / (neck - 30)) ** 2 + 1.6 + 7.4 * max(0, (x - neck + 6) / 10) ** 2
    def zf(x):
        base = 7.0 * max(0, (neck - 30 - x) / (neck - 30)) ** 2 + 1.6
        lift = 9.4 * min(1, max(0, (x - (neck - 12)) / 22)) ** 2
        return base + lift
    tf = lambda x: interp([(0, 2.6), (neck - 10, 3.2), (neck, 3.0), (neck + 15, 1.6), (L, 1.4)], x)
    return flat_piece(name, full, 2.0, m, zf, tf, dish=dish)

def plate_profile(R, depth, h):
    """Closed lathe profile for a rimmed porcelain plate with foot ring. R outer radius, h total height."""
    k = R / 0.135
    p = [(0, 0.0032), (0.066 * k, 0.0032), (0.068 * k, 0.0), (0.073 * k, 0.0), (0.0755 * k, 0.003),
         (0.088 * k, 0.0055), (0.102 * k, 0.0095), (0.125 * k, h - 0.0045), (R - 0.0015, h - 0.0012), (R, h - 0.0002),
         (R - 0.0012, h + 0.0004), (0.124 * k, h - 0.0012), (0.101 * k, depth + 0.0035), (0.09 * k, depth + 0.0012), (0.08 * k, depth), (0, depth)]
    return p

def surf_z(prof, r):
    # top surface (second half of the profile) height at radius r
    top = [(rr, zz) for (rr, zz) in prof[10:]][::-1]
    top = sorted(top)
    for (r0, z0), (r1, z1) in zip(top, top[1:]):
        if r0 <= r <= r1: return z0 + (z1 - z0) * (r - r0) / (r1 - r0 + 1e-12)
    return top[-1][1]

def build():
    porcelain = xk.mat("Porcelain", (0.93, 0.92, 0.88), rough=0.12, coat=0.6)
    gilt = xk.mat("Gilt rim", (0.86, 0.66, 0.30), rough=0.22, metal=1.0)
    charger_m = xk.mat("Charger gold", (0.78, 0.58, 0.26), rough=0.3, metal=1.0)
    silver = xk.mat("Sterling silver", (0.93, 0.93, 0.92), rough=0.16, metal=1.0)
    linen = xk.mat("Red linen", (0.2, 0.006, 0.01), rough=0.88, sheen=0.15)
    brass = xk.mat("Napkin ring brass", (0.82, 0.62, 0.3), rough=0.25, metal=1.0)
    glass = xk.mat("Glass clear", (0.97, 0.99, 0.98), rough=0.02, trans=1.0, ior=1.5)
    wine = xk.mat("Red wine", (0.30, 0.01, 0.03), rough=0.03, trans=0.85, ior=1.34)
    holly = xk.mat("Holly leaf", (0.03, 0.16, 0.05), rough=0.35, coat=0.5)
    berry = xk.mat("Holly berry", (0.55, 0.01, 0.02), rough=0.2, coat=0.8)

    # --- charger 330 mm, beaded rim
    Rc = 0.165
    ch = [(0, 0.0), (Rc - 0.012, 0.0), (Rc - 0.004, 0.006), (Rc, 0.0095), (Rc - 0.002, 0.012), (Rc - 0.008, 0.0105),
          (Rc - 0.02, 0.006), (Rc - 0.035, 0.0035), (0, 0.0035)]
    xk.lathe("Charger", ch, charger_m, segments=128)
    bead = xk.prim("ico_sphere", "Bead", charger_m, subdivisions=2, radius=0.0024)
    nb = 150
    for i in range(nb):
        a = 2 * math.pi * i / nb
        r = Rc - 0.0058
        xk.dup(bead, loc=(r * math.cos(a), r * math.sin(a), 0.0112))
    # --- dinner plate 270 mm
    z0 = 0.0035 + 0.0003
    dp = plate_profile(0.135, 0.0072, 0.022)
    d = xk.lathe("Dinner plate", dp, porcelain, segments=128); d.location.z = z0
    gr = xk.prim("torus", "Dinner gilt band", gilt, major_radius=0.1318, minor_radius=0.0011, major_segments=128, minor_segments=8,
                 loc=(0, 0, z0 + 0.0214))
    # --- salad plate 205 mm on dinner well
    z1 = z0 + 0.0072 + 0.0003
    sp = plate_profile(0.1025, 0.0062, 0.018)
    s = xk.lathe("Salad plate", sp, porcelain, segments=112); s.location.z = z1
    xk.prim("torus", "Salad gilt band", gilt, major_radius=0.1000, minor_radius=0.0010, major_segments=112, minor_segments=8,
            loc=(0, 0, z1 + 0.0175))
    # --- rolled napkin pulled through a ring, lying across the salad plate (axis along X)
    Ln = 0.168
    bm = bmesh.new()
    seg, nst = 72, 64
    rings = []
    for j in range(nst + 1):
        u = j / nst; x = (u - 0.5) * Ln
        f = abs(x) / (Ln / 2)
        r = 0.0135 + 0.019 * f ** 1.6
        if f > 0.93: r *= math.sqrt(max(0.0, 1 - ((f - 0.93) / 0.07) ** 2)) * 0.6 + 0.4
        amp = 0.05 + 0.35 * f ** 1.5
        ring = []
        for i in range(seg):
            a = 2 * math.pi * i / seg
            rr = r * (1 + amp * 0.5 * math.cos(7 * a + 0.6 * f) + amp * 0.18 * math.cos(13 * a))
            ring.append((x, rr * math.cos(a), rr * math.sin(a)))
        rings.append(ring)
    vs = [[bm.verts.new(p) for p in ring] for ring in rings]
    for r0, r1 in zip(vs, vs[1:]):
        for i in range(seg): bm.faces.new((r0[i], r0[(i + 1) % seg], r1[(i + 1) % seg], r1[i]))
    for ring, sgn in ((vs[0], -1), (vs[-1], 1)):
        c = bm.verts.new((ring[0].co.x + sgn * 0.003, 0, 0))
        for i in range(seg): bm.faces.new((ring[i], ring[(i + 1) % seg], c))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    zc = z1 + 0.0062 + 0.0165
    for v in bm.verts:
        v.co.z += zc
        floor = z1 + surf_z(sp, abs(v.co.x)) + 0.0008
        if v.co.z < floor: v.co.z = floor + (v.co.z - floor) * 0.08
    xk.from_bmesh("Linen napkin", bm, linen)
    # brass ring (hollow band, axis along X)
    rprof = [(0.0158, -0.014), (0.0182, -0.0142), (0.0188, -0.012), (0.0188, 0.012), (0.0182, 0.0142), (0.0158, 0.014)]
    ring = xk.lathe("Napkin ring", rprof + [(0.0158, -0.014)], brass, segments=96, cap=False)
    me = ring.data
    bm = bmesh.new(); bm.from_mesh(me)
    # close the band: bridge inner bottom/top rows already in profile; add end faces by bridging first/last rows
    bm.free()
    ring.rotation_euler = (0, math.pi / 2, 0); ring.location = (0, 0, zc)
    # small holly sprig on the ring
    for k, ang in enumerate((-0.5, 0.5)):
        lf = xk.prim("uv_sphere", f"Holly leaf {k}", holly, segments=16, ring_count=8, radius=1,
                     loc=(ang * 0.012, -0.004 * ang, zc + 0.0205), scale=(0.011, 0.0045, 0.0012), rot=(0, 0, ang * 0.9))
    for k, (bx, by) in enumerate(((0.0, 0.003), (0.0035, 0.0045), (-0.003, 0.005))):
        xk.prim("uv_sphere", f"Holly berry {k}", berry, segments=12, ring_count=8, radius=0.0032, loc=(bx, by, zc + 0.022))
    # --- flatware (laid along +Y, handles toward the diner)
    yb = -0.150
    def place(o, x, yoff=0.0, flip=False):
        o.rotation_euler = (0, 0, math.pi / 2 if not flip else math.pi / 2)
        o.location = (x, yb + yoff, 0)
        return o
    place(make_fork("Salad fork", 172, 100, 22, silver), -0.214, 0.03)
    place(make_fork("Dinner fork", 200, 118, 25, silver), -0.188)
    place(make_knife("Dinner knife", 235, silver), 0.186, flip=True)
    place(make_spoon("Soup spoon", 182, 110, 42, silver), 0.214)
    # --- red wine glass above the knife
    gp = [(0, 0.0), (0.0355, 0.0), (0.0372, 0.0014), (0.0355, 0.0028), (0.02, 0.0055), (0.008, 0.0105), (0.0042, 0.018),
          (0.0036, 0.06), (0.0037, 0.088), (0.0062, 0.097), (0.019, 0.105), (0.034, 0.122), (0.0425, 0.148), (0.0415, 0.178),
          (0.0372, 0.205), (0.0358, 0.2145), (0.0346, 0.2148), (0.0359, 0.2045), (0.0402, 0.178), (0.0411, 0.148),
          (0.0328, 0.1235), (0.0178, 0.107), (0.0055, 0.1012), (0, 0.1005)]
    gx, gy = 0.212, 0.178
    g = xk.lathe("Wine glass", gp, glass, segments=96); g.location = (gx, gy, 0)
    inner = gp[16:][::-1]  # (r,z) inner surface bottom->top
    def rin(z):
        for (r0, z0_), (r1, z1_) in zip(inner, inner[1:]):
            if z0_ <= z <= z1_: return r0 + (r1 - r0) * (z - z0_) / (z1_ - z0_)
        return inner[-1][0]
    wl = 0.133
    wp = [(0, 0.1009)] + [(rin(z) - 0.0003, z) for z in [0.1015, 0.104, 0.108, 0.113, 0.118, 0.123, 0.128, wl]] + [(0, wl)]
    w = xk.lathe("Red wine", wp, wine, segments=96); w.location = (gx, gy, 0)
    # --- centre the whole setting on X/Y
    bpy.context.view_layer.update()
    mn = [1e9, 1e9]; mx = [-1e9, -1e9]
    from mathutils import Vector
    for o in bpy.context.scene.objects:
        if o.type != 'MESH': continue
        for c in o.bound_box:
            wv = o.matrix_world @ Vector(c)
            mn = [min(mn[0], wv.x), min(mn[1], wv.y)]; mx = [max(mx[0], wv.x), max(mx[1], wv.y)]
    cx, cy = (mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2
    for o in bpy.context.scene.objects:
        if o.parent is None: o.location.x -= cx; o.location.y -= cy
    bpy.data.objects.remove(bead)
