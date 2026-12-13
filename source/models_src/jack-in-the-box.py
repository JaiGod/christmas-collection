"""Tin jack-in-the-box, lid sprung open, generic clown (no licensed character).
Construction follows the classic lithographed tin-plate toy: a five-sided tin box with rolled (beaded) top and
bottom edges, a lid hinged on rolled tin knuckles with a pin, a spring catch at the front, and a crank on the side
(stamped bushing, shaft, flat crank arm, turned wooden grip on a rivet) that drives the music movement.
Inside, a coil spring wrapped in a striped cotton sleeve carries a pleated ruff collar and a painted
composition clown head with yarn hair and a felt cap."""
import math, bmesh
import numpy as np
import bpy
from mathutils import Matrix, Vector
import xk

META = dict(name="Tin Jack-in-the-Box", category="Toys",
            real_size="125 mm (approx. 5 in) cube tin box; clown sprung to approx. 360 mm overall height",
            description="Lithographed tin jack-in-the-box with harlequin and star panels, rolled tin edges, hinged lid with knuckle hinge and catch, side crank with a turned wooden grip, and a clown on a striped fabric-covered spring with a pleated ruff and felt cap.",
            reference="Classic lithographed tin jack-in-the-box toys (e.g. Schylling tin 'Jester' and 'Classic' jack-in-the-box, about 5-5.5 in box, side crank playing 'Pop Goes the Weasel')")

W = 0.125         # outer box size
H = 0.125
T = 0.0008        # tin wall (real plate ~0.3 mm, thickened slightly for a robust mesh)
MM = 0.001

# ------------------------------------------------------------------ textures
def star_mask(x, y, cx, cy, R, r, rot=math.pi / 2):
    dx, dy = x - cx, y - cy
    rho = np.hypot(dx, dy); th = np.arctan2(dy, dx) - rot
    seg = 2 * math.pi / 5
    t = np.mod(th, seg); t = np.where(t > seg / 2, seg - t, t)
    qx, qy = rho * np.cos(t), rho * np.sin(t)
    px, py = R, 0.0
    ix, iy = r * math.cos(seg / 2), r * math.sin(seg / 2)
    cross = (ix - px) * (qy - py) - (iy - py) * (qx - px)
    return cross >= 0

def panel(kind, n=512):
    y, x = np.mgrid[0:n, 0:n] / (n - 1)
    navy = np.array([0.025, 0.05, 0.22]); red = np.array([0.55, 0.04, 0.035]); gold = np.array([0.82, 0.58, 0.12])
    yel = np.array([0.90, 0.68, 0.10]); cream = np.array([0.90, 0.84, 0.68]); green = np.array([0.03, 0.25, 0.10])
    img = np.zeros((n, n, 3)) + navy
    d = np.minimum(np.minimum(x, 1 - x), np.minimum(y, 1 - y))
    # outer red border band with white dots, then gold pinstripes framing the centre panel
    img[d < 0.085] = red
    for k in range(13):
        c = (k + 0.5) / 13
        for (px, py) in ((c, 0.042), (c, 0.958), (0.042, c), (0.958, c)):
            img[(x - px) ** 2 + (y - py) ** 2 < 0.012 ** 2] = cream
    img[(np.abs(d - 0.095) < 0.006)] = gold
    img[(np.abs(d - 0.145) < 0.004)] = gold
    inner = d > 0.149
    if kind == "harlequin":
        u, v = (x - 0.5) * 6, (y - 0.5) * 6
        a = np.floor(u + v); b = np.floor(u - v)
        diam = np.mod(a + b, 2) == 0
        col = np.where(diam[..., None], yel, red)
        # thin dark diamond outlines
        fu, fv = np.mod(u + v, 1), np.mod(u - v, 1)
        edge = (np.minimum(fu, 1 - fu) < 0.035) | (np.minimum(fv, 1 - fv) < 0.035)
        col = np.where(edge[..., None], navy, col)
        img[inner] = col[inner]
    elif kind == "stars":
        img[inner] = navy
        sm = star_mask(x, y, 0.5, 0.5, 0.25, 0.10)
        img[sm & inner] = gold
        for (cx, cy) in ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)):
            img[star_mask(x, y, cx, cy, 0.07, 0.028) & inner] = yel
        # confetti dots
        rng = np.random.default_rng(4)
        for _ in range(40):
            cx, cy = rng.uniform(0.18, 0.82, 2)
            if abs(cx - 0.5) < 0.28 and abs(cy - 0.5) < 0.28: continue
            img[((x - cx) ** 2 + (y - cy) ** 2 < 0.010 ** 2) & inner] = [red, cream, yel][rng.integers(3)]
    elif kind == "sunburst":
        th = np.arctan2(y - 0.5, x - 0.5)
        rays = np.mod(np.floor((th + math.pi) / (2 * math.pi) * 24), 2) == 0
        img[inner] = np.where(rays[..., None], yel, red)[inner]
        rr = np.hypot(x - 0.5, y - 0.5)
        img[(rr < 0.17) & inner] = navy
        img[(np.abs(rr - 0.17) < 0.006)] = gold
        img[star_mask(x, y, 0.5, 0.5, 0.14, 0.058) & inner] = gold
    # printing wear: slightly lighter near the outer edges
    img *= (1 - 0.10 * np.exp(-d / 0.02))[..., None]
    return img

def atlas():
    cells = ["harlequin", "stars", "harlequin", "stars", "sunburst", "stars"]   # front, right, back, left, lid, spare
    n = 512
    A = np.ones((2 * n, 3 * n, 4), np.float32)
    for i, k in enumerate(cells):
        cx, cy = i % 3, i // 3
        A[cy * n:(cy + 1) * n, cx * n:(cx + 1) * n, :3] = panel(k, n)
    return A

def cell(i):
    cx, cy = i % 3, i // 3
    return (cx / 3, cy / 2, (cx + 1) / 3, (cy + 1) / 2)

def stripes_tex():
    h, w = 64, 1024
    u = (np.arange(w) + 0.5) / w
    st = np.mod(np.floor(u * 24), 2) == 0
    red = np.array([0.55, 0.035, 0.035]); white = np.array([0.88, 0.85, 0.78])
    row = np.where(st[:, None], red, white)
    # woven cotton texture: tiny thread modulation
    tw = 0.94 + 0.06 * (np.sin(np.arange(w) * 1.7)[:, None] * np.sin(np.arange(h) * 1.9)[None, :]).T
    img = np.ones((h, w, 4), np.float32)
    img[..., :3] = row[None, :, :] * tw[..., None]
    return img

def ruff_tex(edge_col, body_col):
    h, w = 128, 8
    v = (np.arange(h) + 0.5) / h
    img = np.ones((h, w, 4), np.float32)
    col = np.where((v > 0.82)[:, None], np.array(edge_col), np.array(body_col))
    img[..., :3] = col[:, None, :]
    return img

# ------------------------------------------------------------------ geometry helpers
def slab(name, ctr, size, m_plain, m_litho=None, litho_dir=None, rect=None, up=(0, 0, 1)):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * size[0] + ctr[0], v.co.y * size[1] + ctr[1], v.co.z * size[2] + ctr[2]))
    uv = bm.loops.layers.uv.new("UVMap")
    up = Vector(up)
    for f in bm.faces:
        f.material_index = 0
        if litho_dir is not None and f.normal.dot(Vector(litho_dir)) > 0.9:
            f.material_index = 1
            right = up.cross(f.normal).normalized()
            us = [l.vert.co.dot(right) for l in f.loops]; vs = [l.vert.co.dot(up) for l in f.loops]
            u0, u1, v0, v1 = min(us), max(us), min(vs), max(vs)
            for l, a, b in zip(f.loops, us, vs):
                l[uv].uv = (rect[0] + (a - u0) / (u1 - u0) * (rect[2] - rect[0]),
                            rect[1] + (b - v0) / (v1 - v0) * (rect[3] - rect[1]))
    o = xk.from_bmesh(name, bm, None, smooth=False)
    o.data.materials.append(m_plain)
    if m_litho: o.data.materials.append(m_litho)
    return o

def rounded_rect(hw, z, rc, n=6):
    pts = []
    for (cx, cy, a0) in ((hw - rc, -hw + rc, -90), (hw - rc, hw - rc, 0), (-hw + rc, hw - rc, 90), (-hw + rc, -hw + rc, 180)):
        for k in range(n + 1):
            a = math.radians(a0 + 90 * k / n)
            pts.append((cx + rc * math.cos(a), cy + rc * math.sin(a), z))
    return pts

def ring_tube(name, pts, radius, m):
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
    cu.bevel_depth = radius; cu.bevel_resolution = 3; cu.use_fill_caps = False
    sp = cu.splines.new('POLY'); sp.points.add(len(pts) - 1)
    for p, c in zip(sp.points, pts): p.co = (c[0], c[1], c[2], 1)
    sp.use_cyclic_u = True
    o = xk.link(bpy.data.objects.new(name, cu)); o.data.materials.append(m)
    o = xk.to_mesh(o); xk.shade_smooth(o); return o

def lathe_uv(name, prof, m, segments=64, deform=None):
    """prof: [(r, z)] metres. UV u = angle, v = z normalised. deform(x, y, z, a) -> (x, y, z)."""
    z0 = min(z for _, z in prof); z1 = max(z for _, z in prof)
    bm = bmesh.new(); uv = bm.loops.layers.uv.new("UVMap")
    rings = []
    for (r, z) in prof:
        ring = []
        for i in range(segments if r > 1e-7 else 1):
            a = 2 * math.pi * i / segments
            p = (r * math.cos(a), r * math.sin(a), z)
            if deform: p = deform(*p, a)
            ring.append(bm.verts.new(p))
        rings.append(ring)
    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        v0, v1 = (prof[k][1] - z0) / (z1 - z0), (prof[k + 1][1] - z0) / (z1 - z0)
        for i in range(segments):
            j = (i + 1) % segments; u0, u1 = i / segments, (i + 1) / segments
            if len(r0) == 1:
                f = bm.faces.new((r0[0], r1[i], r1[j])); c = [((u0 + u1) / 2, v0), (u0, v1), (u1, v1)]
            elif len(r1) == 1:
                f = bm.faces.new((r0[i], r1[0], r0[j])); c = [(u0, v0), ((u0 + u1) / 2, v1), (u1, v0)]
            else:
                f = bm.faces.new((r0[i], r0[j], r1[j], r1[i])); c = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
            for l, cc in zip(f.loops, c): l[uv].uv = cc
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m, smooth=True)

def orient(o, loc, zdir, roll_up=Vector((0, 0, 1))):
    z = Vector(zdir).normalized()
    x = roll_up.cross(z)
    if x.length < 1e-6: x = Vector((1, 0, 0))
    x.normalize(); y = z.cross(x)
    o.matrix_world = Matrix.Translation(loc) @ Matrix((x, y, z)).transposed().to_4x4()
    return o

def pleated_ruff(name, r0, r1, pleats, amp, droop, thick, m, z, phase=0.0):
    nr, na = 8, pleats * 8
    bm = bmesh.new(); uv = bm.loops.layers.uv.new("UVMap")
    grid = []
    for i in range(nr + 1):
        t = i / nr; r = r0 + (r1 - r0) * t
        row = []
        for j in range(na):
            a = 2 * math.pi * j / na
            rr = r * (1 - 0.06 * t * (0.5 + 0.5 * math.cos(a * pleats + phase)))
            zz = z + amp * t * math.cos(a * pleats + phase) - droop * t * t
            row.append(bm.verts.new((rr * math.cos(a), rr * math.sin(a), zz)))
        grid.append(row)
    for i in range(nr):
        for j in range(na):
            k = (j + 1) % na
            f = bm.faces.new((grid[i][j], grid[i][k], grid[i + 1][k], grid[i + 1][j]))
            for l, c in zip(f.loops, [(j / na, i / nr), ((j + 1) / na, i / nr), ((j + 1) / na, (i + 1) / nr), (j / na, (i + 1) / nr)]):
                l[uv].uv = c
    o = xk.from_bmesh(name, bm, m, smooth=True)
    xk.solidify(o, thick)
    return o

# ------------------------------------------------------------------ build
def build():
    tin = xk.mat("Tin plate", (0.78, 0.78, 0.76), rough=0.28, metal=1.0)
    litho = xk.image_mat("Lithographed tin", atlas(), rough=0.22, metal=0.15, coat=0.8)
    rim_red = xk.mat("Rim enamel red", (0.55, 0.04, 0.035), rough=0.25, metal=0.2, coat=0.8)
    steel = xk.mat("Steel", (0.62, 0.62, 0.62), rough=0.35, metal=1.0)
    wood_red = xk.mat("Grip red lacquer", (0.50, 0.03, 0.03), rough=0.3, coat=0.6)
    cotton = xk.image_mat("Striped cotton", stripes_tex(), rough=0.85)
    ruff1 = xk.image_mat("Ruff satin white", ruff_tex((0.55, 0.04, 0.035), (0.88, 0.86, 0.80)), rough=0.5)
    ruff2 = xk.image_mat("Ruff satin yellow", ruff_tex((0.03, 0.25, 0.10), (0.88, 0.64, 0.08)), rough=0.5)
    face = xk.mat("Face paint", (0.90, 0.86, 0.80), rough=0.38, coat=0.3)
    nose_m = xk.mat("Nose red", (0.62, 0.02, 0.02), rough=0.18, coat=1.0)
    black = xk.mat("Paint black", (0.015, 0.015, 0.015), rough=0.3, coat=0.4)
    white = xk.mat("Paint white", (0.95, 0.95, 0.93), rough=0.3)
    blue = xk.mat("Paint blue", (0.04, 0.16, 0.55), rough=0.35)
    pink = xk.mat("Paint pink", (0.80, 0.32, 0.32), rough=0.5)
    mouth_m = xk.mat("Paint mouth red", (0.58, 0.02, 0.03), rough=0.3, coat=0.4)
    yarn = xk.mat("Yarn orange", (0.80, 0.25, 0.02), rough=0.9, sheen=0.5)
    felt = xk.mat("Felt green", (0.04, 0.26, 0.09), rough=0.95, sheen=0.6)
    felt_y = xk.mat("Felt yellow pompom", (0.88, 0.62, 0.06), rough=0.95, sheen=0.8)

    hw = W / 2
    zb = 0.0014           # box walls sit on the rolled bottom seam
    # ---------------- box
    slab("Box bottom", (0, 0, zb + T / 2), (W - 2 * T, W - 2 * T, T), tin)
    slab("Wall front", (0, -hw + T / 2, zb + (H - zb) / 2), (W, T, H - zb), tin, litho, (0, -1, 0), cell(0))
    slab("Wall back", (0, hw - T / 2, zb + (H - zb) / 2), (W, T, H - zb), tin, litho, (0, 1, 0), cell(2))
    slab("Wall right", (hw - T / 2, 0, zb + (H - zb) / 2), (T, W - 2 * T, H - zb), tin, litho, (1, 0, 0), cell(1))
    slab("Wall left", (-hw + T / 2, 0, zb + (H - zb) / 2), (T, W - 2 * T, H - zb), tin, litho, (-1, 0, 0), cell(3))
    ring_tube("Rolled bottom seam", rounded_rect(hw + 0.0002, zb, 0.002), 0.0014, rim_red)
    ring_tube("Rolled top bead", rounded_rect(hw - 0.0002, H, 0.002), 0.0013, rim_red)

    # ---------------- hinge (rolled knuckles on the back edge) + pin
    hy, hz = hw + 0.0016, H + 0.0012
    knuckles = [(-0.045, 0.022, "box"), (0.0, 0.026, "lid"), (0.045, 0.022, "box")]
    for x, L, who in knuckles:
        if who == "box":
            k = xk.prim("cylinder", "Hinge knuckle", tin, loc=(x, hy, hz), rot=(0, math.pi / 2, 0), radius=0.0017, depth=L, vertices=20)
            # leaf joining the knuckle to the back wall
            slab("Hinge leaf", (x, hw + 0.0004, H - 0.004), (L, 0.0008, 0.008), tin)
    xk.prim("cylinder", "Hinge pin", steel, loc=(0, hy, hz), rot=(0, math.pi / 2, 0), radius=0.0007, depth=0.116, vertices=12)

    # front catch (stamped loop on the box front)
    slab("Catch plate", (0, -hw - 0.0004, H - 0.010), (0.014, 0.0008, 0.012), tin)
    xk.bevel(slab("Catch hook", (0, -hw - 0.0022, H - 0.0045), (0.010, 0.0030, 0.0016), tin), 0.0005, 2)

    # ---------------- lid (built closed, then rotated about the hinge axis)
    pivot = xk.link(bpy.data.objects.new("Lid pivot", None)); pivot.location = (0, hy, hz)
    lw = W + 0.004; lz = H + 0.0016
    lid_parts = []
    lid_parts.append(slab("Lid top", (0, 0, lz + T / 2), (lw, lw, T), tin, litho, (0, 0, 1), cell(4), up=(0, 1, 0)))
    sk = 0.007
    lid_parts.append(slab("Lid skirt front", (0, -lw / 2 + T / 2, lz + T - sk / 2), (lw, T, sk), rim_red))
    lid_parts.append(slab("Lid skirt back", (0, lw / 2 - T / 2, lz + T - sk / 2), (lw - 0.06, T, sk), rim_red))
    lid_parts.append(slab("Lid skirt left", (-lw / 2 + T / 2, 0, lz + T - sk / 2), (T, lw - 2 * T, sk), rim_red))
    lid_parts.append(slab("Lid skirt right", (lw / 2 - T / 2, 0, lz + T - sk / 2), (T, lw - 2 * T, sk), rim_red))
    lid_parts.append(slab("Lid latch tab", (0, -lw / 2 - 0.0002, lz - sk - 0.003), (0.010, T, 0.008), tin))
    kn = xk.prim("cylinder", "Lid knuckle", tin, loc=(0, hy, hz), rot=(0, math.pi / 2, 0), radius=0.0017, depth=0.042, vertices=20)
    lid_parts.append(kn)
    for p in lid_parts:
        mw = p.matrix_world.copy()
        p.parent = pivot
        p.matrix_parent_inverse = pivot.matrix_world.inverted()
    pivot.rotation_euler = (math.radians(-106), 0, 0)

    # ---------------- crank on the right side
    cz, cy = H * 0.46, 0.0
    bush = lathe_uv("Crank bushing", [(0.0021, 0), (0.0070, 0), (0.0070, 0.0008), (0.0055, 0.0022), (0.0030, 0.0030), (0.0021, 0.0030)], tin, 40)
    orient(bush, Vector((hw, cy, cz)), (1, 0, 0))
    shaft = xk.prim("cylinder", "Crank shaft", steel, loc=(hw + 0.0055, cy, cz), rot=(0, math.pi / 2, 0), radius=0.0021, depth=0.011, vertices=20)
    # flat crank arm (stadium), pointing down and back
    L = 0.030; wd = 0.0035
    poly = []
    for k in range(13):
        a = math.pi / 2 + math.pi * k / 12
        poly.append((wd * math.cos(a), wd * math.sin(a)))
    for k in range(13):
        a = -math.pi / 2 + math.pi * k / 12
        poly.append((L + wd * math.cos(a), wd * math.sin(a)))
    cu = bpy.data.curves.new("Crank arm", 'CURVE'); cu.dimensions = '2D'; cu.fill_mode = 'BOTH'
    cu.extrude = 0.0008; cu.bevel_depth = 0.0002; cu.bevel_resolution = 1
    sp = cu.splines.new('POLY'); sp.points.add(len(poly) - 1)
    for p, (x, y) in zip(sp.points, poly): p.co = (x, y, 0, 1)
    sp.use_cyclic_u = True
    arm = xk.link(bpy.data.objects.new("Crank arm", cu)); arm.data.materials.append(steel); arm = xk.to_mesh(arm)
    ang = math.radians(-125)     # arm direction in the Y-Z plane
    xa = hw + 0.0115
    d = Vector((0, math.cos(ang), math.sin(ang)))
    # arm local X -> d, local Z -> +X (normal of the arm plate)
    zax = Vector((1, 0, 0)); yax = zax.cross(d)
    arm.matrix_world = Matrix.Translation((xa, cy, cz)) @ Matrix((d, yax, zax)).transposed().to_4x4()
    end = Vector((xa, cy, cz)) + d * L
    # rivet heads
    for c in (Vector((xa + 0.001, cy, cz)), end + Vector((0.001, 0, 0))):
        r = xk.prim("uv_sphere", "Rivet", steel, loc=c, segments=16, ring_count=8, radius=0.0019)
        r.scale = (0.6, 1, 1)
    # turned wooden grip
    gp = [(0.0, 0.0), (0.0030, 0.0004), (0.0038, 0.0018), (0.0046, 0.006), (0.0051, 0.011), (0.0050, 0.015),
          (0.0044, 0.018), (0.0030, 0.0196), (0.0, 0.0200)]
    grip = lathe_uv("Crank grip", gp, wood_red, 32)
    orient(grip, end + Vector((0.0012, 0, 0)), (1, 0, 0))

    # ---------------- fabric-covered spring
    z0, z1 = zb + 0.010, H + 0.122
    pitch = 0.0155
    lean = Vector((0.010, -0.022))            # top of the spring leans toward the viewer
    def bend(z):
        t = max(0.0, (z - H) / (z1 - H))
        return lean.x * t * t, lean.y * t * t
    prof = []
    n = 220
    for i in range(n + 1):
        z = z0 + (z1 - z0) * i / n
        ph = ((z - z0) / pitch) % 1.0
        r = 0.0205 + 0.0036 * math.sin(math.pi * ph) ** 0.8
        top_t = (z - (z1 - 0.016)) / 0.016
        if top_t > 0:
            r = r * (1 - top_t) + 0.0085 * top_t           # gathered into the neck
        prof.append((r, z))
    prof = [(0.0, z0)] + prof
    def deform(x, y, z, a):
        k = 1 + 0.035 * math.sin(5 * a + z * 230) * math.sin(math.pi * ((z - z0) / pitch % 1.0))
        bx, by = bend(z)
        return (x * k + bx, y * k + by, z)
    sleeve = lathe_uv("Fabric spring sleeve", prof, cotton, 64, deform)

    # ---------------- ruff collar (two tiers) at the neck
    bx, by = bend(z1)
    neck = Vector((bx, by, z1))
    r1 = pleated_ruff("Ruff collar", 0.0075, 0.040, 22, 0.0045, 0.010, 0.0008, ruff1, 0.0)
    r1.location = neck + Vector((0, 0, -0.003)); r1.rotation_euler = (math.radians(8), math.radians(4), 0)
    r2 = pleated_ruff("Ruff collar upper", 0.0070, 0.029, 16, 0.0035, 0.006, 0.0008, ruff2, 0.0, phase=0.6)
    r2.location = neck + Vector((0, 0, 0.0022)); r2.rotation_euler = (math.radians(8), math.radians(4), 0)
    neck_band = xk.prim("cylinder", "Neck", face, loc=neck + Vector((0, 0, 0.006)), radius=0.0085, depth=0.010, vertices=32)

    # ---------------- clown head (built facing -Y, then turned toward the viewer)
    R = 0.026
    hc = Vector((0, 0, 0))
    head_root = xk.link(bpy.data.objects.new("Head", None))
    parts = []
    head = xk.prim("uv_sphere", "Head composition", face, loc=(0, 0, 0), segments=48, ring_count=24, radius=R)
    head.scale = (0.97, 0.95, 1.08); parts.append(head)
    def surf(dx, dy, dz):
        d = Vector((dx, dy, dz)).normalized()
        return Vector((d.x * R * 0.97, d.y * R * 0.95, d.z * R * 1.08)), d
    def decal(name, m, d3, outline, th, dome=False):
        """Painted feature that hugs the head: a thin prism built on the curved surface."""
        _, n0 = surf(*d3)
        t1 = Vector((0, 0, 1)).cross(n0).normalized(); t2 = n0.cross(t1)
        bm = bmesh.new()
        rmax = max(math.hypot(x, y) for x, y in outline)
        def on_surf(x, y, h):
            dd = (n0 * R + t1 * x + t2 * y).normalized()
            p, nn = surf(dd.x, dd.y, dd.z)
            return p + nn * h
        ctr_top = bm.verts.new(on_surf(0, 0, th * (1.6 if dome else 1.0)))
        ctr_bot = bm.verts.new(on_surf(0, 0, -0.0004))
        top, bot = [], []
        for (x, y) in outline:
            hh = th * (0.35 if dome else 1.0)
            top.append(bm.verts.new(on_surf(x, y, hh))); bot.append(bm.verts.new(on_surf(x, y, -0.0004)))
        n = len(outline)
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((ctr_top, top[i], top[j]))
            bm.faces.new((ctr_bot, bot[j], bot[i]))
            bm.faces.new((top[j], top[i], bot[i], bot[j]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        o = xk.from_bmesh(name, bm, m, smooth=dome)
        parts.append(o); return o
    def ellipse(a, b, n=24):
        return [(a * math.cos(2 * math.pi * i / n), b * math.sin(2 * math.pi * i / n)) for i in range(n)]
    nose = xk.prim("uv_sphere", "Nose", nose_m, segments=24, ring_count=12, radius=0.0068)
    p, n_ = surf(0, -1, -0.08); nose.location = p + n_ * 0.0035; parts.append(nose)
    for s in (-1, 1):
        decal("Eye", black, (0.36 * s, -0.88, 0.26), ellipse(0.0029, 0.0041), 0.0007, dome=True)
        e, n_ = surf(0.36 * s, -0.88, 0.26)
        hl = xk.prim("uv_sphere", "Eye glint", white, segments=12, ring_count=6, radius=0.0009)
        hl.location = e + n_ * 0.0006 + Vector((0.0009, 0, 0.0012)); parts.append(hl)
        # blue diamonds above and below each eye (classic clown make-up)
        for dz, h in ((0.57, 0.0046), (-0.03, 0.0038)):
            decal("Diamond", blue, (0.36 * s, -0.86, dz), [(0.0021, 0), (0, h), (-0.0021, 0), (0, -h)], 0.00025)
        decal("Cheek", pink, (0.62 * s, -0.74, -0.10), ellipse(0.0055, 0.0046, 32), 0.0002)
        # arched brows
        pts = []
        for k in range(7):
            t = k / 6
            p, n_ = surf(s * (0.20 + 0.32 * t), -0.86, 0.62 + 0.12 * math.sin(math.pi * t))
            pts.append(tuple(p + n_ * 0.0004))
        o = xk.tube("Brow", pts, 0.0007, black, res=4, bevel_res=2); parts.append(o)
    # wide painted smile
    pts = []
    for k in range(13):
        t = -1 + 2 * k / 12
        p, n_ = surf(0.48 * t, -0.9, -0.40 + 0.20 * t * t)
        pts.append(tuple(p + n_ * 0.0003))
    parts.append(xk.tube("Smile", pts, 0.0016, mouth_m, res=6, bevel_res=2))
    # yarn hair curls on both sides
    rng = np.random.default_rng(7)
    for s in (-1, 1):
        for k in range(11):
            el = -0.30 + 0.095 * k + rng.uniform(-0.03, 0.03)
            az = rng.uniform(0.05, 0.75)
            p0, n0 = surf(s * 0.92, az, el)
            # small spiral curl lying on the surface
            t1 = (Vector((0, 0, 1)).cross(n0)).normalized(); t2 = n0.cross(t1)
            pts = []
            for j in range(14):
                a = j / 13 * 2.2 * math.pi
                rr = 0.0012 + 0.0040 * j / 13
                pts.append(tuple(p0 + n0 * (0.0018 + 0.0010 * j / 13) + t1 * rr * math.cos(a) + t2 * rr * math.sin(a)))
            parts.append(xk.tube("Yarn curl", pts, 0.0013, yarn, res=5, bevel_res=2))
    # felt cone cap with pompom, cocked to one side
    capp = [(0.0175, 0.0), (0.0172, 0.003), (0.0130, 0.016), (0.0080, 0.030), (0.0035, 0.041), (0.0, 0.046)]
    cap = lathe_uv("Felt cap", capp, felt, 40)
    ctop, ctn = surf(0.18, 0.12, 1.0)
    orient(cap, ctop - ctn * 0.0045, ctn + Vector((0.18, 0.0, 0)))
    parts.append(cap)
    brim = xk.prim("torus", "Cap band", felt_y, major_radius=0.0172, minor_radius=0.0016, major_segments=40, minor_segments=8)
    orient(brim, ctop - ctn * 0.0035, ctn + Vector((0.18, 0.0, 0))); parts.append(brim)
    pom = xk.prim("ico_sphere", "Pompom", felt_y, subdivisions=3, radius=0.0062)
    for v in pom.data.vertices: v.co *= 1 + float(rng.uniform(-0.08, 0.10))
    capdir = (ctn + Vector((0.18, 0.0, 0))).normalized()
    pom.location = ctop - ctn * 0.0045 + capdir * 0.0485; parts.append(pom)

    bpy.context.view_layer.update()
    for p in parts:
        if p.parent is None:
            mw = p.matrix_world.copy(); p.parent = head_root; p.matrix_world = mw
    head_center = neck + Vector((0, 0, 0.011 + R * 1.08 * 0.92))
    head_root.location = head_center
    head_root.rotation_euler = (math.radians(-6), math.radians(-7), math.radians(22))
