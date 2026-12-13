"""'Letters to Santa' mailbox: red-painted steel rural (tunnel) mailbox on a white-painted 4x4 wooden post.
Reference: USPS-approved T1 / '#1 standard' rural curbside mailbox (about 16.5 W x 22 H x 48 L cm: flat floor,
straight sides, half-round top, hinged drop-down front door with a lift latch, side signal flag), mounted per
USPS guidance with the box floor ~41-45 in (1.04-1.14 m) above the ground on a 4x4 post with a 2x6 support arm.
Christmas version: the door carries a brass-framed letter slot with a letter to Santa pushed half way in, the
red flag-side carries a raised (yellow) flag, and the street side has generic painted 'LETTERS TO SANTA' lettering."""
import math, bmesh, bpy
import numpy as np
from mathutils import Vector
import xk

META = dict(name="Letters to Santa Mailbox", category="Outdoor & Decor",
            real_size="box 48 x 16.5 x 22 cm (T1 rural size), box floor 1.06 m above ground; 1.36 m tall overall with the flag raised",
            description="Red steel rural mailbox on a painted 4x4 post with a support arm and brace, brass letter slot with an envelope half posted, raised signal flag, drop-down door with latch and hinge, and 'Letters to Santa' side lettering.",
            reference="USPS T1 ('#1 standard') rural curbside mailbox dimensions and 41-45 in mounting height, 4x4 post with 2x6 arm")

L, W = 0.480, 0.165        # box length (x), width (y)
HS = 0.138                 # height of the straight sides
R = W / 2                  # half-round top radius -> total height HS + R = 0.2205
T = 0.0012                 # sheet steel thickness (paint included)
Z0 = 1.062                 # box floor height above ground (41.8 in)
XC = 0.03                  # box centre x (box sits slightly forward on the arm)


def outline(off=0.0, n_arc=40, rc=0.006):
    """Closed (y, z) outline of the tunnel cross-section, offset outward by off. CCW seen from +x."""
    r = R + off; hw = W / 2 + off; zb = -off; rcc = max(0.001, rc + off)
    pts = []
    # bottom edge with rounded corners
    for k in range(6):
        a = -math.pi / 2 + (math.pi / 2) * k / 5
        pts.append((hw - rcc + rcc * math.cos(a), zb + rcc + rcc * math.sin(a)))
    # top half-round
    for k in range(n_arc + 1):
        a = math.pi * k / n_arc
        pts.append((r * math.cos(a), HS + r * math.sin(a)))
    for k in range(6):
        a = math.pi + (math.pi / 2) * k / 5
        pts.append((-hw + rcc + rcc * math.cos(a), zb + rcc + rcc * math.sin(a)))
    return pts


def prism(name, prof, x0, x1, m=None, smooth=False):
    bm = bmesh.new()
    a = [bm.verts.new((x0, y, z)) for (y, z) in prof]
    b = [bm.verts.new((x1, y, z)) for (y, z) in prof]
    n = len(prof)
    for i in range(n):
        bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]))
    bm.faces.new(a[::-1]); bm.faces.new(b)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m, smooth=smooth)


def box(name, x0, x1, y0, y1, z0, z1, m=None):
    bm = bmesh.new(); bm.loops.layers.uv.new("UVMap")
    bmesh.ops.create_cube(bm, size=1.0, calc_uvs=True)
    for v in bm.verts:
        v.co = Vector(((x0 + x1) / 2 + v.co.x * (x1 - x0), (y0 + y1) / 2 + v.co.y * (y1 - y0), (z0 + z1) / 2 + v.co.z * (z1 - z0)))
    return xk.from_bmesh(name, bm, m, smooth=False)


def boolean(o, cutter, op='DIFFERENCE'):
    md = o.modifiers.new("Bool", 'BOOLEAN'); md.operation = op; md.object = cutter; md.solver = 'EXACT'
    try: md.material_mode = 'TRANSFER'
    except Exception: pass
    xk.apply_mods(o)
    bpy.data.objects.remove(cutter, do_unlink=True)
    return o


def smooth_curved(o, ang=35):
    """Smooth shade only faces whose neighbours meet at a shallow angle (the dome), keep flat walls crisp."""
    o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons))
    try:
        o.data.set_sharp_from_angle(angle=math.radians(ang))
    except Exception:
        pass


# ------------------------------------------------------------------ textures
def wood_paint_tex(n=512, seed=4):
    rng = np.random.default_rng(seed)
    y = np.linspace(0, 1, n)[:, None]
    x = np.linspace(0, 1, n)[None, :]
    warp = np.cumsum(rng.normal(0, 1, n)) / 40.0
    g = np.sin((x * 38 + warp[:, None] * 0.0 + np.sin(y * 7) * 0.6) * 2 * np.pi + warp[None, :] * 3)
    g = (g > 0.75).astype(np.float32) * 0.5 + 0.5 * np.clip(g, 0, 1) ** 6
    noise = rng.normal(0, 1, (n, n)) * 0.01
    v = 0.84 - 0.045 * g + noise
    img = np.ones((n, n, 4), np.float32)
    img[..., 0] = v; img[..., 1] = v * 0.985; img[..., 2] = v * 0.95
    return np.clip(img, 0, 1)


def envelope_tex(w=512, h=290):
    img = np.ones((h, w, 4), np.float32)
    img[..., 0] = 0.93; img[..., 1] = 0.90; img[..., 2] = 0.82
    rng = np.random.default_rng(2)
    img[..., :3] *= (1 + rng.normal(0, 0.012, (h, w)))[..., None]
    # red / green candy-stripe 'air mail' border
    yy, xx = np.mgrid[0:h, 0:w]
    border = (xx < 14) | (xx > w - 15) | (yy < 14) | (yy > h - 15)
    stripe = ((xx + yy) // 14) % 4
    red = border & (stripe == 0); grn = border & (stripe == 2)
    img[red, 0], img[red, 1], img[red, 2] = 0.62, 0.05, 0.05
    img[grn, 0], img[grn, 1], img[grn, 2] = 0.05, 0.32, 0.12
    # stamp (top right): perforated edge, red field, simple white tree shape
    sx0, sx1, sy0, sy1 = w - 112, w - 36, 30, 120
    st = (xx >= sx0) & (xx <= sx1) & (yy >= sy0) & (yy <= sy1)
    perf = ((xx - sx0) % 8 < 3) & ((yy == sy0) | (yy == sy1)) | ((yy - sy0) % 8 < 3) & ((xx == sx0) | (xx == sx1))
    img[st, 0], img[st, 1], img[st, 2] = 0.97, 0.96, 0.92
    inner = (xx >= sx0 + 6) & (xx <= sx1 - 6) & (yy >= sy0 + 6) & (yy <= sy1 - 6)
    img[inner, 0], img[inner, 1], img[inner, 2] = 0.68, 0.08, 0.08
    cx = (sx0 + sx1) / 2
    tree = inner & (np.abs(xx - cx) < (yy - (sy0 + 14)) * 0.42) & (yy < sy1 - 20)
    img[tree, 0], img[tree, 1], img[tree, 2] = 0.95, 0.95, 0.92
    img[perf] = (0.93, 0.90, 0.82, 1)
    # postmark rings (grey) overlapping the stamp
    r = np.hypot(xx - (sx0 - 18), yy - 70)
    pm = (np.abs(r - 30) < 1.6) | (np.abs(r - 22) < 1.2)
    img[pm, :3] *= 0.55
    # handwritten-style address lines (scribble strokes, not legible text)
    for i, (lx0, lx1, ly) in enumerate(((170, 400, 150), (170, 370, 185), (170, 420, 220))):
        x = np.arange(lx0, lx1)
        yv = ly + 3.5 * np.sin(x * 0.55 + i) * np.sin(x * 0.07 + 2 * i) + 2 * np.sin(x * 0.17)
        for xi, yi in zip(x, yv):
            if (xi // 23 + i) % 5 == 4: continue        # word gaps
            img[int(yi) - 1:int(yi) + 2, xi, 0] = 0.08
            img[int(yi) - 1:int(yi) + 2, xi, 1] = 0.10
            img[int(yi) - 1:int(yi) + 2, xi, 2] = 0.30
    return img[::-1].copy()   # image rows bottom-up


# ------------------------------------------------------------------ build
def build():
    red = xk.mat("Red enamel steel", (0.50, 0.018, 0.020), rough=0.28, coat=0.5)
    inside = xk.mat("Galvanised inside", (0.36, 0.36, 0.37), rough=0.55, metal=0.8)
    cream = xk.mat("Cream lettering paint", (0.90, 0.86, 0.74), rough=0.35, coat=0.3)
    gold = xk.mat("Signal flag yellow", (0.88, 0.42, 0.01), rough=0.3, coat=0.4)
    brass = xk.mat("Slot brass", (0.85, 0.66, 0.32), rough=0.25, metal=1.0)
    steel = xk.mat("Zinc steel", (0.62, 0.62, 0.64), rough=0.35, metal=1.0)
    wood = xk.image_mat("White painted pine", wood_paint_tex(), rough=0.55)
    paper = xk.image_mat("Envelope paper", envelope_tex(), rough=0.8)

    x_back, x_front = XC - L / 2, XC + L / 2
    # ---------------- body: hollow steel tunnel, closed back, open front
    body = prism("Body", outline(0.0), x_back, x_front - 0.0015, red)
    cut = prism("cut", outline(-T, rc=0.006), x_back + T * 1.5, x_front + 0.02, inside)
    boolean(body, cut)
    for o in (body,):
        for v in o.data.vertices: v.co.z += Z0
    smooth_curved(body)
    # rolled seam where the back is crimped on
    bead = [Vector((x_back + 0.004, y, z + Z0)) for (y, z) in outline(0.0006)]
    xk.tube("Back seam", bead, 0.0022, red, closed=True, res=2, bevel_res=2)
    # stiffening rib stamped round the body near the back
    rib = [Vector((x_back + 0.045, y, z + Z0)) for (y, z) in outline(0.0002)]
    xk.tube("Rib", rib, 0.0016, red, closed=True, res=2, bevel_res=2)

    # ---------------- door: front plate + wrap-around flange, letter slot cut through
    door = prism("Door", outline(0.0016), x_front - 0.013, x_front + T, red)
    dcut = prism("dcut", outline(0.0004), x_front - 0.02, x_front, inside)
    boolean(door, dcut)
    SZ, SW, SH = 0.152, 0.130, 0.016          # slot centre height (in box), width, height
    slot = box("slot", x_front - 0.02, x_front + 0.02, -SW / 2, SW / 2, SZ - SH / 2, SZ + SH / 2, inside)
    boolean(door, slot)
    for v in door.data.vertices: v.co.z += Z0
    smooth_curved(door)
    # hemmed door edge
    hem = [Vector((x_front - 0.0125, y, z + Z0)) for (y, z) in outline(0.0022)]
    xk.tube("Door hem", hem, 0.0011, red, closed=True, res=2, bevel_res=2)
    # pressed stiffening ridge on the door face (follows the door outline 14 mm in from the edge)
    ridge = [Vector((x_front + T - 0.0006, y, z + Z0)) for (y, z) in outline(-0.014, rc=0.01)]
    xk.tube("Door ridge", ridge, 0.0019, red, closed=True, res=2, bevel_res=3)
    # brass slot bezel (frame 5 mm wide, 1.5 mm proud) with a hinged inner flap pushed open
    fx = x_front + T
    zf = Z0 + SZ
    for nm, (y0, y1, z0, z1) in (("Bezel top", (-SW / 2 - 0.006, SW / 2 + 0.006, SH / 2, SH / 2 + 0.006)),
                                ("Bezel bottom", (-SW / 2 - 0.006, SW / 2 + 0.006, -SH / 2 - 0.006, -SH / 2)),
                                ("Bezel left", (-SW / 2 - 0.006, -SW / 2, -SH / 2, SH / 2)),
                                ("Bezel right", (SW / 2, SW / 2 + 0.006, -SH / 2, SH / 2))):
        b = box(nm, fx, fx + 0.0016, y0, y1, zf + z0, zf + z1, brass)
        xk.bevel(b, 0.0005, 2)
    # tiny screws on the bezel corners
    for yy in (-SW / 2 - 0.003, SW / 2 + 0.003):
        for zz in (SH / 2 + 0.003, -SH / 2 - 0.003):
            xk.prim("uv_sphere", "Bezel screw", brass, loc=(fx + 0.0016, yy, zf + zz), radius=0.0014, segments=12, ring_count=6, scale=(0.5, 1, 1))
    flap = box("Slot flap", 0, 0.0008, -SW / 2 + 0.002, SW / 2 - 0.002, -SH + 0.001, 0, brass)
    flap.location = (x_front - 0.002, 0, zf + SH / 2)
    flap.rotation_euler = (0, math.radians(80), 0)

    # latch tab at the top of the door
    zt = Z0 + HS + R
    tab = box("Latch tab", x_front - 0.004, x_front + 0.0055, -0.011, 0.011, zt - 0.006, zt + 0.0085, steel)
    xk.bevel(tab, 0.0015, 3)
    lip = box("Latch lip", x_front + 0.0035, x_front + 0.016, -0.011, 0.011, zt + 0.0055, zt + 0.0085, steel)
    xk.bevel(lip, 0.001, 2)
    # bottom hinge knuckles + pin
    for yy in (-0.055, 0.055):
        xk.prim("cylinder", "Hinge knuckle", steel, loc=(x_front - 0.002, yy, Z0 + 0.0035), rot=(math.pi / 2, 0, 0), radius=0.0042, depth=0.022, vertices=20)
    xk.prim("cylinder", "Hinge pin", steel, loc=(x_front - 0.002, 0, Z0 + 0.0035), rot=(math.pi / 2, 0, 0), radius=0.0016, depth=0.135, vertices=12)

    # ---------------- signal flag on the +y (right-hand) side, raised
    px, pz = x_back + 0.16, Z0 + 0.085
    yf = W / 2
    xk.prim("cylinder", "Flag pivot", steel, loc=(px, yf + 0.004, pz), rot=(math.pi / 2, 0, 0), radius=0.0085, depth=0.006, vertices=24)
    xk.prim("cylinder", "Flag bolt", steel, loc=(px, yf + 0.0135, pz), rot=(math.pi / 2, 0, 0), radius=0.0055, depth=0.004, vertices=6)
    arm = box("Flag arm", px - 0.010, px + 0.010, yf + 0.0072, yf + 0.0092, pz - 0.018, pz + 0.215, gold)
    xk.bevel(arm, 0.002, 2)
    flag = box("Flag", px - 0.010, px + 0.070, yf + 0.0072, yf + 0.0092, pz + 0.155, pz + 0.215, gold)
    xk.bevel(flag, 0.003, 3)
    # flag stop bracket on the body
    stop = box("Flag stop", px - 0.004, px + 0.004, yf, yf + 0.006, pz + 0.050, pz + 0.058, steel)

    # ---------------- lettering on the -y (street) side: painted, very slightly raised enamel
    for txt, size, z, ox in (("LETTERS TO SANTA", 0.0300, 0.075, 0.0), ("NORTH POLE", 0.0175, 0.035, 0.0)):
        cu = bpy.data.curves.new("Lettering", 'FONT'); cu.body = txt; cu.size = size; cu.extrude = 0.0003
        cu.align_x = 'CENTER'; cu.align_y = 'CENTER'; cu.space_character = 1.08
        o = xk.link(bpy.data.objects.new("Lettering " + txt.split()[0], cu))
        o.data.materials.append(cream)
        o.rotation_euler = (math.radians(90), 0, 0)
        o.location = (XC + ox, -W / 2 - 0.0003, Z0 + z)
        xk.to_mesh(o)
    # painted pinstripe frame round the lettering
    zs0, zs1, xs0, xs1 = Z0 + 0.018, Z0 + 0.105, XC - 0.20, XC + 0.20
    rect = [Vector((xs0, -W / 2 - 0.0002, zs0)), Vector((xs1, -W / 2 - 0.0002, zs0)), Vector((xs1, -W / 2 - 0.0002, zs1)), Vector((xs0, -W / 2 - 0.0002, zs1))]
    for a, b in zip(rect, rect[1:] + rect[:1]):
        d = b - a
        if abs(d.x) > 0:
            box("Pinstripe", min(a.x, b.x), max(a.x, b.x), -W / 2 - 0.0004, -W / 2 + 0.0001, a.z - 0.0012, a.z + 0.0012, cream)
        else:
            box("Pinstripe", a.x - 0.0012, a.x + 0.0012, -W / 2 - 0.0004, -W / 2 + 0.0001, min(a.z, b.z), max(a.z, b.z), cream)

    # ---------------- envelope pushed half way through the slot (165 x 92 mm, 1.2 mm thick with letter)
    EW, EL, ET = 0.092, 0.165, 0.0012
    env = box("Envelope", -EL * 0.58, EL * 0.42, -EW / 2, EW / 2, -ET / 2, ET / 2, paper)
    # UV: map the top face to the whole envelope texture, other faces to the border colour
    me = env.data
    uvl = me.uv_layers.active.data
    for p in me.polygons:
        for li in p.loop_indices:
            v = me.vertices[me.loops[li].vertex_index].co
            if p.normal.z > 0.5:
                u = (v.x + EL * 0.58) / EL; vv = (v.y + EW / 2) / EW
                uvl[li].uv = (1 - u, vv) if False else (u, vv)
            else:
                uvl[li].uv = (0.5, 0.5)
    env.location = (x_front + 0.0, 0.004, Z0 + SZ - 0.002)
    env.rotation_euler = (math.radians(2), math.radians(9), math.radians(-3))

    # ---------------- post, support arm, brace, screws
    PX = XC - 0.07                     # post centre x (under the rear half of the box)
    P = 0.089                          # 4x4 actual size 3.5 in
    arm_t, arm_w = 0.038, 0.140        # 2x6 arm (1.5 x 5.5 in)
    zat = Z0 - 0.0005                  # top of the arm just under the box floor
    post = box("Post", PX - P / 2, PX + P / 2, -P / 2, P / 2, 0.0, zat - arm_t, wood)
    xk.bevel(post, 0.003, 2)
    armo = box("Support arm", x_back - 0.010, x_front - 0.040, -arm_w / 2, arm_w / 2, zat - arm_t, zat, wood)
    xk.bevel(armo, 0.003, 2)
    # 45-degree brace (2x4) from post face to underside of the arm
    bl = 0.30
    brace = box("Brace", -bl / 2, bl / 2, -0.019, 0.019, -0.0445, 0.0445, wood)
    xk.bevel(brace, 0.002, 2)
    ang = math.radians(45)
    bx0 = PX + P / 2; bz_top = zat - arm_t
    cx = bx0 + bl / 2 * math.cos(ang) * 0.92
    cz = bz_top - bl / 2 * math.sin(ang) * 0.92
    brace.location = (cx, 0, cz); brace.rotation_euler = (0, -ang, 0)
    # trim the brace ends flush to post face and arm underside
    c1 = box("c1", bx0 - 0.3, bx0, -0.1, 0.1, bz_top - 0.6, bz_top + 0.1)
    boolean(brace, c1)
    c2 = box("c2", bx0 - 0.1, bx0 + 0.6, -0.1, 0.1, bz_top, bz_top + 0.3)
    boolean(brace, c2)
    # screws fixing the box to the arm through the lower side walls
    for x in (x_back + 0.05, x_front - 0.06):
        for s in (-1, 1):
            xk.prim("cylinder", "Mount screw", steel, loc=(x, s * (W / 2 + 0.0008), Z0 + 0.009), rot=(math.pi / 2, 0, 0), radius=0.0032, depth=0.0016, vertices=16)
