"""Painted wooden toy-soldier drummer ornament (~12 cm figure).
Built like the real peg-turned ornaments: two dowel legs with black painted boots, turned body,
ball head, tall shako with brass screw eye and gold hanging cord, dowel arms, and a small turned
drum with painted rope tension zig-zag and two drumsticks held in the hands."""
import math, bmesh
import numpy as np
import xk

META = dict(name="Toy Soldier Drummer Ornament", category="Tree Ornaments", real_size="12 cm figure (about 5 in), 15.5 cm with hanging loop",
            description="Hand-painted turned-wood toy soldier drummer ornament with shako, drum and gold cord loop.",
            reference="Common 5 in turned-wood nutcracker/toy-soldier tree ornaments (red tunic, black shako, drum, screw-eye cord hanger)")


def drum_side_tex():
    """Drum shell texture: white shell with red rope zig-zag and gold tacks (u = around, v = height)."""
    H, W = 128, 512
    img = np.ones((H, W, 4), np.float32)
    img[..., :3] = (0.86, 0.85, 0.8)
    u = np.linspace(0, 1, W)[None, :]
    v = np.linspace(0, 1, H)[:, None]
    n = 8
    tri = np.abs(((u * n) % 1.0) * 2 - 1)      # 0..1 triangle wave
    line = np.abs(v - (0.12 + 0.76 * tri)) < 0.045
    img[line, :3] = (0.5, 0.03, 0.03)
    tack = ((((u * n) % 1.0) - 0.5) ** 2 * 60 + (v - 0.12) ** 2 * 900 < 0.5) | \
           ((((u * n + 0.5) % 1.0) - 0.5) ** 2 * 60 + (v - 0.88) ** 2 * 900 < 0.5)
    img[tack, :3] = (0.85, 0.65, 0.28)
    return img


def cyl_uv(o):
    """Cylindrical UV: u from angle, v from z range."""
    me = o.data
    zs = [v.co.z for v in me.vertices]; z0, z1 = min(zs), max(zs)
    uv = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        us = []
        for li in poly.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            us.append((math.atan2(co.y, co.x) / (2 * math.pi)) % 1.0)
        if max(us) - min(us) > 0.5:
            us = [x + 1.0 if x < 0.5 else x for x in us]
        for li, uu in zip(poly.loop_indices, us):
            co = me.vertices[me.loops[li].vertex_index].co
            uv.data[li].uv = (uu, (co.z - z0) / max(z1 - z0, 1e-6))


def build():
    from mathutils import Vector
    paint = lambda n, c, r=0.32: xk.mat(n, c, rough=r, coat=0.35)
    red = paint("Lacquer red", (0.42, 0.012, 0.015))
    black = paint("Lacquer black", (0.015, 0.015, 0.017), 0.25)
    white = paint("Lacquer white", (0.85, 0.84, 0.8))
    blue = paint("Lacquer blue", (0.03, 0.07, 0.3))
    skin = paint("Face paint", (0.85, 0.6, 0.47), 0.45)
    gold = xk.mat("Gold paint", (0.86, 0.64, 0.26), rough=0.3, metal=0.9)
    brass = xk.mat("Screw eye brass", (0.82, 0.66, 0.36), rough=0.25, metal=1.0)
    cord = xk.mat("Gold cord", (0.78, 0.58, 0.22), rough=0.45, metal=0.6, sheen=0.5)
    wood = xk.mat("Maple stick", (0.7, 0.52, 0.32), rough=0.55)

    # legs: two dowels, black boots with small heel ring
    for s in (-1, 1):
        x = s * 0.0062
        o = xk.lathe("Boot", [(0, 0), (0.0058, 0), (0.0061, 0.0008), (0.0058, 0.0012), (0.0054, 0.013), (0.0055, 0.0135), (0, 0.0135)], black, 32)
        o.location.x = x
        o = xk.lathe("Leg", [(0, 0.0134), (0.0054, 0.0134), (0.0056, 0.034), (0, 0.035)], blue, 32)
        o.location.x = x
    import bpy
    for s in (-1, 1):
        st = xk.prim("cube", "Leg stripe", gold, loc=(s * 0.0119, 0, 0.024), scale=(0.0004, 0.0012, 0.0095))

    # body: turned tunic with flared hem, belt, crossed white straps
    xk.lathe("Tunic", [(0, 0.033), (0.0135, 0.033), (0.0138, 0.0355), (0.0122, 0.04), (0.0118, 0.055),
                       (0.0122, 0.066), (0.0108, 0.071), (0.006, 0.073), (0, 0.073)], red, 48)
    xk.lathe("Belt", [(0.0119, 0.041), (0.0124, 0.0412), (0.0124, 0.0448), (0.0119, 0.045)], black, 48, cap=False)
    xk.prim("cube", "Buckle", gold, loc=(0, -0.0124, 0.043), scale=(0.0022, 0.0006, 0.0017))
    for s in (-1, 1):
        xk.tube("Cross strap", [(s * 0.011, -0.004, 0.067), (s * 0.004, -0.0123, 0.058), (-s * 0.006, -0.0121, 0.048),
                                (-s * 0.0115, -0.004, 0.0445)], 0.0009, white, res=8)
    for z in (0.052, 0.06, 0.066):
        xk.prim("uv_sphere", "Button", gold, loc=(0.0, -0.0124, z), scale=(0.0011, 0.0006, 0.0011), segments=12, ring_count=6)

    # head: ball with painted face
    hz = 0.0825
    xk.lathe("Neck", [(0, 0.072), (0.0055, 0.072), (0.0055, 0.0755), (0, 0.0755)], skin, 24)
    xk.prim("uv_sphere", "Head", skin, loc=(0, 0, hz), radius=0.0105, segments=40, ring_count=20)
    for s in (-1, 1):
        xk.prim("uv_sphere", "Eye", black, loc=(s * 0.0037, -0.0098, hz + 0.0012), scale=(0.0011, 0.0005, 0.0013), segments=12, ring_count=6)
        xk.prim("uv_sphere", "Cheek", xk.mat("Cheek blush", (0.75, 0.25, 0.22), rough=0.45, coat=0.35),
                loc=(s * 0.0062, -0.0083, hz - 0.002), scale=(0.0018, 0.0006, 0.0015), rot=(0, 0, s * 0.65), segments=12, ring_count=6)
        xk.prim("uv_sphere", "Moustache", black, loc=(s * 0.0024, -0.0101, hz - 0.0028), scale=(0.0028, 0.0008, 0.0009),
                rot=(0, s * 0.3, 0), segments=12, ring_count=6)
    xk.prim("uv_sphere", "Nose", skin, loc=(0, -0.0108, hz - 0.0005), radius=0.0016, segments=12, ring_count=8)
    xk.prim("uv_sphere", "Mouth", xk.mat("Mouth red", (0.5, 0.04, 0.04), rough=0.4, coat=0.35),
            loc=(0, -0.0094, hz - 0.0052), scale=(0.0016, 0.0005, 0.0007), segments=12, ring_count=6)

    # shako hat with gold bands, visor and plume; brass screw eye on top
    sz = hz + 0.0075
    xk.lathe("Shako", [(0, sz), (0.0098, sz), (0.0102, sz + 0.002), (0.0112, sz + 0.026), (0.0105, sz + 0.0275), (0, sz + 0.0278)], black, 48)
    xk.lathe("Hat band", [(0.01, sz + 0.001), (0.0105, sz + 0.001), (0.0108, sz + 0.005), (0.0103, sz + 0.005)], gold, 48)
    xk.lathe("Hat top band", [(0.0109, sz + 0.0225), (0.0114, sz + 0.0225), (0.0116, sz + 0.0255), (0.011, sz + 0.0255)], gold, 48)
    bm = bmesh.new(); n = 16; pts = []
    for i in range(n + 1):
        a = math.pi + math.pi * i / n
        pts.append((0.011 * math.cos(a), 0.003 + 0.0125 * math.sin(a)))
    top = [bm.verts.new((x, y, sz + 0.0015)) for x, y in pts]
    bot = [bm.verts.new((x, y, sz + 0.0002)) for x, y in pts]
    bm.faces.new(top); bm.faces.new(list(reversed(bot)))
    for i in range(n): bm.faces.new((top[i], bot[i], bot[i + 1], top[i + 1]))
    bm.faces.new((top[n], bot[n], bot[0], top[0]))
    from mathutils import Matrix
    bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0.003, sz + 0.001), matrix=Matrix.Rotation(math.radians(12), 3, 'X'))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    xk.from_bmesh("Visor", bm, black, smooth=False)
    xk.prim("cylinder", "Hat badge", gold, loc=(0, -0.0105, sz + 0.014), rot=(math.pi / 2 - 0.04, 0, 0), radius=0.0033, depth=0.0008, vertices=24)
    xk.prim("uv_sphere", "Plume", white, loc=(0.0, -0.0098, sz + 0.0225), scale=(0.0022, 0.0022, 0.0045), segments=16, ring_count=8)
    # screw eye: shank into hat top + ring
    tz = sz + 0.0278
    xk.prim("cylinder", "Screw eye shank", brass, loc=(0, 0, tz + 0.0012), radius=0.0006, depth=0.0024, vertices=12)
    ring = xk.prim("torus", "Screw eye", brass, loc=(0, 0, tz + 0.0045), rot=(math.pi / 2, 0, 0),
                   major_radius=0.0021, minor_radius=0.00055, major_segments=24, minor_segments=8)
    # gold cord loop through the eye, knotted above
    # make a teardrop: two sides meeting at the knot
    left = [(-0.0006 - 0.011 * math.sin(math.pi * t / 10) * (1 - t / 14), 0.0005, tz + 0.006 + 0.028 * t / 10) for t in range(0, 11)]
    right = [(-x, -0.0005, z) for x, _, z in left]
    loop = [(0.0, 0.0, tz + 0.0035)] + right[1:] + [(0, 0, tz + 0.037)] + list(reversed(left[1:])) + [(0.0, 0.0, tz + 0.0035)]
    xk.tube("Hanging cord", loop, 0.00045, cord, res=6)
    xk.prim("uv_sphere", "Cord knot", cord, loc=(0, 0, tz + 0.0068), scale=(0.0013, 0.0013, 0.0017), segments=12, ring_count=8)

    # arms: dowel sleeves from shoulders forward to hands over the drum, epaulettes
    drum_c = Vector((0, -0.0225, 0.042))
    for s in (-1, 1):
        sh = Vector((s * 0.0128, -0.001, 0.067))
        hand = Vector((s * 0.0075, -0.023, 0.0565))
        elbow = Vector((s * 0.0145, -0.008, 0.053))
        xk.tube("Sleeve", [tuple(sh), tuple(elbow), tuple(hand + (elbow - hand).normalized() * 0.003)], 0.0034, red, res=8)
        xk.prim("uv_sphere", "Epaulette", gold, loc=tuple(sh + Vector((0, 0, 0.0015))), scale=(0.0045, 0.0048, 0.0022), segments=16, ring_count=8)
        d = (hand - elbow).normalized()
        cf = xk.prim("cylinder", "Cuff", white, loc=tuple(hand + (elbow - hand).normalized() * 0.0035), radius=0.0037, depth=0.0025, vertices=20)
        cf.rotation_mode = 'QUATERNION'; cf.rotation_quaternion = d.to_track_quat('Z', 'Y')
        xk.prim("uv_sphere", "Hand", skin, loc=tuple(hand), radius=0.0031, segments=16, ring_count=8)
        # drumstick from hand down toward drum head
        tip = Vector((s * 0.003, -0.0245, drum_c.z + 0.0072))
        back = hand + (hand - tip).normalized() * 0.006
        xk.tube("Drumstick", [tuple(back), tuple(tip)], 0.0007, wood, res=2)
        xk.prim("uv_sphere", "Stick bead", wood, loc=tuple(tip), radius=0.0012, segments=12, ring_count=6)

    # drum: shell with rope texture, top/bottom hoops, skin heads; hung on a white sling
    dh, dr = 0.012, 0.0105
    shell = xk.lathe("Drum shell", [(dr, -dh / 2), (dr, dh / 2)], None, 48, cap=False)
    cyl_uv(shell)
    xk.assign(shell, xk.image_mat("Drum shell paint", drum_side_tex(), rough=0.35, coat=0.3))
    xk.lathe("Drum heads", [(0, -dh / 2 + 0.0004), (dr, -dh / 2 + 0.0004), (dr, dh / 2 - 0.0004), (0, dh / 2 - 0.0004)],
             xk.mat("Drum skin", (0.82, 0.76, 0.62), rough=0.6), 48)
    for o in [o for o in bpy.data.objects if o.name.startswith(("Drum shell", "Drum heads", "Drum hoop"))]:
        o.location = drum_c
    # hoops are solid discs only at rim? make them rings: shrink by modelling as lathe without inner fill
    for zz in (-dh / 2 + 0.0009, dh / 2 - 0.0009):
        h = xk.prim("torus", "Drum hoop", blue, loc=(drum_c.x, drum_c.y, drum_c.z + zz), major_radius=dr + 0.0002,
                    minor_radius=0.001, major_segments=48, minor_segments=8)
    xk.tube("Drum sling", [(-0.0125, -0.006, 0.066), (-0.011, -0.016, 0.052), (-0.006, -0.0225 + dr * 0.6, drum_c.z + 0.002)],
            0.0007, white, res=8)
