"""Traditional Erzgebirge (Seiffen-style) nutcracker soldier, ~38 cm.
Construction follows the real lathe-turned figure: round turned plinth, two turned legs with black
boots, turned body with belt, separately turned arms glued at the shoulders, turned head with a
rectangular mouth slot holding the hinged jaw, rear lever pinned through the head, fur beard,
tall shako hat with visor and plume, sword held upright."""
import math, bmesh
import xk

META = dict(name="Nutcracker Soldier", category="Decorations", real_size="38 cm tall, 13 cm base",
            description="Painted lathe-turned wooden nutcracker soldier with working lever jaw, white fur beard, tall shako and sword.",
            reference="Traditional Erzgebirge / Seiffen 38 cm soldier nutcracker (beech/linden, lacquer paint, rabbit-fur beard, rear lever jaw)")


def box(name, m, loc, size, rot=(0, 0, 0), bev=0.0012):
    o = xk.prim("cube", name, m, loc=loc, rot=rot, scale=(size[0] / 2, size[1] / 2, size[2] / 2))
    xk.apply_mods(o)
    import bpy
    bpy.context.view_layer.objects.active = o
    o.select_set(True)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bev: xk.bevel(o, bev, 2)
    return o


def build():
    import bpy
    paint = lambda n, c, r=0.32: xk.mat(n, c, rough=r, coat=0.35)
    red = paint("Lacquer red", (0.42, 0.012, 0.015))
    blue = paint("Lacquer navy", (0.03, 0.06, 0.22))
    black = paint("Lacquer black", (0.015, 0.015, 0.017), 0.25)
    white = paint("Lacquer white", (0.85, 0.84, 0.8))
    green = paint("Lacquer green", (0.02, 0.18, 0.07))
    skin = paint("Face paint", (0.85, 0.6, 0.47), 0.45)
    gold = xk.mat("Gold paint", (0.86, 0.64, 0.26), rough=0.3, metal=0.9)
    silver = xk.mat("Blade", (0.8, 0.8, 0.82), rough=0.2, metal=1.0)
    fur = xk.mat("Rabbit fur beard", (0.88, 0.87, 0.84), rough=0.95, sheen=1.0)
    wood = xk.mat("Beech natural", (0.62, 0.42, 0.24), rough=0.6)
    teeth = paint("Teeth", (0.9, 0.88, 0.8))
    mouth = xk.mat("Mouth cavity", (0.18, 0.02, 0.02), rough=0.7)

    # --- plinth: turned, stepped, green with gold edge line
    xk.lathe("Plinth", [(0, 0), (0.064, 0), (0.065, 0.003), (0.065, 0.012), (0.061, 0.015),
                        (0.058, 0.016), (0.058, 0.019), (0.052, 0.024), (0.046, 0.025), (0, 0.025)], green, 72)
    xk.lathe("Plinth band", [(0.0652, 0.0055), (0.0656, 0.006), (0.0656, 0.0085), (0.0652, 0.009)], gold, 72, cap=False)

    # --- legs: boot (black, with turned sole/heel) + trouser (white), at x = +-0.021
    for s in (-1, 1):
        x = s * 0.021
        b = xk.lathe("Boot", [(0, 0.025), (0.019, 0.025), (0.019, 0.03), (0.0165, 0.032), (0.016, 0.07),
                              (0.0175, 0.075), (0.0175, 0.079), (0, 0.079)], black, 40)
        b.location.x = x
        t = xk.lathe("Trouser", [(0, 0.078), (0.0158, 0.078), (0.0165, 0.1), (0.0175, 0.125), (0, 0.13)], white, 40)
        t.location.x = x
        # boot toe cap (front of the boot)
        toe = xk.prim("uv_sphere", "Boot toe", black, loc=(x, -0.016, 0.03), scale=(0.015, 0.014, 0.007),
                      segments=24, ring_count=12)
        # gold stripe down trouser side
        st = box("Trouser stripe", gold, (x + s * 0.0168, 0, 0.104), (0.0015, 0.004, 0.048), rot=(0, -s * 0.04, 0), bev=0)

    # --- torso: tunic with flared skirt, turned as one piece
    xk.lathe("Tunic", [(0, 0.122), (0.047, 0.122), (0.049, 0.127), (0.046, 0.135), (0.041, 0.15),
                       (0.042, 0.17), (0.045, 0.2), (0.046, 0.212), (0.042, 0.222), (0.03, 0.228), (0, 0.229)], red, 64)
    xk.lathe("Belt", [(0.0425, 0.146), (0.0435, 0.147), (0.0435, 0.158), (0.0425, 0.159)], black, 64, cap=False)
    box("Buckle", gold, (0, -0.0435, 0.1525), (0.016, 0.003, 0.013), bev=0.0008)
    box("Buckle centre", black, (0, -0.0452, 0.1525), (0.009, 0.0012, 0.006), bev=0)
    # crossed white bandolier strap (shoulder to hip)
    xk.tube("Bandolier", [(0.04, -0.028, 0.214), (0.022, -0.041, 0.2), (-0.01, -0.045, 0.176), (-0.038, -0.028, 0.16)],
            0.003, white, res=10)
    # gold buttons down the front placket
    for i, z in enumerate((0.168, 0.182, 0.196, 0.21)):
        r = 0.0425 + (z - 0.17) * 0.09
        xk.prim("uv_sphere", "Button", gold, loc=(0.012, -r - 0.0005, z), scale=(0.003, 0.0018, 0.003), segments=16, ring_count=8)
    # placket line
    box("Placket", white, (0.006, -0.0448, 0.19), (0.003, 0.002, 0.04), bev=0)
    # high collar
    xk.lathe("Collar", [(0, 0.224), (0.026, 0.224), (0.027, 0.236), (0, 0.236)], blue, 48)
    xk.lathe("Collar trim", [(0.0272, 0.234), (0.0275, 0.2345), (0.0275, 0.2365), (0.027, 0.237)], gold, 48, cap=False)

    # --- arms: turned sleeves glued at shoulders, epaulettes, white cuffs, hands
    for s in (-1, 1):
        sx = s * 0.05
        ep = xk.prim("uv_sphere", "Epaulette", gold, loc=(sx * 0.98, 0, 0.215), scale=(0.016, 0.017, 0.007), segments=24, ring_count=12)
        # fringe ring
        xk.lathe("Epaulette fringe", [(0.014, -0.004), (0.016, -0.004), (0.0165, 0.0), (0.0145, 0.001)], gold, 32, cap=False).location = (sx * 0.98, 0, 0.215)
        if s < 0:   # sword arm (left side of figure as seen = +x? keep -x): bent forward, hand in front of chest
            pts = [(sx, 0, 0.208), (sx - s * 0.004, -0.012, 0.18), (sx - s * 0.002, -0.028, 0.162)]
            hand = (sx - s * 0.002, -0.038, 0.158)
        else:       # other arm hanging straight down at the side
            pts = [(sx, 0, 0.208), (sx + 0.003, -0.002, 0.175), (sx + 0.003, -0.004, 0.145)]
            hand = (sx + 0.003, -0.005, 0.127)
        xk.tube("Sleeve", pts, 0.0125, red, res=10)
        # cuff
        d = [pts[-1][i] - pts[-2][i] for i in range(3)]
        L = math.sqrt(sum(c * c for c in d)); d = [c / L for c in d]
        cpos = tuple(pts[-1][i] + d[i] * 0.004 for i in range(3))
        cuff = xk.prim("cylinder", "Cuff", white, loc=cpos, radius=0.0135, depth=0.01, vertices=32)
        cuff.rotation_mode = 'QUATERNION'
        from mathutils import Vector
        cuff.rotation_quaternion = Vector(d).to_track_quat('Z', 'Y')
        xk.prim("uv_sphere", "Hand", skin, loc=hand, scale=(0.0105, 0.0105, 0.012), segments=24, ring_count=12)
        if s < 0:
            hx, hy, hz = hand
            # sword: blade held upright in front of the shoulder, guard + grip in the fist
            box("Grip", black, (hx, hy, hz - 0.004), (0.006, 0.006, 0.028), bev=0.0008)
            box("Guard", gold, (hx, hy, hz + 0.012), (0.026, 0.005, 0.004), bev=0.0008)
            xk.prim("uv_sphere", "Pommel", gold, loc=(hx, hy, hz - 0.019), radius=0.0045, segments=16, ring_count=8)
            bm = bmesh.new()   # tapered blade with central fuller-thickness
            w0, w1, t = 0.0045, 0.0028, 0.0013
            z0, z1 = hz + 0.014, hz + 0.152
            vs = [bm.verts.new(p) for p in [(-w0, -t, z0), (w0, -t, z0), (w0, t, z0), (-w0, t, z0),
                                            (-w1, -t * 0.6, z1), (w1, -t * 0.6, z1), (w1, t * 0.6, z1), (-w1, t * 0.6, z1)]]
            tip = bm.verts.new((0, 0, z1 + 0.012))
            for f in [(0, 3, 2, 1), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]:
                bm.faces.new([vs[i] for i in f])
            for a, b2 in [(4, 5), (5, 6), (6, 7), (7, 4)]:
                bm.faces.new((vs[a], vs[b2], tip))
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bl = xk.from_bmesh("Blade", bm, silver, smooth=False)
            bl.location = (hx, hy, 0); bl.location.z = 0

    # --- head: turned, with front mouth slot cut where the jaw sits
    hz0 = 0.236
    head = xk.lathe("Head", [(0, hz0), (0.022, hz0), (0.031, hz0 + 0.01), (0.034, hz0 + 0.03), (0.033, hz0 + 0.05),
                             (0.03, hz0 + 0.058), (0, hz0 + 0.06)], skin, 64)
    # dark mouth cavity box visible behind the jaw
    box("Mouth slot", mouth, (0, -0.029, hz0 + 0.0175), (0.026, 0.012, 0.012), bev=0)
    # jaw: hinged block that drops in the slot; painted lip + teeth
    box("Jaw", skin, (0, -0.031, hz0 + 0.008), (0.024, 0.016, 0.012), bev=0.0015)
    box("Lower teeth", teeth, (0, -0.0385, hz0 + 0.0145), (0.02, 0.0035, 0.003), bev=0.0006)
    box("Upper teeth", teeth, (0, -0.0368, hz0 + 0.0225), (0.022, 0.0035, 0.003), bev=0.0006)
    box("Lip", red, (0, -0.0358, hz0 + 0.0265), (0.024, 0.004, 0.003), bev=0.0008)
    # nose (turned peg glued in), eyes, brows, cheeks
    nose = xk.prim("uv_sphere", "Nose", skin, loc=(0, -0.0345, hz0 + 0.034), scale=(0.0065, 0.009, 0.008), segments=24, ring_count=12)
    for s in (-1, 1):
        ex = s * 0.012
        xk.prim("uv_sphere", "Eye white", white, loc=(ex, -0.0305, hz0 + 0.042), scale=(0.0058, 0.002, 0.0045), segments=20, ring_count=10)
        xk.prim("uv_sphere", "Pupil", black, loc=(ex - s * 0.0006, -0.0322, hz0 + 0.0418), scale=(0.0028, 0.0012, 0.003), segments=16, ring_count=8)
        xk.tube("Brow", [(ex - 0.006, -0.0305, hz0 + 0.0475), (ex, -0.0325, hz0 + 0.0495), (ex + 0.006, -0.0305, hz0 + 0.0475)], 0.0016, fur, res=6)
        xk.prim("uv_sphere", "Cheek", xk.mat("Cheek blush", (0.75, 0.25, 0.22), rough=0.45, coat=0.35),
                loc=(s * 0.022, -0.0255, hz0 + 0.026), scale=(0.006, 0.0015, 0.005), rot=(0, 0, s * 0.75), segments=16, ring_count=8)
        # moustache lobes
        xk.prim("uv_sphere", "Moustache", fur, loc=(s * 0.0085, -0.0352, hz0 + 0.0295), scale=(0.0105, 0.0045, 0.0045),
                rot=(0, s * 0.35, 0), segments=20, ring_count=10)
        # hair tufts at sides
        xk.prim("uv_sphere", "Side hair", fur, loc=(s * 0.03, 0.006, hz0 + 0.036), scale=(0.007, 0.018, 0.018), segments=20, ring_count=10)
    # beard: fur pad glued under the jaw, hanging onto chest; built from lumpy sphere cluster for fur volume
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=1.0)
    for v in bm.verts:
        x, y, z = v.co
        # wedge shape: wide at top, pointed at bottom
        w = 0.022 * (0.55 + 0.45 * (z + 1) / 2)
        v.co.x = x * w; v.co.y = y * 0.009; v.co.z = z * 0.03
        v.co.x += 0.0012 * math.sin(z * 21 + x * 7)
        v.co.y += 0.0012 * math.cos(z * 17)
    bmesh.ops.translate(bm, verts=bm.verts, vec=(0, -0.034, hz0 - 0.012))
    bd = xk.from_bmesh("Beard", bm, fur)
    xk.subsurf(bd, 1)
    # back hair (white fur strip down back of head)
    xk.prim("uv_sphere", "Back hair", fur, loc=(0, 0.029, hz0 + 0.028), scale=(0.024, 0.008, 0.026), segments=24, ring_count=12)

    # --- lever: flat beech bar pinned through the back of the head, lying in a slot in the back
    hz_p = hz0 + 0.022
    ya, za, yb, zb = 0.026, hz_p + 0.004, 0.05, hz_p - 0.112
    ang = math.atan2(yb - ya, za - zb)
    lev = box("Lever", wood, (0, (ya + yb) / 2, (za + zb) / 2), (0.011, 0.008, math.hypot(yb - ya, za - zb)), rot=(ang, 0, 0), bev=0.0015)
    xk.prim("cylinder", "Lever pin", gold, loc=(0, 0.012, hz_p), rot=(0, math.pi / 2, 0), radius=0.0022, depth=0.0632, vertices=16)
    # lever housing slot in back of tunic (dark recess)
    box("Lever slot", black, (0, 0.0405, 0.19), (0.014, 0.006, 0.07), bev=0)

    # --- shako hat: tall black turned hat, gold top band, visor, plate, plume
    sz0 = hz0 + 0.055
    xk.lathe("Shako", [(0, sz0), (0.035, sz0), (0.036, sz0 + 0.004), (0.039, sz0 + 0.06), (0.04, sz0 + 0.07),
                       (0.038, sz0 + 0.073), (0, sz0 + 0.073)], black, 64)
    xk.lathe("Hat band low", [(0.0357, sz0 + 0.002), (0.0365, sz0 + 0.002), (0.0372, sz0 + 0.012), (0.0364, sz0 + 0.012)], gold, 64)
    xk.lathe("Hat band top", [(0.0394, sz0 + 0.06), (0.0405, sz0 + 0.06), (0.0408, sz0 + 0.069), (0.0398, sz0 + 0.069)], gold, 64)
    # visor: flattened half disc at front
    bm = bmesh.new()
    n = 24; t = 0.0025
    pts = []
    for i in range(n + 1):
        a = math.pi + math.pi * i / n
        pts.append((0.04 * math.cos(a), 0.012 + 0.032 * math.sin(a) * 1.3))
    top = [bm.verts.new((x, y, sz0 + 0.003)) for x, y in pts]
    bot = [bm.verts.new((x, y, sz0 + 0.003 - t)) for x, y in pts]
    bm.faces.new(top); bm.faces.new(list(reversed(bot)))
    for i in range(n):
        bm.faces.new((top[i], bot[i], bot[i + 1], top[i + 1]))
    bm.faces.new((top[n], bot[n], bot[0], top[0]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    from mathutils import Matrix
    bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0.012, sz0 + 0.003), matrix=Matrix.Rotation(math.radians(14), 3, 'X'))
    vis = xk.from_bmesh("Visor", bm, black, smooth=False)
    # generic star plate on front
    bm = bmesh.new(); pts = []
    for i in range(10):
        a = math.pi / 2 + i * math.pi / 5
        r = 0.011 if i % 2 == 0 else 0.0045
        pts.append((r * math.cos(a), r * math.sin(a)))
    f = [bm.verts.new((x, 0, z)) for x, z in pts]
    bm.faces.new(f)
    ext = bmesh.ops.extrude_face_region(bm, geom=bm.faces[:])
    bmesh.ops.translate(bm, verts=[e for e in ext["geom"] if isinstance(e, bmesh.types.BMVert)], vec=(0, -0.002, 0))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    star = xk.from_bmesh("Hat star", bm, gold, smooth=False)
    star.location = (0, -0.0385, sz0 + 0.035); star.rotation_euler.x = math.radians(-1.5)
    # chin strap
    xk.tube("Chin strap", [(-0.033, -0.004, sz0 + 0.004), (-0.03, -0.022, hz0 + 0.008), (0, -0.036, hz0 - 0.004),
                            (0.03, -0.022, hz0 + 0.008), (0.033, -0.004, sz0 + 0.004)], 0.0015, gold, res=12)
    # plume: turned pompom holder + feather tuft
    xk.lathe("Plume holder", [(0, sz0 + 0.072), (0.006, sz0 + 0.072), (0.005, sz0 + 0.078), (0, sz0 + 0.079)], gold, 24)
    pl = xk.prim("uv_sphere", "Plume", white, loc=(0, -0.002, sz0 + 0.086), scale=(0.0085, 0.0085, 0.012), segments=24, ring_count=12)
