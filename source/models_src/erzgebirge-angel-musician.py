"""Erzgebirge turned-wood angel musician with candle holder.
Reference: traditional Grünhainichen/Erzgebirge angel figurines (~10-11 cm): turned bell-shaped white gown,
round turned head with curly gold hair, separately cut flat wings painted green with white dots, glued-in
turned arms; holds a trumpet to the lips and carries a small metal candle cup with a mini candle."""
import math, bmesh, bpy
import xk
from mathutils import Vector

META = dict(name="Erzgebirge Angel Musician with Candle", category="Figurines",
            real_size="approx. 9 cm to the hair top, 9.7 cm to the flame tip, 4.7 cm gown diameter",
            description="Hand-turned and painted wooden angel: white bell gown with gold dot pattern and red hem band, "
                        "flat fretsaw-cut green wings with white painted dots, curly gold hair, brass trumpet at the lips "
                        "and a brass candle cup with a 10 mm mini candle in the other hand.",
            reference="Traditional Erzgebirge (Grünhainichen-style) turned-wood angel musicians with candle holder, ~10-11 cm")

def join(objs, name):
    for o in bpy.context.selected_objects: o.select_set(False)
    for o in objs: o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    o = bpy.context.active_object; o.name = name
    return o

def wing(side, green, white, edge):
    """flat fretsaw-cut wing, 2.6 mm thick plywood/limewood, outline in local (u,v) -> x,z."""
    out = [(0.000, 0.012), (0.005, 0.021), (0.013, 0.026), (0.021, 0.025), (0.027, 0.019), (0.029, 0.010),
           (0.027, 0.002), (0.028, -0.004), (0.024, -0.008), (0.022, -0.014), (0.017, -0.015), (0.014, -0.021),
           (0.009, -0.019), (0.005, -0.016), (0.000, -0.006)]
    # smooth outline by Chaikin
    pts = out
    for _ in range(2):
        n = []
        for i in range(len(pts)):
            a = Vector(pts[i]); b = Vector(pts[(i + 1) % len(pts)])
            n += [tuple(a * 0.75 + b * 0.25), tuple(a * 0.25 + b * 0.75)]
        pts = n
    t = 0.0026
    bm = bmesh.new()
    vs = [bm.verts.new((u, -t / 2, v)) for u, v in pts]
    f = bm.faces.new(vs)
    r = bmesh.ops.extrude_face_region(bm, geom=[f])
    for v in [e for e in r["geom"] if isinstance(e, bmesh.types.BMVert)]: v.co.y += t
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    w = xk.from_bmesh(f"Wing {side}", bm, green, smooth=False)
    xk.bevel(w, 0.0005, 2, 40)
    parts = [w]
    dots = [(0.012, 0.019), (0.020, 0.019), (0.006, 0.012), (0.014, 0.012), (0.022, 0.011), (0.009, 0.004),
            (0.017, 0.004), (0.023, 0.001), (0.012, -0.004), (0.019, -0.007), (0.012, -0.012)]
    for i, (u, v) in enumerate(dots):
        for fy in (-1, 1):
            d = xk.prim("uv_sphere", f"Dot", white, loc=(u, fy * (t / 2 + 0.00005), v), radius=0.0013, segments=12, ring_count=6)
            d.scale = (1, 0.22, 1); parts.append(d)
    # thin gold edge line painted along the outline (tube slightly proud of the face, both sides)
    for fy in (-1, 1):
        ring = [(u * 0.93 + 0.001, fy * (t / 2 + 0.00004), v * 0.93) for (u, v) in pts[::3]]
        e = xk.tube("Edge", ring, 0.00028, edge, res=3, bevel_res=1, closed=True)
        e.scale.y = 0.4; parts.append(e)
    xk.apply_mods(w)
    for p in parts[1:]:
        bpy.context.view_layer.objects.active = p
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return join(parts, f"Wing {side}")

def build():
    white = xk.mat("Gown white paint", (0.88, 0.87, 0.83), rough=0.45, coat=0.15)
    gold = xk.mat("Gold paint", (0.86, 0.64, 0.25), rough=0.35, metal=0.8)
    red = xk.mat("Red paint", (0.55, 0.04, 0.04), rough=0.45)
    green = xk.mat("Wing green paint", (0.06, 0.30, 0.12), rough=0.45, coat=0.1)
    dotw = xk.mat("Dot white paint", (0.93, 0.92, 0.88), rough=0.4)
    skin = xk.mat("Skin paint", (0.90, 0.70, 0.56), rough=0.5)
    cheek = xk.mat("Cheek paint", (0.88, 0.45, 0.40), rough=0.5)
    hair = xk.mat("Hair yellow paint", (0.85, 0.60, 0.16), rough=0.45)
    black = xk.mat("Eye black", (0.02, 0.02, 0.02), rough=0.3)
    mouth = xk.mat("Mouth red", (0.6, 0.08, 0.07), rough=0.4)
    brass = xk.mat("Brass", (0.88, 0.70, 0.36), rough=0.25, metal=1.0)
    wax = xk.mat("Candle wax", (0.92, 0.90, 0.82), rough=0.4, sss=0.2)
    wick = xk.mat("Wick", (0.05, 0.04, 0.03), rough=0.9)
    flame = xk.mat("Flame", (1.0, 0.75, 0.3), rough=0.5, emit=(1.0, 0.62, 0.2), emit_strength=6.0)

    # ---------------- turned bell gown (one turned piece incl. torso)
    gown = [(0, 0.0005), (0.0225, 0.0005), (0.0230, 0.0015), (0.0228, 0.004), (0.0205, 0.014), (0.0172, 0.026),
            (0.0138, 0.040), (0.0112, 0.052), (0.0098, 0.060), (0.0080, 0.0645), (0.0045, 0.0665), (0, 0.0668)]
    xk.lathe("Gown (turned body)", gown, white, segments=64)
    xk.lathe("Hem band", [(0.0229, 0.0012), (0.0236, 0.0022), (0.0234, 0.0060), (0.0226, 0.0068)], red, segments=64, cap=False)
    # gold painted dots in staggered rings on the skirt
    def gr(z):  # gown radius at height z
        for (r0, z0), (r1, z1) in zip(gown, gown[1:]):
            if z0 <= z <= z1 and z1 > z0: return r0 + (r1 - r0) * (z - z0) / (z1 - z0)
        return 0.01
    for k, z in enumerate((0.011, 0.020, 0.029, 0.038, 0.047)):
        n = 14 - 2 * k
        for i in range(n):
            a = 2 * math.pi * (i + 0.5 * (k % 2)) / n
            r = gr(z) + 0.0001
            d = xk.prim("uv_sphere", "Gold dot", gold, loc=(r * math.cos(a), r * math.sin(a), z), radius=0.0011, segments=10, ring_count=5)
            d.scale = (0.3, 1, 1); d.rotation_euler = (0, 0, a)
    # collar
    xk.lathe("Collar", [(0.0060, 0.0650), (0.0095, 0.0638), (0.0098, 0.0652), (0.0062, 0.0672)], gold, segments=40)

    # ---------------- head
    hz = 0.0775
    xk.prim("cylinder", "Neck", skin, loc=(0, 0, 0.068), radius=0.0042, depth=0.004, vertices=20)
    xk.prim("uv_sphere", "Head", skin, loc=(0, 0, hz), radius=0.0108, segments=40, ring_count=24)
    for sx in (-1, 1):
        e = xk.prim("uv_sphere", "Eye", black, loc=(0.0036 * sx, -0.0101, hz + 0.0012), radius=0.0009, segments=10, ring_count=6)
        e.scale = (1, 0.4, 1.3)
        c = xk.prim("uv_sphere", "Cheek", cheek, loc=(0.0060 * sx, -0.0088, hz - 0.0022), radius=0.0018, segments=10, ring_count=6)
        c.scale = (1, 0.3, 0.8); c.rotation_euler = (0, 0, 0.6 * sx)
    m = xk.prim("uv_sphere", "Mouth (O, playing)", mouth, loc=(0, -0.0106, hz - 0.0040), radius=0.0011, segments=10, ring_count=6)
    m.scale = (1, 0.4, 1)
    # hair: painted cap over back/top + turned curls
    hcap = xk.prim("uv_sphere", "Hair cap", hair, loc=(0, 0.0012, hz + 0.0012), radius=0.0112, segments=40, ring_count=24)
    for v in hcap.data.vertices:  # cut the face opening: pull front-lower verts inside the head
        d = Vector(v.co).normalized()
        if d.y < -0.25 and d.z < 0.55: v.co *= 0.9
    for ring, (el, n) in enumerate(((0.75, 6), (0.35, 10), (-0.05, 12), (-0.40, 10))):
        for i in range(n):
            az = 2 * math.pi * i / n
            d = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
            if d.y < -0.35 and d.z < 0.6: continue  # keep the face clear
            if d.y < -0.1 and el < 0: continue
            p = Vector((0, 0.0012, hz + 0.0012)) + d * 0.0110
            xk.prim("uv_sphere", "Curl", hair, loc=p, radius=0.0030 if ring < 3 else 0.0026, segments=12, ring_count=8)

    # ---------------- wings (glued into a slot in the back)
    wl = wing("L", green, dotw, gold)
    wl.location = (-0.002, 0.0098, 0.049); wl.rotation_euler = (0, 0, math.radians(-155))
    wr = wing("R", green, dotw, gold)
    wr.location = (0.002, 0.0098, 0.049); wr.rotation_euler = (0, 0, math.radians(-25))

    # ---------------- arms (turned, white sleeves) + hands
    # right arm raised: hand holds the trumpet near the mouth
    sR = [(0.0085, 0.0005, 0.0625), (0.0130, -0.004, 0.0585), (0.0125, -0.012, 0.0610), (0.0070, -0.0190, 0.0680)]
    xk.tube("Arm R", sR, 0.0034, white, res=8, bevel_res=3)
    xk.prim("uv_sphere", "Hand R", skin, loc=(0.0055, -0.0215, 0.0695), radius=0.0030, segments=14, ring_count=8)
    # left arm forward/out: hand holds the candle cup
    sL = [(-0.0085, 0.0005, 0.0625), (-0.0140, -0.004, 0.0565), (-0.0175, -0.0120, 0.0520), (-0.0195, -0.0205, 0.0525)]
    xk.tube("Arm L", sL, 0.0034, white, res=8, bevel_res=3)
    hl = Vector((-0.0200, -0.0235, 0.0530))
    xk.prim("uv_sphere", "Hand L", skin, loc=hl, radius=0.0031, segments=14, ring_count=8)
    for sp in (sR, sL):
        p = Vector(sp[-1]); d = (Vector(sp[-1]) - Vector(sp[-2])).normalized()
        c = xk.lathe("Sleeve cuff", [(0.0034, 0), (0.0041, 0.0004), (0.0041, 0.0018), (0.0034, 0.0022)], gold, segments=20, cap=False)
        c.rotation_euler = d.to_track_quat('Z', 'Y').to_euler(); c.location = p - d * 0.0018

    # ---------------- brass trumpet: mouthpiece at the lips, straight leadpipe, flared bell
    mp = Vector((0, -0.0112, hz - 0.0040))
    bell_end = Vector((0.0080, -0.0420, 0.0585))
    d = (bell_end - mp).normalized()
    L = (bell_end - mp).length
    tr = xk.lathe("Trumpet", [(0.0, 0.0), (0.0011, 0.0), (0.0013, 0.0012), (0.0007, 0.0030), (0.0009, L * 0.55),
                              (0.0016, L * 0.75), (0.0032, L * 0.92), (0.0058, L), (0.0052, L), (0.0028, L * 0.93), (0.0, L * 0.93)],
                  brass, segments=32)
    tr.rotation_euler = d.to_track_quat('Z', 'Y').to_euler(); tr.location = mp
    # ferrule/garland ring on the bell and a tuning loop under the pipe
    g = xk.prim("torus", "Bell garland", brass, major_radius=0.0018, minor_radius=0.00035, major_segments=24, minor_segments=8)
    g.rotation_euler = tr.rotation_euler; g.location = mp + d * (L * 0.80)
    side = d.cross(Vector((0, 0, 1))).normalized(); down = d.cross(side).normalized()
    a0 = mp + d * (L * 0.30); a1 = mp + d * (L * 0.62)
    xk.tube("Tuning loop", [a0, a0 + down * 0.0035, (a0 + a1) / 2 + down * 0.0045, a1 + down * 0.0035, a1], 0.0007, brass, res=6, bevel_res=2)

    # ---------------- candle cup in the left hand with mini candle
    cz = hl.z + 0.0022
    cup = xk.lathe("Candle cup", [(0, 0), (0.0040, 0), (0.0045, 0.0010), (0.0060, 0.0014), (0.0062, 0.0020), (0.0058, 0.0024),
                                  (0.0058, 0.0090), (0.0062, 0.0095), (0.0053, 0.0095), (0.0053, 0.0030), (0, 0.0030)], brass, segments=40)
    cup.location = (hl.x, hl.y, cz)
    cz2 = cz + 0.0030
    xk.lathe("Mini candle", [(0, 0), (0.0050, 0), (0.0050, 0.026), (0.0046, 0.0272), (0.0010, 0.0275), (0, 0.0272)], wax, segments=32).location = (hl.x, hl.y, cz2)
    xk.prim("cylinder", "Wick", wick, loc=(hl.x, hl.y, cz2 + 0.0285), radius=0.00045, depth=0.003, vertices=8)
    fl = xk.lathe("Flame", [(0, 0), (0.0018, 0.0015), (0.0021, 0.0040), (0.0012, 0.0075), (0, 0.0100)], flame, segments=20)
    fl.location = (hl.x, hl.y, cz2 + 0.0290)
