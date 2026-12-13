"""Toy steam locomotive (0-4-0 tender engine) on a short piece of 45 mm gauge track.
Built like a large-scale (G gauge, ~1:22.5) Christmas garden/floor train: inside frames, two coupled
spoked drivers with balance weights and crank pins, coupling rod + main rod to a crosshead and slide bar,
outside cylinders with steam chests, boiler with brass bands and handrails, smokebox with hinged door,
flared stack, steam dome, bell, headlamp, cab with spectacle windows, slatted pilot, 4-wheel coal tender."""
import math, bmesh, random
import numpy as np
from mathutils import Vector
import bpy
import xk

META = dict(name="Toy Steam Train", category="Toys",
            real_size="Locomotive + tender 430 mm long, 185 mm tall; 45 mm (G) gauge track 520 mm long",
            description="Red-and-green 0-4-0 toy steam engine with spoked drivers, coupling and main rods, crosshead, flared stack, brass dome and bell, coal tender, on wooden-tie track.",
            reference="Large-scale (G gauge 45 mm, ~1:22.5) Christmas toy 0-4-0 tender locomotives, e.g. Lionel North Pole / Bachmann Big Haulers style; real 0-4-0 construction")

GA = 0.045                 # track gauge (inside of rail heads)
RAIL_H = 0.0084            # code 332 rail
TIE_H = 0.006
RAIL_TOP = TIE_H + RAIL_H
RC = GA / 2 + 0.0018       # rail centre y


def M():
    return dict(
        green=xk.mat("Gloss green enamel", (0.03, 0.20, 0.07), rough=0.25, coat=0.8),
        red=xk.mat("Gloss red enamel", (0.52, 0.025, 0.02), rough=0.28, coat=0.8),
        black=xk.mat("Satin black", (0.018, 0.018, 0.02), rough=0.35, coat=0.4),
        brass=xk.mat("Polished brass", (0.86, 0.66, 0.30), rough=0.22, metal=1.0),
        steel=xk.mat("Rod steel", (0.62, 0.62, 0.64), rough=0.28, metal=1.0),
        rail=xk.mat("Rail nickel silver", (0.55, 0.55, 0.52), rough=0.32, metal=1.0),
        wood=xk.image_mat("Tie wood", wood_tex(), rough=0.8),
        coal=xk.mat("Coal", (0.02, 0.02, 0.022), rough=0.55),
        glass=xk.mat("Window glass", (0.05, 0.07, 0.08), rough=0.05, coat=1.0),
        lamp=xk.mat("Lamp lens", (1.0, 0.85, 0.55), rough=0.1, emit=(1.0, 0.8, 0.5), emit_strength=3.0),
    )


def wood_tex(n=256):
    rng = np.random.default_rng(2)
    x = np.linspace(0, 1, n)[None, :]; y = np.linspace(0, 1, n)[:, None]
    g = np.sin(y * 60 + np.sin(x * 7) * 1.5 + rng.normal(0, 0.3, (n, 1))) * 0.5 + 0.5
    img = np.ones((n, n, 4), np.float32)
    img[..., 0] = 0.30 + 0.06 * g; img[..., 1] = 0.19 + 0.04 * g; img[..., 2] = 0.11 + 0.02 * g
    return img


# ------------------------------------------------------------------ helpers
def box(name, c, s, m, bev=0.0008):
    o = xk.prim("cube", name, m, loc=c, scale=(s[0] / 2, s[1] / 2, s[2] / 2))
    apply_tf(o)
    if bev: xk.bevel(o, bev, 2)
    return o


def cyl(name, c, r, d, m, axis='Z', v=32):
    rot = {'Z': (0, 0, 0), 'X': (0, math.pi / 2, 0), 'Y': (math.pi / 2, 0, 0)}[axis]
    return xk.prim("cylinder", name, m, loc=c, rot=rot, radius=r, depth=d, vertices=v)


def apply_tf(o):
    for ob in bpy.context.selected_objects: ob.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return o


def join(objs, name):
    for ob in bpy.context.selected_objects: ob.select_set(False)
    for o in objs:
        xk.apply_mods(o); o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    o = bpy.context.active_object; o.name = name
    return o


def lathe_x(name, prof, m, seg=48, cap=True):
    """lathe around X axis: profile (radius, x)."""
    o = xk.lathe(name, [(r, z) for r, z in prof], m, segments=seg, cap=cap)
    o.rotation_euler = (0, math.pi / 2, 0)
    apply_tf(o)
    return o


def bar(name, p0, p1, h, t, y, m, boss=0.0):
    """flat rod in the XZ plane at depth y, from p0=(x,z) to p1, height h, thickness t, round bosses at ends."""
    dx, dz = p1[0] - p0[0], p1[1] - p0[1]
    L = math.hypot(dx, dz)
    o = xk.prim("cube", name, m, loc=((p0[0] + p1[0]) / 2, y, (p0[1] + p1[1]) / 2),
                rot=(0, -math.atan2(dz, dx), 0), scale=(L / 2, t / 2, h / 2))
    apply_tf(o); xk.bevel(o, 0.0004, 1)
    parts = [o]
    if boss:
        for p in (p0, p1):
            parts.append(cyl(name + "Boss", (p[0], y, p[1]), boss, t * 1.15, m, 'Y', 20))
    return join(parts, name)


def wheel(name, r, w, nsp, crank_ang, crank_r, mats, side, x, y, z, counterweight=True):
    """Spoked wheel; axis along Y. side=+1 for the +Y wheel (flange towards -Y, i.e. inside the gauge)."""
    tire, spoke_m = mats
    parts = []
    r_in = r * 0.80
    rf = r + 0.0022
    prof = [(r_in, -w / 2), (r - 0.0004, -w / 2), (r, -w / 2 + 0.0008), (r * 0.995, w / 2 - 0.0022),
            (rf - 0.0006, w / 2 - 0.0013), (rf, w / 2 - 0.0006), (rf - 0.0008, w / 2), (r_in, w / 2), (r_in, -w / 2)]
    parts.append(xk.lathe(name + "Tire", prof, tire, segments=64, cap=False))
    # rim (inner ring painted like spokes)
    parts.append(xk.lathe(name + "Rim", [(r_in * 0.86, -w * 0.32), (r_in + 0.0003, -w * 0.32), (r_in + 0.0003, w * 0.32),
                                          (r_in * 0.86, w * 0.32), (r_in * 0.86, -w * 0.32)], spoke_m, segments=64, cap=False))
    hub_r = r * 0.22
    parts.append(cyl(name + "Hub", (0, 0, 0), hub_r, w * 0.9, spoke_m, 'Z', 24))
    parts.append(cyl(name + "AxleEnd", (0, 0, -w * 0.5), hub_r * 0.55, w * 0.5, tire, 'Z', 16))
    for k in range(nsp):
        a = 2 * math.pi * k / nsp
        rm = (hub_r + r_in * 0.86) / 2
        L = r_in * 0.86 - hub_r + 0.002
        sp = xk.prim("cube", name + "Spoke", spoke_m, loc=(rm * math.cos(a), rm * math.sin(a), 0), rot=(0, 0, a),
                     scale=(L / 2, r * 0.045, w * 0.22))
        apply_tf(sp)
        # taper: narrower at rim
        for v in sp.data.vertices:
            rr = math.hypot(v.co.x, v.co.y)
            if rr > rm:
                tdir = Vector((-math.sin(a), math.cos(a), 0))
                off = tdir.dot(Vector((v.co.x, v.co.y, 0)))
                v.co.x -= tdir.x * off * 0.35; v.co.y -= tdir.y * off * 0.35
        parts.append(sp)
    if crank_r:
        # balance weight: crescent sector opposite the crank pin, filling between spokes
        if counterweight:
            bm = bmesh.new()
            a0 = crank_ang + math.pi - math.radians(48); a1 = crank_ang + math.pi + math.radians(48)
            ns = 16; ri2 = r_in * 0.50; ro2 = r_in * 0.87
            for zz in (-w * 0.26, w * 0.26):
                pass
            verts = []
            for zz in (-w * 0.26, w * 0.26):
                row = []
                for i in range(ns + 1):
                    a = a0 + (a1 - a0) * i / ns
                    row.append((bm.verts.new((ri2 * math.cos(a), ri2 * math.sin(a), zz)),
                                bm.verts.new((ro2 * math.cos(a), ro2 * math.sin(a), zz))))
                verts.append(row)
            b, t = verts
            for i in range(ns):
                bm.faces.new((b[i][0], b[i + 1][0], b[i + 1][1], b[i][1]))
                bm.faces.new((t[i][1], t[i + 1][1], t[i + 1][0], t[i][0]))
                bm.faces.new((b[i][1], b[i + 1][1], t[i + 1][1], t[i][1]))
                bm.faces.new((t[i][0], t[i + 1][0], b[i + 1][0], b[i][0]))
            bm.faces.new((b[0][0], b[0][1], t[0][1], t[0][0]))
            bm.faces.new((t[ns][0], t[ns][1], b[ns][1], b[ns][0]))
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            parts.append(xk.from_bmesh(name + "Weight", bm, spoke_m, smooth=False))
        # crank boss (on the outer face = local -Z before rotation for side +1)
        cx, cz = crank_r * math.cos(crank_ang), crank_r * math.sin(crank_ang)
        parts.append(cyl(name + "CrankBoss", (cx, cz, -w * 0.35), r * 0.17, w * 0.6, spoke_m, 'Z', 20))
    o = join(parts, name)
    # local Z -> world: side +1 wheel at +Y, its outer face must point +Y: local -Z -> +Y => rotate X by +90deg
    o.rotation_euler = (math.pi / 2 * side, 0, 0)
    o.location = (x, y, z)
    apply_tf(o)
    # local (cx, cz) maps to world: X stays X; local Y -> world Z*side... after rot X(+90): y->z, z->-y
    return o


def crank_world(x, z, ang, cr, side):
    # local (cos, sin) in wheel XY; after rot X(side*90): local y -> world z*side
    return (x + cr * math.cos(ang), z + cr * math.sin(ang) * side)


def build():
    mt = M()
    # ======================= TRACK
    x0, x1 = -0.30, 0.22
    n_ties = 18
    for i in range(n_ties):
        x = x0 + 0.014 + (x1 - x0 - 0.028) * i / (n_ties - 1)
        t = box("Tie", (x, 0, TIE_H / 2), (0.011, 0.082, TIE_H), mt["wood"], 0.0008)
        # spikes / chairs: small plates where rail sits
        for s in (-1, 1):
            box("TiePlate", (x, s * RC, TIE_H + 0.0004), (0.009, 0.010, 0.0008), mt["black"], 0)
    for s in (-1, 1):
        bm = bmesh.new()
        prof = [(-0.0032, 0), (0.0032, 0), (0.0032, 0.0008), (0.0008, 0.0016), (0.0008, 0.0062), (0.0018, 0.0066),
                (0.0018, RAIL_H), (-0.0018, RAIL_H), (-0.0018, 0.0066), (-0.0008, 0.0062), (-0.0008, 0.0016), (-0.0032, 0.0008)]
        a = [bm.verts.new((x0, s * RC + py, TIE_H + 0.0008 + pz * (RAIL_H - 0.0008) / RAIL_H)) for py, pz in prof]
        b = [bm.verts.new((x1, s * RC + py, TIE_H + 0.0008 + pz * (RAIL_H - 0.0008) / RAIL_H)) for py, pz in prof]
        n = len(prof)
        for i in range(n): bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]))
        bm.faces.new(a[::-1]); bm.faces.new(b)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        xk.from_bmesh("Rail", bm, mt["rail"], smooth=False)
    rail_top = TIE_H + 0.0008 + (RAIL_H - 0.0008)

    # ======================= LOCOMOTIVE (driver centre x=0)
    DR = 0.026; WW = 0.0075; WY = RC - 0.0012     # wheel centre y (tread over rail head)
    AZ = rail_top + DR
    AX = (0.032, -0.032)
    CR = 0.011
    FP = 0.072                                     # footplate underside
    ang = {1: math.radians(-55), -1: math.radians(35)}   # quartered cranks
    for side in (1, -1):
        for ax in AX:
            wheel("Driver", DR, WW, 12, ang[side], CR, (mt["steel"], mt["red"]), side, ax, side * WY, AZ)
    for ax in AX:
        cyl("Axle", (ax, 0, AZ), 0.0035, 2 * WY, mt["steel"], 'Y', 16)

    # frames + footplate + buffer beams
    for s in (-1, 1):
        box("Frame", (0.020, s * 0.0165, 0.050), (0.21, 0.004, 0.040), mt["black"])
    box("Footplate", (0.025, 0, FP + 0.0015), (0.225, 0.092, 0.003), mt["black"])
    for s in (-1, 1):
        box("Valance", (0.025, s * 0.0455, FP - 0.004), (0.225, 0.0025, 0.008), mt["red"], 0.0005)
    box("BufferBeam", (0.135, 0, FP - 0.006), (0.010, 0.094, 0.022), mt["red"])
    box("RearBeam", (-0.0875, 0, FP - 0.006), (0.009, 0.094, 0.022), mt["red"])
    # splashers over drivers
    for s in (-1, 1):
        for ax in AX:
            sp = xk.lathe("Splasher", [(DR + 0.0040, -0.0045), (DR + 0.0065, -0.0045), (DR + 0.0065, 0.0045), (DR + 0.0040, 0.0045), (DR + 0.0040, -0.0045)],
                          mt["red"], segments=48, cap=False)
            sp.rotation_euler = (math.pi / 2, 0, 0); sp.location = (ax, s * WY, AZ)
            apply_tf(sp)
            bm = bmesh.new(); bm.from_mesh(sp.data)
            bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z < FP + 0.001], context='VERTS')
            bm.to_mesh(sp.data); bm.free()

    # pilot (cowcatcher): slats from beam down/forward to a point
    for i in range(9):
        y = (i - 4) * 0.0095
        top = (0.140, y, FP - 0.016)
        bot = (0.168, y * 0.45, rail_top + 0.004)
        d = Vector(bot) - Vector(top)
        o = xk.prim("cube", "PilotSlat", mt["red"], loc=tuple((Vector(top) + Vector(bot)) / 2),
                    scale=(d.length / 2, 0.0018, 0.0022))
        o.rotation_euler = Vector((1, 0, 0)).rotation_difference(d.normalized()).to_euler()
        apply_tf(o)
    box("PilotBase", (0.166, 0, rail_top + 0.004), (0.006, 0.045, 0.004), mt["red"], 0.0006)
    box("Coupler", (0.152, 0, FP - 0.010), (0.020, 0.008, 0.006), mt["black"])

    # boiler
    BZ = FP + 0.003 + 0.031
    BR = 0.031
    xb0, xb1 = -0.048, 0.092
    lathe_x("Boiler", [(0, xb0), (BR, xb0), (BR, xb1), (0, xb1)], mt["green"], seg=64)
    bpy.context.active_object.location = (0, 0, BZ); apply_tf(bpy.context.active_object)
    for xb in (xb0 + 0.004, 0.010, 0.052, xb1 - 0.002):
        o = lathe_x("BoilerBand", [(BR + 0.0005, xb - 0.002), (BR + 0.0012, xb - 0.0015), (BR + 0.0012, xb + 0.0015), (BR + 0.0005, xb + 0.002)], mt["brass"], seg=64, cap=False)
        o.location = (0, 0, BZ); apply_tf(o)
    # smokebox + door
    SR = 0.0335
    o = lathe_x("Smokebox", [(0, xb1), (SR, xb1), (SR, 0.128), (SR - 0.0015, 0.1295), (0, 0.1295)], mt["black"], seg=64)
    o.location = (0, 0, BZ); apply_tf(o)
    o = lathe_x("SmokeboxDoor", [(SR - 0.001, 0.1295), (SR - 0.0035, 0.1315), (SR * 0.55, 0.1345), (0, 0.1355)], mt["black"], seg=64, cap=False)
    o.location = (0, 0, BZ); apply_tf(o)
    o = lathe_x("DoorRing", [(SR - 0.0005, 0.1290), (SR + 0.0004, 0.1295), (SR + 0.0004, 0.1305), (SR - 0.0012, 0.1312)], mt["brass"], seg=64, cap=False)
    o.location = (0, 0, BZ); apply_tf(o)
    cyl("DoorDart", (0.137, 0, BZ), 0.0035, 0.004, mt["brass"], 'X', 16)
    for dz in (0.016, -0.016):
        box("DoorHinge", (0.131, -0.012, BZ + dz), (0.0025, 0.026, 0.0035), mt["black"], 0.0005)
    box("Saddle", (0.110, 0, FP + 0.012), (0.034, 0.050, 0.020), mt["black"])
    # stack (flared, diamond-toy style), dome, sand dome, bell, headlamp, whistle
    stz = BZ + SR - 0.002
    xk.lathe("Stack", [(0.0135, stz - 0.004), (0.0135, stz + 0.004), (0.0105, stz + 0.010), (0.0100, stz + 0.026),
                       (0.0150, stz + 0.040), (0.0185, stz + 0.046), (0.0185, stz + 0.049), (0.0160, stz + 0.049),
                       (0.0128, stz + 0.044), (0.0085, stz + 0.040), (0.0085, stz + 0.020)], mt["black"], segments=48, cap=False)
    bpy.context.active_object.location.x = 0.106
    xk.lathe("StackCap", [(0.0186, stz + 0.0465), (0.0193, stz + 0.0470), (0.0193, stz + 0.0490), (0.0180, stz + 0.0495)], mt["brass"], segments=48, cap=False).location.x = 0.106
    dz0 = BZ + BR - 0.004
    for (dx, rr, hh, m_) in ((0.030, 0.0145, 0.022, mt["brass"]), (-0.012, 0.0105, 0.014, mt["green"])):
        d = xk.lathe("Dome", [(rr * 1.35, dz0 - 0.002), (rr * 1.30, dz0 + 0.002), (rr, dz0 + 0.007), (rr, dz0 + hh * 0.6),
                              (rr * 0.8, dz0 + hh * 0.9), (rr * 0.45, dz0 + hh), (0, dz0 + hh + 0.0005)], m_, segments=48)
        d.location.x = dx
    # bell on yoke
    bz = BZ + BR
    box("BellYoke", (0.068, 0, bz + 0.004), (0.004, 0.016, 0.008), mt["black"], 0.0004)
    xk.lathe("Bell", [(0.0085, bz + 0.009), (0.0090, bz + 0.010), (0.0068, bz + 0.013), (0.0060, bz + 0.019),
                      (0.0045, bz + 0.022), (0.0015, bz + 0.0235), (0, bz + 0.0238)], mt["brass"], segments=32).location.x = 0.068
    # headlamp on smokebox top front
    hz = BZ + SR
    box("LampBody", (0.122, 0, hz + 0.008), (0.016, 0.016, 0.018), mt["black"], 0.0012)
    cyl("LampLens", (0.1305, 0, hz + 0.008), 0.0055, 0.002, mt["lamp"], 'X', 24)
    cyl("LampBezel", (0.1302, 0, hz + 0.008), 0.0068, 0.0016, mt["brass"], 'X', 24)
    xk.lathe("Whistle", [(0.0025, BZ + BR - 0.001), (0.0018, BZ + BR + 0.006), (0.0032, BZ + BR + 0.008),
                         (0.0032, BZ + BR + 0.018), (0.0022, BZ + BR + 0.020), (0, BZ + BR + 0.0205)], mt["brass"], segments=20).location.x = -0.040
    # handrails along boiler with stanchions
    for s in (-1, 1):
        ry = s * (BR + 0.0045)
        rz = BZ + 0.012
        xk.tube("Handrail", [(0.088, ry, rz), (0.020, ry, rz), (-0.044, ry, rz)], 0.0009, mt["brass"], res=2, bevel_res=2)
        for xs in (0.080, 0.035, -0.010, -0.040):
            cyl("Stanchion", (xs, s * (BR + 0.002), rz), 0.0007, 0.006, mt["brass"], 'Y', 8)

    # cylinders + steam chests (outside), slide bars, crossheads, rods
    CZ = AZ + 0.006
    CY = 0.041
    for s in (-1, 1):
        o = lathe_x("Cylinder", [(0, 0.082), (0.0125, 0.082), (0.0135, 0.084), (0.0135, 0.086), (0.0125, 0.087), (0.0125, 0.113),
                                 (0.0135, 0.114), (0.0135, 0.116), (0.0125, 0.118), (0, 0.118)], mt["red"], seg=40)
        o.location = (0, s * CY, CZ); apply_tf(o)
        box("SteamChest", (0.100, s * (CY - 0.002), CZ + 0.017), (0.030, 0.016, 0.012), mt["red"], 0.0012)
        box("SteamPipe", (0.098, s * 0.034, (CZ + 0.017 + BZ) / 2 + 0.004), (0.008, 0.007, BZ - CZ - 0.004), mt["green"], 0.0015)
        cyl("CylCover", (0.1185, s * CY, CZ), 0.0105, 0.002, mt["brass"], 'X', 32)
        # slide bar above crosshead
        box("SlideBar", (0.066, s * CY, CZ + 0.006), (0.034, 0.003, 0.0025), mt["steel"], 0.0003)
        # rods: crank pin on rear & front drivers (same phase on one side)
        pr = crank_world(AX[1], AZ, ang[s], CR, -s)
        pf = crank_world(AX[0], AZ, ang[s], CR, -s)
        ycr = s * (WY + WW / 2 + 0.0055)
        bar("CouplingRod", pr, pf, 0.0045, 0.0022, ycr, mt["steel"], boss=0.0042)
        L = 0.088
        chx = pr[0] + math.sqrt(L * L - (CZ - pr[1]) ** 2)
        ymr = ycr + s * 0.0032
        bar("MainRod", pr, (chx, CZ), 0.0052, 0.0022, ymr, mt["steel"], boss=0.0045)
        box("Crosshead", (chx + 0.002, s * CY, CZ + 0.001), (0.012, 0.007, 0.010), mt["steel"], 0.0006)
        cyl("PistonRod", ((chx + 0.082) / 2 + 0.003, s * CY, CZ), 0.0016, 0.082 - chx, mt["steel"], 'X', 12)
        for p in (pr, pf):
            cyl("CrankPin", (p[0], ycr + s * 0.004, p[1]), 0.0018, 0.009, mt["steel"], 'Y', 12)

    # cab
    cx0, cx1 = -0.092, -0.046
    cz0, cz1 = FP + 0.003, FP + 0.086
    cw = 0.0455
    box("CabFront", ((cx1 - 0.0015), 0, (cz0 + cz1) / 2), (0.003, 2 * cw, cz1 - cz0), mt["red"], 0.0005)
    for s in (-1, 1):
        wy = s * (cw - 0.0015)
        wx0, wx1, wz0, wz1 = -0.083, -0.058, cz0 + 0.046, cz1 - 0.012
        box("CabSideLow", ((cx0 + cx1) / 2, wy, (cz0 + wz0) / 2), (cx1 - cx0, 0.003, wz0 - cz0), mt["red"], 0.0005)
        box("CabSideTop", ((cx0 + cx1) / 2, wy, (wz1 + cz1) / 2), (cx1 - cx0, 0.003, cz1 - wz1), mt["red"], 0.0005)
        box("CabPostR", ((cx0 + wx0) / 2, wy, (wz0 + wz1) / 2), (wx0 - cx0, 0.003, wz1 - wz0), mt["red"], 0.0005)
        box("CabPostF", ((wx1 + cx1) / 2, wy, (wz0 + wz1) / 2), (cx1 - wx1, 0.003, wz1 - wz0), mt["red"], 0.0005)
        # brass window frame + cab-side green panel lining
        for (a, b_, c_, d_) in (((wx0 + wx1) / 2, wz1, wx1 - wx0 + 0.003, 0.0015), ((wx0 + wx1) / 2, wz0, wx1 - wx0 + 0.003, 0.0015)):
            box("WinFrame", (a, wy + s * 0.0017, b_), (c_, 0.001, d_), mt["brass"], 0)
        for xw in (wx0, wx1):
            box("WinFrame", (xw, wy + s * 0.0017, (wz0 + wz1) / 2), (0.0015, 0.001, wz1 - wz0), mt["brass"], 0)
        box("CabPanel", ((cx0 + cx1) / 2, wy + s * 0.0017, cz0 + 0.022), (cx1 - cx0 - 0.010, 0.001, 0.030), mt["green"], 0.0003)
        # grab handle at cab rear
        xk.tube("CabGrab", [(cx0 + 0.003, s * (cw + 0.003), cz0 + 0.010), (cx0 + 0.001, s * (cw + 0.004), cz0 + 0.030),
                            (cx0 + 0.003, s * (cw + 0.003), cz0 + 0.050)], 0.0008, mt["brass"], res=4, bevel_res=2)
        # spectacle windows
        cyl("Spectacle", (cx1 + 0.0002, s * 0.024, BZ + BR + 0.012), 0.0075, 0.0012, mt["glass"], 'X', 24)
        xk.prim("torus", "SpecRim", mt["brass"], loc=(cx1 + 0.0008, s * 0.024, BZ + BR + 0.012), rot=(0, math.pi / 2, 0),
                major_radius=0.0080, minor_radius=0.0010, major_segments=24, minor_segments=6)
    box("CabFloor", ((cx0 + cx1) / 2, 0, cz0 + 0.001), (cx1 - cx0, 2 * cw, 0.002), mt["black"], 0)
    # backhead (firebox door) inside cab
    cyl("Backhead", (cx1 - 0.0035, 0, BZ), BR * 0.95, 0.004, mt["black"], 'X', 40)
    box("FireDoor", (cx1 - 0.006, 0, BZ - 0.010), (0.002, 0.016, 0.012), mt["brass"], 0.0004)
    for k, gy in enumerate((-0.010, 0.010)):
        cyl("Gauge", (cx1 - 0.0055, gy, BZ + 0.016), 0.004, 0.002, mt["brass"], 'X', 16)
    # curved roof with overhang
    bm = bmesh.new()
    ns = 20; rw = cw + 0.006; sag = 0.009
    rows = []
    for x in (cx0 - 0.008, cx1 + 0.005):
        row = []
        for i in range(ns + 1):
            y = -rw + 2 * rw * i / ns
            z = cz1 + sag * (1 - (y / rw) ** 2)
            row.append((bm.verts.new((x, y, z)), bm.verts.new((x, y, z + 0.0022))))
        rows.append(row)
    a, b = rows
    for i in range(ns):
        bm.faces.new((a[i][1], a[i + 1][1], b[i + 1][1], b[i][1]))
        bm.faces.new((b[i][0], b[i + 1][0], a[i + 1][0], a[i][0]))
        bm.faces.new((a[i][0], a[i + 1][0], a[i + 1][1], a[i][1]))
        bm.faces.new((b[i][1], b[i + 1][1], b[i + 1][0], b[i][0]))
    bm.faces.new((a[0][0], a[0][1], b[0][1], b[0][0])); bm.faces.new((b[ns][0], b[ns][1], a[ns][1], a[ns][0]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    xk.from_bmesh("CabRoof", bm, mt["black"], smooth=True)
    # roof edge rain strips
    for s in (-1, 1):
        y = s * (rw - 0.004)
        box("RainStrip", ((cx0 + cx1) / 2 - 0.0015, y, cz1 + sag * (1 - (y / rw) ** 2) + 0.0028), (cx1 - cx0 + 0.010, 0.0012, 0.0012), mt["black"], 0)

    # drawbar to tender
    box("Drawbar", (-0.101, 0, FP - 0.010), (0.022, 0.008, 0.004), mt["black"])

    # ======================= TENDER
    TX = -0.168
    TL = 0.118
    TR = 0.0165
    TAZ = rail_top + TR
    for s in (-1, 1):
        for dx in (0.032, -0.032):
            wheel("TenderWheel", TR, 0.0065, 8, 0, 0, (mt["steel"], mt["red"]), s, TX + dx, s * WY, TAZ)
    for dx in (0.032, -0.032):
        cyl("TenderAxle", (TX + dx, 0, TAZ), 0.003, 2 * WY, mt["steel"], 'Y', 12)
    # outside frames with axleboxes + leaf springs
    for s in (-1, 1):
        fy = s * (WY + 0.0085)
        box("TenderFrame", (TX, fy, TAZ + 0.010), (TL - 0.010, 0.003, 0.014), mt["black"])
        for dx in (0.032, -0.032):
            box("Axlebox", (TX + dx, fy + s * 0.002, TAZ), (0.010, 0.005, 0.011), mt["black"], 0.0008)
            for k in range(4):
                box("SpringLeaf", (TX + dx, fy + s * 0.0025, TAZ + 0.0065 + k * 0.0012), (0.030 - k * 0.006, 0.004, 0.0011), mt["steel"], 0.0002)
            cyl("AxleCap", (TX + dx, fy + s * 0.005, TAZ), 0.0025, 0.002, mt["brass"], 'Y', 12)
    TF = TAZ + 0.018
    box("TenderDeck", (TX, 0, TF + 0.0015), (TL + 0.004, 0.092, 0.003), mt["black"])
    box("TenderBeamR", (TX - TL / 2, 0, TF - 0.004), (0.008, 0.094, 0.012), mt["red"])
    box("TenderBeamF", (TX + TL / 2, 0, TF - 0.004), (0.008, 0.094, 0.012), mt["red"])
    tz0 = TF + 0.003; tz1 = tz0 + 0.050
    tb = box("TenderTank", (TX - 0.002, 0, (tz0 + tz1) / 2), (TL - 0.006, 0.086, tz1 - tz0), mt["green"], 0.002)
    for s in (-1, 1):
        # red lining panel and brass beading
        box("TankPanel", (TX - 0.002, s * 0.0432, (tz0 + tz1) / 2), (TL - 0.024, 0.0008, tz1 - tz0 - 0.016), mt["red"], 0.0003)
        box("TankPanelIn", (TX - 0.002, s * 0.0436, (tz0 + tz1) / 2), (TL - 0.030, 0.0008, tz1 - tz0 - 0.022), mt["green"], 0.0003)
        # coal flare
        fl = box("CoalFlare", (TX + 0.012, s * 0.0455, tz1 + 0.006), (TL - 0.030, 0.002, 0.012), mt["green"], 0.0004)
        fl.rotation_euler = (s * math.radians(14), 0, 0); fl.location = (0, s * 0.0, 0)
    box("CoalBoardF", (TX + TL / 2 - 0.004, 0, tz1 + 0.003), (0.003, 0.086, 0.006), mt["green"], 0.0004)
    box("CoalBoardR", (TX - 0.018, 0, tz1 + 0.006), (0.003, 0.090, 0.012), mt["green"], 0.0004)
    box("TopBead", (TX - 0.002, 0, tz1 + 0.0005), (TL - 0.004, 0.088, 0.0015), mt["brass"], 0.0003)
    # coal load: heaped, lumpy surface
    random.seed(4)
    bm = bmesh.new()
    nx_, ny_ = 26, 20
    cxa, cxb = TX - 0.017, TX + TL / 2 - 0.006
    grid = []
    for i in range(nx_ + 1):
        row = []
        for j in range(ny_ + 1):
            u, v = i / nx_, j / ny_
            x = cxa + (cxb - cxa) * u; y = -0.042 + 0.084 * v
            heap = 0.016 * math.sin(math.pi * u) ** 0.7 * math.sin(math.pi * v) ** 0.7
            z = tz1 + 0.001 + heap + random.uniform(0, 0.003) * (0.3 + heap / 0.016)
            row.append(bm.verts.new((x, y, z)))
        grid.append(row)
    for i in range(nx_):
        for j in range(ny_):
            bm.faces.new((grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    coal = xk.from_bmesh("Coal", bm, mt["coal"], smooth=False)
    for f in coal.data.polygons:
        if f.normal.z < 0: f.flip() if hasattr(f, "flip") else None
    # lumps
    for k in range(40):
        u, v = random.uniform(0.15, 0.85), random.uniform(0.15, 0.85)
        x = cxa + (cxb - cxa) * u; y = -0.042 + 0.084 * v
        z = tz1 + 0.002 + 0.016 * math.sin(math.pi * u) ** 0.7 * math.sin(math.pi * v) ** 0.7
        l = xk.prim("ico_sphere", "CoalLump", mt["coal"], loc=(x, y, z), subdivisions=1, radius=random.uniform(0.002, 0.0035))
        l.rotation_euler = (random.random() * 3, random.random() * 3, random.random() * 3)
        for p in l.data.polygons: p.use_smooth = False
    # water filler hatch on tank rear top
    cyl("WaterHatch", (TX - 0.040, 0, tz1 + 0.003), 0.011, 0.006, mt["black"], 'Z', 32)
    cyl("HatchLid", (TX - 0.040, 0, tz1 + 0.0065), 0.0095, 0.002, mt["brass"], 'Z', 32)
    # rear ladder rungs + buffer
    for k in range(4):
        cyl("LadderRung", (TX - TL / 2 + 0.002, 0, tz0 + 0.008 + k * 0.011), 0.0008, 0.016, mt["brass"], 'Y', 8)
    for s in (-1, 1):
        box("LadderRail", (TX - TL / 2 + 0.002, s * 0.0085, (tz0 + tz1) / 2 - 0.004), (0.002, 0.0015, tz1 - tz0 - 0.006), mt["brass"], 0)
    box("RearCoupler", (TX - TL / 2 - 0.010, 0, TF - 0.006), (0.014, 0.008, 0.006), mt["black"])

    # centre everything on X/Y and rest on Z=0
    bpy.context.view_layer.update()
    xs = [(o.matrix_world @ v.co).x for o in bpy.context.scene.objects if o.type == 'MESH' for v in o.data.vertices]
    cx = (min(xs) + max(xs)) / 2
    for o in bpy.context.scene.objects:
        if o.parent is None: o.location.x -= cx
