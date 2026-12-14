"""Figural mould-blown glass Santa ornament (generic Father Christmas), Lauscha style.
Reference: traditional Lauscha / Old-World figural Santas (Manufactum, Inge-Glas, Christopher-Radko-style
5-6 in figurals): a thin, silvered glass bubble blown into a two-part mould (faint seam on both sides),
hand-lacquered: red coat and hood with white fur trim and front placket, black belt with gold buckle,
flesh face, glitter-white moulded beard, holding a small moulded fir tree; hood tip drawn into a glass
neck that carries a crimped metal cap and wire hanger.  Overall ~5 in (127 mm)."""
import math, bmesh
from mathutils import Vector
import xk

META = dict(name="Blown-Glass Santa Ornament", category="Tree Ornaments",
            real_size="127 mm tall incl. cap and hanger (5 in), 46 mm wide across the arms, 45 mm deep incl. held tree",
            description="Mould-blown, silvered glass Father Christmas figural, hand-painted in lacquer: red hooded coat "
                        "with white fur hem, placket and hood band, black belt with gold buckle, moulded glitter beard, "
                        "holding a little green fir tree; crimped metal cap and wire loop on the hood tip.",
            reference="Lauscha / Old-World Christmas mould-blown figural Santa ornaments (approx. 5 in / 127 mm)")

OVAL = 0.82   # mould halves give a slightly flattened (front/back) cross-section

def lump_sphere(name, m, loc, scl, seg=24, rings=16, wobble=None):
    bpy_o = xk.prim("uv_sphere", name, m, loc=loc, segments=seg, ring_count=rings)
    for v in bpy_o.data.vertices:
        if wobble: wobble(v)
    bpy_o.scale = scl
    return bpy_o

def build():
    red = xk.mat("Lacquer red", (0.62, 0.03, 0.03), rough=0.22, metal=0.35, coat=1.0)
    fur = xk.mat("Glitter white", (0.92, 0.92, 0.9), rough=0.45, metal=0.15, coat=0.6)
    flesh = xk.mat("Face paint", (0.93, 0.66, 0.55), rough=0.3, metal=0.1, coat=0.8)
    blush = xk.mat("Nose paint", (0.9, 0.42, 0.38), rough=0.3, metal=0.1, coat=0.8)
    black = xk.mat("Black lacquer", (0.02, 0.02, 0.02), rough=0.2, metal=0.2, coat=1.0)
    gold = xk.mat("Gold paint", (0.95, 0.72, 0.3), rough=0.25, metal=0.9)
    green = xk.mat("Lacquer green", (0.03, 0.25, 0.08), rough=0.25, metal=0.35, coat=1.0)
    brass = xk.mat("Cap metal", (0.82, 0.68, 0.4), rough=0.3, metal=1.0)

    prof = [(0, 0.0), (0.012, 0.0), (0.0175, 0.0006), (0.0198, 0.0022), (0.0206, 0.0045), (0.0201, 0.0066),
            (0.0191, 0.0080), (0.0190, 0.020), (0.0187, 0.035), (0.0190, 0.0378), (0.0195, 0.0392), (0.0195, 0.0428),
            (0.0189, 0.0443), (0.0184, 0.048), (0.0175, 0.056), (0.0160, 0.0625), (0.0137, 0.0675), (0.0128, 0.0710),
            (0.0134, 0.0760), (0.0138, 0.0820), (0.0135, 0.0880), (0.0141, 0.0900), (0.0146, 0.0930), (0.0141, 0.0960),
            (0.0126, 0.0975), (0.0103, 0.1010), (0.0078, 0.1050), (0.0058, 0.1090), (0.0044, 0.1120), (0.0040, 0.1150),
            (0.0, 0.1150)]
    body = xk.lathe("GlassBody", prof, None, segments=72)
    me = body.data
    for v in me.vertices:
        a = math.atan2(v.co.y, v.co.x)
        r = math.hypot(v.co.x, v.co.y)
        # mould seam ridge on both sides (x axis)
        if r > 0.003 and (abs(math.sin(a)) < 0.05):
            v.co.x *= 1.0 + 0.0003 / max(r, 1e-4)
        # raised fur placket down the coat front
        front = abs(a + math.pi / 2) < 0.2
        if front and 0.007 < v.co.z < 0.067 and not (0.0378 < v.co.z < 0.0443):
            v.co.y -= 0.0006
        v.co.y *= OVAL
    mats = [red, fur, flesh, black]
    for m in mats: me.materials.append(m)
    for p in me.polygons:
        c = p.center
        a = math.atan2(c.y / OVAL, c.x)
        da = abs(a + math.pi / 2)
        z = c.z
        idx = 0
        if z < 0.0072 or 0.0898 < z < 0.0965: idx = 1
        elif 0.0378 < z < 0.0443: idx = 3
        elif 0.071 < z < 0.0898 and da < 1.0: idx = 2
        elif z < 0.067 and da < 0.17: idx = 1
        p.material_index = idx

    # belt buckle
    b = xk.prim("cube", "Buckle", gold, loc=(0, -0.0195 * OVAL - 0.0005, 0.0410), scale=(0.0042, 0.0009, 0.0036))
    xk.bevel(b, 0.0004, 2)
    # beard: moulded locks
    def locks(v):
        x, y, z = v.co
        k = 1.0 + 0.07 * math.sin(x * 9.0) * math.cos(z * 4.0) + 0.05 * math.sin(math.atan2(z, x) * 7)
        v.co *= k
    beard = lump_sphere("Beard", fur, (0, -0.0085, 0.0715), (0.0118, 0.0068, 0.0145), seg=40, rings=24, wobble=locks)
    beard.rotation_euler = (math.radians(-12), 0, 0)
    for s in (1, -1):
        mu = lump_sphere("Moustache", fur, (s * 0.0042, -0.0125, 0.0800), (0.0048, 0.0022, 0.0018))
        mu.rotation_euler = (0, s * math.radians(18), 0)
        brow = lump_sphere("Brow", fur, (s * 0.0040, -0.0108, 0.0878), (0.0028, 0.0012, 0.0010))
        brow.rotation_euler = (0, -s * math.radians(12), 0)
        xk.prim("uv_sphere", "Eye", black, loc=(s * 0.0039, -0.0113, 0.0856), radius=0.00085, segments=12, ring_count=8)
    xk.prim("uv_sphere", "Nose", blush, loc=(0, -0.0128, 0.0830), radius=0.0021, segments=16, ring_count=10)

    # arms: red sleeves, white cuffs, black mittens holding a small fir tree
    for s in (1, -1):
        pts = [(s * 0.0150, -0.0010, 0.0625), (s * 0.0185, -0.0060, 0.0560), (s * 0.0175, -0.0120, 0.0490), (s * 0.0105, -0.0175, 0.0458)]
        arm = xk.tube("Sleeve", pts, 0.0040, red, res=8, bevel_res=4)
        cuff = xk.prim("torus", "Cuff", fur, loc=(s * 0.0102, -0.0178, 0.0456), major_radius=0.0037, minor_radius=0.0011,
                       major_segments=24, minor_segments=8)
        cuff.rotation_euler = (math.radians(90), 0, s * math.radians(-60))
        mit = lump_sphere("Mitten", black, (s * 0.0072, -0.0212, 0.0440), (0.0032, 0.0030, 0.0036))
    # small moulded fir tree (tiers) held in front of the belly
    tp = [(0, 0.0)]
    z = 0.0; rr = 0.0078
    for i in range(4):
        tp += [(rr, z + 0.0008), (rr * 0.55, z + 0.0058)]
        z += 0.0058; rr *= 0.8
    tp += [(0, z + 0.0035)]
    tree = xk.lathe("Tree", [(r, zz + 0.0215) for r, zz in tp], green, segments=40)
    tree.location = (0, -0.0225, 0)
    tree.scale = (1, 0.75, 1)
    xk.prim("uv_sphere", "TreeStar", gold, loc=(0, -0.0225, 0.0215 + z + 0.0040), radius=0.0016, segments=12, ring_count=8)
    for (dx, dz, m) in [(-0.0036, 0.027, gold), (0.0030, 0.033, red), (-0.0018, 0.039, gold), (0.0026, 0.025, red), (0.0, 0.045, red)]:
        xk.prim("uv_sphere", "Bauble", m, loc=(dx, -0.0225 - 0.0050 * 0.75, dz), radius=0.0009, segments=10, ring_count=6)

    # crimped metal cap + wire hanger on the glass neck
    z0 = 0.1125
    cap = xk.lathe("Cap", [(0.0055, z0), (0.0054, z0 + 0.0045), (0.0047, z0 + 0.0068), (0.0020, z0 + 0.0078), (0, z0 + 0.0078)], brass, segments=80)
    for v in cap.data.vertices:
        a = math.atan2(v.co.y, v.co.x); r = math.hypot(v.co.x, v.co.y)
        if r > 0.003:
            k = 1 + 0.07 * max(0, math.cos(a * 12)) * (1 - (v.co.z - z0) / 0.0078)
            v.co.x *= k; v.co.y *= k
    zt = z0 + 0.0078
    xk.tube("Hanger", [(-0.0022, 0, zt - 0.001), (-0.0026, 0, zt + 0.003), (0, 0, zt + 0.0062), (0.0026, 0, zt + 0.003),
                       (0.0022, 0, zt - 0.001)], 0.0005, brass)
