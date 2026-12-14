"""Single electric window candle: turned brass-finish weighted base with felt pad, ivory plastic
candle sleeve with moulded wax drips, clear C7 flame-tip bulb on an E12 base, white SPT-1 cord
with inline rocker switch and polarised plug."""
import math, random
import bpy
import xk
from mathutils import Vector

META = dict(name="Electric Window Candle", category="Candles & Lights",
            real_size="~238 mm tall: base 85 mm dia x 45 mm, sleeve 23 mm dia, C7 flame bulb 21 mm dia x 50 mm; ~0.3 m of cord shown",
            description="A classic single electric window candle - weighted turned base in polished brass finish with a felt "
                        "pad, ivory candle sleeve with soft moulded wax drips running from the rim, a glowing clear C7 "
                        "flame-tip bulb in its E12 socket, and white cord leaving through a strain-relief grommet to an "
                        "inline on/off switch and polarised plug.",
            reference="Typical 9-inch single electric window candle (brass-finish base ~3.25 in, 7/8 in drip sleeve, "
                      "4 W C7 clear flame-tip candelabra bulb, white SPT-1 cord with feed-through switch)")

def build():
    rng = random.Random(5)
    brass = xk.mat("Polished brass", (0.88, 0.68, 0.34), rough=0.18, metal=1.0)
    felt = xk.mat("Green felt", (0.03, 0.12, 0.05), rough=0.95, sheen=0.6)
    ivory = xk.mat("Candle sleeve", (0.80, 0.70, 0.52), rough=0.45, sss=0.15)
    white = xk.mat("White PVC cord", (0.85, 0.85, 0.83), rough=0.4)
    glass = xk.mat("Bulb glass", (1.0, 0.85, 0.6), rough=0.05, trans=0.7, emit=(1.0, 0.62, 0.28), emit_strength=2.5)
    fil = xk.mat("Filament", (1, 0.8, 0.5), emit=(1.0, 0.75, 0.45), emit_strength=25)
    nickel = xk.mat("Socket brass", (0.8, 0.7, 0.5), rough=0.35, metal=1.0)
    # felt pad
    xk.lathe("FeltPad", [(0, 0), (0.0405, 0), (0.0408, 0.0012), (0, 0.0012)], felt, segments=96)
    # turned base: foot, cove, bead, bell, waist, cup
    base = [(0, 0.0013), (0.0420, 0.0013), (0.0425, 0.0030), (0.0420, 0.0058), (0.0395, 0.0075), (0.0330, 0.0105),
            (0.0290, 0.0150), (0.0300, 0.0175), (0.0290, 0.0198), (0.0240, 0.0215), (0.0175, 0.0255), (0.0140, 0.0310),
            (0.0128, 0.0360), (0.0136, 0.0385), (0.0160, 0.0400), (0.0164, 0.0425), (0.0158, 0.0450), (0.0124, 0.0450),
            (0.0124, 0.0400), (0, 0.0400)]
    xk.lathe("BrassBase", base, brass, segments=96)
    # sleeve: 23 mm tube from inside the cup to the rim, with a slightly irregular hand-poured top edge
    z0, z1, R = 0.0405, 0.1820, 0.0115
    sl = [(0, z0), (R, z0), (R, z1 - 0.003), (R * 0.99, z1), (R * 0.80, z1 + 0.0006), (0.0072, z1 - 0.002), (0, z1 - 0.002)]
    sleeve = xk.lathe("Sleeve", sl, ivory, segments=72)
    for v in sleeve.data.vertices:
        if v.co.z > z1 - 0.004:
            a = math.atan2(v.co.y, v.co.x)
            v.co.z += 0.0012 * math.sin(a * 3 + 0.5) + 0.0006 * math.sin(a * 7)
    # moulded wax drips: tapered beads from the rim down the side, pooled at the end
    for k in range(7):
        a = 2 * math.pi * k / 7 + rng.uniform(-0.3, 0.3)
        L = rng.uniform(0.012, 0.045)
        w = rng.uniform(0.0016, 0.0024)
        pts = []
        for j in range(8):
            t = j / 7
            aa = a + 0.05 * math.sin(t * 3 + k)
            rr = R + w * 0.35
            pts.append((rr * math.cos(aa), rr * math.sin(aa), z1 - 0.0008 - L * t))
        d = xk.tube(f"Drip{k}", pts, w, ivory, res=6, bevel_res=3)
        # taper towards the rim, swell at the tip like a real run of wax
        for v in d.data.vertices:
            t = min(1, max(0, (z1 - v.co.z) / L))
            s = 0.55 + 0.45 * t + 0.25 * max(0, t - 0.85) / 0.15
            cx, cy = (R + w * 0.35) * math.cos(a), (R + w * 0.35) * math.sin(a)
            v.co.x = cx + (v.co.x - cx) * s; v.co.y = cy + (v.co.y - cy) * s
        xk.prim("uv_sphere", f"DripEnd{k}", ivory, loc=(pts[-1][0], pts[-1][1], pts[-1][2]), radius=w * 1.15,
                segments=16, ring_count=10, scale=(1, 1, 1.25))
    # E12 socket shell visible at the sleeve top, screw base, glass flame-tip envelope
    xk.lathe("SocketRim", [(0.0073, z1 - 0.004), (0.0078, z1 - 0.004), (0.0078, z1 + 0.0015), (0.0068, z1 + 0.0015), (0.0068, z1 - 0.004)],
             nickel, segments=40, cap=False)
    th = [(0, z1 - 0.002)]
    for k in range(5):
        zz = z1 - 0.002 + k * 0.0018
        th += [(0.0058, zz), (0.0063, zz + 0.0009)]
    th += [(0.0060, z1 + 0.008), (0.0055, z1 + 0.0095), (0, z1 + 0.0095)]
    xk.lathe("BulbBase", th, nickel, segments=32)
    zb = z1 + 0.009
    prof = [(0, zb), (0.0050, zb), (0.0058, zb + 0.004)]
    for k in range(1, 25):   # flame tip: teardrop swelling to 21 mm, drawn to a point
        t = 0.04 + 0.96 * k / 24
        r = 0.0105 / 0.370 * t ** 0.5 * (1 - t) ** 1.1
        prof.append((max(r, 0.0005), zb + 0.004 + 0.043 * (k / 24)))
    prof.append((0, zb + 0.0475))
    bulb = xk.lathe("FlameBulb", prof, glass, segments=40)
    xk.tube("Filament", [(-0.0018, 0, zb + 0.012), (-0.002, 0, zb + 0.017), (0, 0, zb + 0.0185), (0.002, 0, zb + 0.017), (0.0018, 0, zb + 0.012)],
            0.00045, fil, res=6, bevel_res=2)
    xk.tube("Lead", [(-0.0018, 0, zb + 0.002), (-0.0018, 0, zb + 0.012)], 0.0002, nickel, res=2, bevel_res=1)
    xk.tube("Lead2", [(0.0018, 0, zb + 0.002), (0.0018, 0, zb + 0.012)], 0.0002, nickel, res=2, bevel_res=1)
    # cord: strain-relief grommet in the foot, SPT-1 cord across the table, inline switch, plug
    xk.prim("cylinder", "Grommet", xk.mat("Grommet", (0.8, 0.8, 0.78), rough=0.5), loc=(0.0418, 0, 0.0045),
            rot=(0, math.radians(90), 0), radius=0.0032, depth=0.006, vertices=20)
    CR = 0.0021
    cord = [(0.044, 0, 0.0045), (0.054, 0.002, 0.0028), (0.075, 0.012, CR), (0.110, 0.030, CR), (0.150, 0.035, CR), (0.180, 0.030, CR)]
    c = xk.tube("Cord1", cord, CR, white, res=10, bevel_res=3); c.scale = (1, 1, 1)
    sw = xk.prim("cube", "InlineSwitch", white, loc=(0.198, 0.028, 0.0065), rot=(0, 0, -0.1), scale=(0.019, 0.0085, 0.0065))
    xk.bevel(sw, 0.003, 3)
    xk.prim("cube", "Rocker", xk.mat("Rocker", (0.75, 0.74, 0.72), rough=0.35), loc=(0.198, 0.028, 0.0132), rot=(0.0, 0.12, -0.1),
            scale=(0.006, 0.0042, 0.0012))
    cord2 = [(0.216, 0.026, CR), (0.245, 0.018, CR), (0.275, 0.000, CR), (0.300, -0.020, CR), (0.318, -0.030, CR)]
    xk.tube("Cord2", cord2, CR, white, res=10, bevel_res=3)
    pl = xk.prim("cube", "Plug", white, loc=(0.334, -0.039, 0.0075), rot=(0, 0, -0.52), scale=(0.016, 0.011, 0.0075))
    xk.bevel(pl, 0.0028, 3)
    d = Vector((math.cos(-0.52), math.sin(-0.52), 0)); n = Vector((-d.y, d.x, 0))
    for k, (off, w) in enumerate([(-0.00635, 0.0063), (0.00635, 0.0079)]):
        p = Vector((0.334, -0.039, 0.0075)) + d * 0.0239 + n * off
        xk.prim("cube", f"Blade{k}", brass, loc=tuple(p), rot=(0, 0, -0.52), scale=(0.0079, 0.0004, w / 2))
