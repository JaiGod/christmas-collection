"""Pint regular-mouth mason jar packed with a 2 m warm-white copper-wire LED fairy string,
two-piece canning lid (flat lid + ribbed screw band) and a 2xAA battery box on top."""
import math, random
import numpy as np
import bpy
import xk
from mathutils import Vector

META = dict(name="Fairy Lights Jar", category="Candles & Lights",
            real_size="Jar 76 mm dia x 133 mm (pint, regular mouth 70 mm band); 2 m copper-wire string, 20 LEDs at 100 mm; battery box 58 x 32 x 16 mm; ~150 mm overall",
            description="A clear pint canning jar filled with loose coils of fine copper-wire fairy lights - twenty warm-white "
                        "micro-LED beads glowing through the glass - closed with a flat lid and ribbed metal screw band, "
                        "with the black 2xAA battery box and slide switch sitting on top.",
            reference="Standard 16 oz regular-mouth mason (canning) jar, 2-piece 70 mm lid/band; typical 2 m / 20-LED "
                      "copper wire 'fairy' or 'micro' string with 0.5 mm enamelled copper wire and a 2xAA battery box")

def catmull(P, n_per):
    P = np.asarray(P); out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for t in np.linspace(0, 1, n_per, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    return np.array(out)

def build():
    rng = random.Random(11)
    glass = xk.mat("Jar glass", (0.88, 0.97, 0.95), rough=0.02, trans=1.0, ior=1.5)
    tin = xk.mat("Band tinplate", (0.78, 0.78, 0.76), rough=0.28, metal=1.0)
    lidm = xk.mat("Lid tinplate", (0.82, 0.80, 0.74), rough=0.22, metal=1.0)
    black = xk.mat("Battery box ABS", (0.012, 0.012, 0.014), rough=0.45)
    copper = xk.mat("Copper wire", (0.93, 0.55, 0.36), rough=0.25, metal=1.0)
    led = xk.mat("LED warm", (1.0, 0.75, 0.4), rough=0.1, trans=0.3, emit=(1.0, 0.62, 0.28), emit_strength=18)
    # --- jar: one closed lathe (outer up, inner down), 2.6 mm wall, 5 mm base
    outer = [(0, 0.0012), (0.030, 0.0), (0.0355, 0.0012), (0.0378, 0.0045), (0.0380, 0.010), (0.0380, 0.094),
             (0.0372, 0.103), (0.0350, 0.111), (0.0332, 0.116), (0.0328, 0.119), (0.0330, 0.121), (0.0330, 0.1312),
             (0.0322, 0.1325)]
    inner = [(0.0300, 0.1325), (0.0302, 0.1300), (0.0302, 0.1200), (0.0304, 0.1165), (0.0322, 0.111),
             (0.0346, 0.103), (0.0354, 0.094), (0.0354, 0.010), (0.0335, 0.0062), (0.028, 0.0050), (0, 0.0055)]
    xk.lathe("Jar", outer + inner, glass, segments=96, cap=False)
    # finish threads on the neck (visible through the glass below the band)
    hel = []
    for k in range(70):
        t = k / 69
        a = t * 2 * math.pi * 1.6
        hel.append((0.0336 * math.cos(a), 0.0336 * math.sin(a), 0.1215 + 0.0075 * t))
    xk.tube("NeckThread", hel, 0.0008, glass, res=4, bevel_res=2)
    # --- flat lid (0.6 mm) with sealing-compound ring and recessed centre
    xk.lathe("Lid", [(0, 0.1330), (0.0300, 0.1330), (0.0312, 0.1334), (0.0335, 0.1334), (0.0340, 0.1340),
                     (0.0335, 0.1342), (0.0300, 0.1342), (0.0280, 0.1346), (0.0255, 0.1340), (0, 0.1340)], lidm, segments=96)
    # --- screw band: knurled skirt + inward top flange (ring), 0.5 mm metal
    band = xk.lathe("Band", [(0.0345, 0.1200), (0.0352, 0.1198), (0.0356, 0.1205), (0.0356, 0.1338), (0.0350, 0.1352),
                             (0.0300, 0.1352), (0.0296, 0.1348), (0.0300, 0.1345), (0.0346, 0.1345), (0.0349, 0.1335),
                             (0.0349, 0.1208), (0.0345, 0.1200)], tin, segments=180, cap=False)
    for v in band.data.vertices:
        r = math.hypot(v.co.x, v.co.y)
        if r > 0.0347 and 0.1206 < v.co.z < 0.1336:
            a = math.atan2(v.co.y, v.co.x)
            k = 1 + 0.012 * max(0.0, math.cos(a * 60)) ** 2
            v.co.x *= k; v.co.y *= k
    # --- 2xAA battery box on the lid, slide switch, screw, seam line
    bz = 0.1352 + 0.0003
    box = xk.prim("cube", "BatteryBox", black, loc=(0, 0, bz + 0.008), scale=(0.029, 0.016, 0.008))
    xk.bevel(box, 0.0025, 3)
    seam = xk.prim("cube", "BoxSeam", xk.mat("Seam dark", (0.002, 0.002, 0.002), rough=0.8), loc=(0, 0, bz + 0.0055),
                   scale=(0.0291, 0.0161, 0.0003))
    sw = xk.prim("cube", "SlideSwitch", black, loc=(0.017, 0, bz + 0.0168), scale=(0.004, 0.0025, 0.0012))
    xk.bevel(sw, 0.0006, 2)
    xk.prim("cube", "SwitchSlot", xk.mat("Seam dark", (0.002, 0.002, 0.002)), loc=(0.017, 0, bz + 0.01605), scale=(0.0065, 0.003, 0.0002))
    xk.prim("cylinder", "BoxScrew", xk.mat("Screw steel", (0.6, 0.6, 0.6), rough=0.3, metal=1.0),
            loc=(-0.012, 0, bz + 0.0162), radius=0.0016, depth=0.0006, vertices=16)
    # lead wire: from box end, over the band, down through a rubber grommet in the lid
    xk.tube("LeadWire", [(-0.029, 0.006, bz + 0.004), (-0.033, 0.006, bz + 0.003), (-0.0315, 0.006, 0.1349),
                         (-0.0285, 0.006, 0.1343)], 0.0006, copper, res=6, bevel_res=2)
    xk.prim("torus", "Grommet", xk.mat("Rubber", (0.02, 0.02, 0.02), rough=0.7), loc=(-0.0285, 0.006, 0.1344),
            major_radius=0.0014, minor_radius=0.0006, major_segments=16, minor_segments=6)
    # --- fairy string: loose random coils filling the jar (stays inside inner wall r 0.0354)
    ctrl = [(-0.0285, 0.006, 0.1330), (-0.0285, 0.006, 0.1290), (-0.024, 0.008, 0.120)]
    th = math.atan2(0.008, -0.024); z = 0.115
    while len(ctrl) < 90:
        th += rng.uniform(0.7, 1.4) * (1 if rng.random() > 0.15 else -1)
        r = rng.uniform(0.010, 0.031)
        z = min(0.112, max(0.009, z + rng.uniform(-0.022, 0.012)))
        if len(ctrl) > 78: z = max(0.009, z - 0.006)
        ctrl.append((r * math.cos(th), r * math.sin(th), z))
    ctrl.append(ctrl[-1])
    pts = catmull(ctrl, 14)
    # clamp inside the glass
    rr = np.hypot(pts[:, 0], pts[:, 1]); s = np.minimum(1, 0.0335 / np.maximum(rr, 1e-9))
    pts[:, 0] *= s; pts[:, 1] *= s; pts[:, 2] = np.clip(pts[:, 2], 0.0075, 0.1325)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); acc = np.concatenate([[0], np.cumsum(seg)])
    # resample to target length: scale count of LEDs to actual path length
    xk.tube("FairyWire", [tuple(p) for p in pts[::2]], 0.00028, copper, res=3, bevel_res=1)
    total = acc[-1]
    n = 0
    for d in np.arange(0.10, total - 0.02, 0.10):
        i = int(np.searchsorted(acc, d)); p = pts[i]
        t = pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]; t = Vector(t).normalized()
        o = xk.prim("uv_sphere", f"LED{n}", led, loc=tuple(p), radius=0.0016, segments=14, ring_count=8, scale=(1, 1, 0.7))
        o.rotation_euler = t.to_track_quat('X', 'Z').to_euler()
        n += 1
    print("fairy length", round(total, 3), "leds", n)
