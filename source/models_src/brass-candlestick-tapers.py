"""Pair of turned brass candlesticks with 10-inch red dinner tapers, wax drips and flames."""
import math
import numpy as np
import xk

META = dict(name="Brass Candlesticks with Red Tapers", category="Candles & Lights",
            real_size="Candlesticks 100 mm base x 204 mm tall; tapers 7/8 in (22 mm) x 10 in (254 mm); pair 230 mm wide, 455 mm tall",
            description="Two solid-brass candlesticks turned with a stepped ogee foot, knops, baluster stem, drip pan (bobeche) and socket cup, holding red taper candles burned to different lengths with drips running down to the pan, charred wicks and flames.",
            reference="Traditional English/colonial turned brass baluster candlesticks (~8 in tall, 4 in foot, standard 7/8 in socket) with standard 10 in dinner tapers")

SOCK_IN = 0.0116
STICK = [(0, 0.009), (0.040, 0.0035), (0.0455, 0.0), (0.0495, 0.0), (0.0505, 0.0015), (0.0505, 0.0055),
         (0.0485, 0.0075), (0.0455, 0.0085), (0.0435, 0.0105), (0.0405, 0.0155), (0.0355, 0.0215), (0.029, 0.0255),
         (0.022, 0.0278), (0.0175, 0.0295), (0.0162, 0.032), (0.0162, 0.0355), (0.0185, 0.0375), (0.0205, 0.040),
         (0.0205, 0.0425), (0.0175, 0.0455), (0.0118, 0.048), (0.0098, 0.056), (0.0102, 0.068), (0.0122, 0.083),
         (0.0148, 0.099), (0.0162, 0.112), (0.0158, 0.122), (0.0138, 0.133), (0.0108, 0.143), (0.0088, 0.151),
         (0.0088, 0.155), (0.0128, 0.1575), (0.0148, 0.161), (0.0148, 0.1635), (0.0118, 0.1665), (0.0095, 0.1695),
         (0.0105, 0.172), (0.020, 0.1745), (0.029, 0.1765), (0.0335, 0.1785), (0.0345, 0.181), (0.0338, 0.1835),
         (0.0325, 0.1835), (0.0315, 0.1815), (0.024, 0.1805), (0.0165, 0.1810), (0.0148, 0.1825), (0.0142, 0.188),
         (0.0145, 0.197), (0.0155, 0.2015), (0.0158, 0.2038), (0.0150, 0.2045), (SOCK_IN, 0.2045),
         (SOCK_IN, 0.1875), (0, 0.1875)]

def taper(name, x, Lexp, red, wick, ember, flame_m, core_m, rng):
    z0 = 0.1875
    L = Lexp
    prof = [(0, 0), (0.0102, 0), (0.0108, 0.002), (0.0110, 0.016), (0.0111, 0.020)]
    for t in np.linspace(0.1, 0.97, 10):
        prof.append((0.0111 - (0.0111 - 0.0087) * t, L * t))
    prof += [(0.0084, L - 0.0015), (0.0074, L), (0.0060, L - 0.0006), (0.0035, L - 0.0028), (0, L - 0.0032)]
    o = xk.lathe(name, prof, red, segments=48)
    ph = rng.uniform(0, 6)
    for v in o.data.vertices:
        if v.co.z > L - 0.004 and math.hypot(v.co.x, v.co.y) > 0.006:
            a = math.atan2(v.co.y, v.co.x)
            v.co.z -= 0.0022 * (0.5 + 0.5 * math.sin(a * 2 + ph))
    o.location = (x, 0, z0)
    zt = z0 + L - 0.0032
    # drips: run from the low side of the rim down the taper; one reaches the drip pan and pools
    for k, (ang, frac) in enumerate([(ph + math.pi * 1.5, rng.uniform(0.18, 0.3)), (ph + math.pi * 1.5 + 2.2, 1.0),
                                     (ph + math.pi * 1.5 - 1.7, rng.uniform(0.08, 0.14))]):
        ca, sa = math.cos(ang), math.sin(ang)
        zend = z0 + L - 0.003 - (L - 0.016) * frac
        pts = []
        n = 12
        for j in range(n + 1):
            t = j / n
            z = z0 + L - 0.003 - (z0 + L - 0.003 - zend) * t
            rr = 0.0111 - (0.0111 - 0.0087) * ((z - z0) / L) + 0.0009
            wob = 0.06 * math.sin(t * 9 + k)
            pts.append((x + math.cos(ang + wob) * rr, math.sin(ang + wob) * rr, z))
        xk.tube(f"{name}_drip{k}", pts, 0.0017 if frac < 1 else 0.0019, red, res=4, bevel_res=3)
        if frac < 1:
            px, py, pz = pts[-1]
            xk.prim("uv_sphere", f"{name}_dripend{k}", red, loc=(px, py, pz), radius=0.0023, segments=12, ring_count=8, scale=(1, 1, 1.35))
        else:
            # run-off over the socket lip and down into the pan, then a flat puddle
            px, py = x + ca * 0.0168, sa * 0.0168
            xk.tube(f"{name}_lip{k}", [pts[-1], (px, py, 0.2045), (x + ca * 0.0172, sa * 0.0172, 0.196), (x + ca * 0.0175, sa * 0.0175, 0.1835)], 0.0019, red, res=6, bevel_res=3)
            pu = xk.lathe(f"{name}_puddle", [(0, 0), (0.0068, 0), (0.0075, 0.0009), (0.006, 0.0019), (0, 0.0022)], red, segments=32)
            pu.location = (x + ca * 0.022, sa * 0.022, 0.1808); pu.scale = (1.35, 0.85, 1); pu.rotation_euler = (0, 0, ang)
    # wick + flame
    wp = [(x, 0, zt - 0.002), (x, 0, zt + 0.004), (x + 0.0006, 0, zt + 0.0075), (x + 0.0018, 0.0003, zt + 0.0095)]
    xk.tube(name + "_wick", wp, 0.0006, wick, res=6, bevel_res=2)
    xk.prim("uv_sphere", name + "_ember", ember, loc=(x + 0.0019, 0.0003, zt + 0.0098), radius=0.0008, segments=10, ring_count=6)
    fz = zt + 0.0085
    prof = [(0, 0)]
    H, R = 0.028, 0.0052
    for i in range(1, 25):
        t = i / 24
        r = R * math.sin(math.pi * 0.5 * (t / 0.32) ** 0.7) if t < 0.32 else R * (1 - (t - 0.32) / 0.68) ** 1.3
        prof.append((max(r, 0.0002), t * H))
    prof.append((0, H * 1.02))
    f = xk.lathe(name + "_flame", prof, flame_m, segments=24); f.location = (x + 0.0018, 0.0003, fz)
    c = xk.lathe(name + "_flamecore", [(0, 0.002), (0.0026, 0.005), (0.0023, 0.012), (0.0008, 0.018), (0, 0.020)], core_m, segments=16)
    c.location = (x + 0.0018, 0.0003, fz)

def build():
    rng = np.random.default_rng(11)
    brass = xk.mat("Polished brass", (0.86, 0.64, 0.33), rough=0.2, metal=1.0)
    red = xk.mat("Red taper wax", (0.36, 0.008, 0.016), rough=0.3, sss=0.12)
    wick = xk.mat("Charred wick", (0.025, 0.02, 0.018), rough=0.8)
    ember = xk.mat("Wick ember", (1, 0.3, 0.05), rough=0.5, emit=(1.0, 0.32, 0.05), emit_strength=6)
    fl = xk.mat("Flame", (1, 0.55, 0.15), rough=0.5, emit=(1.0, 0.55, 0.15), emit_strength=9, alpha=0.75)
    core = xk.mat("Flame core", (1, 0.9, 0.6), rough=0.5, emit=(1.0, 0.85, 0.55), emit_strength=18)
    for i, (x, L) in enumerate([(-0.0645, 0.254), (0.0645, 0.205)]):
        s = xk.lathe(f"Candlestick{i}", STICK, brass, segments=96)
        s.location = (x, 0, 0)
        taper(f"Taper{i}", x, L, red, wick, ember, fl, core, rng)
