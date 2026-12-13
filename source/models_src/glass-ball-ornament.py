"""Example model: classic 80 mm glass ball ornament with crimped metal cap and wire hanger.
Reference: Shiny-Brite style blown-glass bauble — 80 mm ball, ~15 mm cap with fluted skirt, spring-wire loop."""
import math, bmesh
import xk

META = dict(name="Glass Ball Ornament", category="Tree Ornaments", real_size="80 mm diameter",
            description="Blown-glass bauble with a crimped, fluted brass cap and spring-wire hanger.",
            reference="Classic Shiny-Brite / Lauscha-style glass ball ornament")

def build():
    R = 0.04
    glass = xk.mat("Glass red", (0.55, 0.02, 0.03), rough=0.08, metal=0.35, coat=1.0)
    brass = xk.mat("Cap brass", (0.85, 0.68, 0.35), rough=0.3, metal=1.0)
    # ball with short neck (lathe profile)
    prof = [(0, 0)]
    for i in range(1, 40):
        a = -math.pi / 2 + math.pi * i / 40 * 0.94
        prof.append((R * math.cos(a), R + R * math.sin(a)))
    top = prof[-1][1]
    prof += [(0.0075, top + 0.002), (0.0075, top + 0.006), (0, top + 0.006)]
    xk.lathe("Ball", prof, glass, segments=72)
    # fluted cap: lathe then radial ripple
    z0 = top - 0.001
    cap = xk.lathe("Cap", [(0.0105, z0), (0.0102, z0 + 0.006), (0.009, z0 + 0.0095), (0.004, z0 + 0.011), (0, z0 + 0.011)], brass, segments=96)
    for v in cap.data.vertices:
        a = math.atan2(v.co.y, v.co.x)
        r = math.hypot(v.co.x, v.co.y)
        if r > 0.005:
            k = 1 + 0.06 * max(0, math.cos(a * 16)) * (1 - (v.co.z - z0) / 0.011)
            v.co.x *= k; v.co.y *= k
    # wire hanger
    zt = z0 + 0.011
    pts = [(-0.003, 0, zt - 0.001), (-0.0035, 0, zt + 0.004), (0, 0, zt + 0.008), (0.0035, 0, zt + 0.004), (0.003, 0, zt - 0.001)]
    xk.tube("Hanger", pts, 0.0006, brass)
