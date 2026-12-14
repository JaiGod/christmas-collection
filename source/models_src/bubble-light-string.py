"""Vintage-style bubble light string: five lights, each a sealed glass vial of coloured fluid
(methylene chloride) with a rising bubble column, standing in a moulded plastic base that hides
a C7 candelabra bulb; spring tree clip on the side; green twisted wire between sockets."""
import math, random
import numpy as np
import bpy
import xk
from mathutils import Vector, Matrix

META = dict(name="Bubble Light String", category="Candles & Lights",
            real_size="Each light ~114 mm tall: glass vial 10 mm dia x 68 mm, plastic base 23 mm dia x 47 mm; sockets ~200 mm apart; ~1.1 m of wire",
            description="Five vintage-style bubble lights - red, green, amber, blue and pink fluid in sealed glass vials with "
                        "rising bubble columns and foam caps - standing upright in moulded ivory plastic bases with ribbed "
                        "skirts, side spring clips and green twisted two-conductor wire laid in a gentle wave.",
            reference="1940s-50s NOMA-style bubble lights: 3/8 in glass vial with ball tip, methylene-chloride fluid, "
                      "wax/salt starter crystals at the bottom, C7 E12 candelabra bulb hidden in a 7/8 in plastic base, metal tree clip")

def light(i, P, col, mats, rng):
    parts = []
    ivory = mats["base"]
    # E12 socket cup on the wire (dark green), then ivory base housing that hides the C7 bulb
    parts.append(xk.lathe(f"Socket{i}", [(0, 0), (0.0088, 0), (0.0092, 0.0012), (0.0092, 0.012), (0.0098, 0.0135), (0, 0.0135)],
                          mats["pvc"], segments=40))
    prof = [(0, 0.0128), (0.0112, 0.0128), (0.0116, 0.0145), (0.0114, 0.020), (0.0108, 0.036),
            (0.0104, 0.040), (0.0090, 0.0435), (0.0072, 0.0455), (0.0068, 0.0470), (0, 0.0470)]
    body = xk.lathe(f"Base{i}", prof, ivory, segments=48)
    parts.append(body)
    for k in range(12):   # moulded vertical ribs on the skirt
        a = 2 * math.pi * k / 12
        r = xk.prim("cube", f"Rib{i}_{k}", ivory, loc=(math.cos(a) * 0.0112, math.sin(a) * 0.0112, 0.026),
                    rot=(0, 0, a), scale=(0.0009, 0.0008, 0.0095))
        xk.bevel(r, 0.0003, 1); parts.append(r)
    # collar ring that grips the vial
    parts.append(xk.prim("torus", f"Collar{i}", ivory, loc=(0, 0, 0.0468), major_radius=0.0058, minor_radius=0.0012,
                         major_segments=32, minor_segments=8))
    # spring tree clip: plastic tab moulded to the skirt + bent steel spring jaw
    tab = xk.prim("cube", f"ClipTab{i}", ivory, loc=(0.0130, 0, 0.022), scale=(0.0028, 0.0042, 0.008))
    xk.bevel(tab, 0.0008, 2); parts.append(tab)
    jaw = [(0.0150, -0.003, 0.016), (0.0175, -0.003, 0.024), (0.0205, -0.003, 0.034), (0.0215, -0.003, 0.040),
           (0.0215, 0.003, 0.040), (0.0205, 0.003, 0.034), (0.0175, 0.003, 0.024), (0.0150, 0.003, 0.016)]
    parts.append(xk.tube(f"ClipSpring{i}", jaw, 0.00055, mats["steel"], res=8, bevel_res=2))
    # glass vial: tube with rounded bottom inside the collar and a sealed ball tip at the top
    z0, z1, R = 0.040, 0.106, 0.0050
    vp = [(0, z0 - 0.001), (R * 0.7, z0), (R, z0 + 0.003), (R, z1)]
    for k in range(1, 9):
        a = math.pi / 2 * k / 8
        vp.append((R * math.cos(a) * 0.95 + 0.00001, z1 + R * 0.9 * math.sin(a)))
    vp[-1] = (0, z1 + R * 0.9)
    # pulled-glass seal nub at the top
    vp[-1] = (0.0012, z1 + R * 0.9); vp += [(0.0009, z1 + R * 0.9 + 0.0028), (0, z1 + R * 0.9 + 0.0032)]
    parts.append(xk.lathe(f"Vial{i}", vp, mats["glass"], segments=32))
    # coloured fluid (slight glow from the bulb below)
    fz = z1 - 0.004
    fl = xk.mat(f"Fluid {col[0]}", col[1], rough=0.05, trans=0.5, emit=col[1], emit_strength=0.7)
    parts.append(xk.lathe(f"Fluid{i}", [(0, z0 + 0.0005), (R * 0.8, z0 + 0.003), (R * 0.84, fz), (0, fz)], fl, segments=28))
    # starter crystals at the bottom
    for k in range(7):
        a = rng.uniform(0, 6.28); rr = rng.uniform(0, 0.0025)
        parts.append(xk.prim("ico_sphere", f"Crystal{i}_{k}", mats["crystal"],
                             loc=(math.cos(a) * rr, math.sin(a) * rr, z0 + 0.003 + rng.uniform(0, 0.002)),
                             radius=rng.uniform(0.0007, 0.0012), subdivisions=1))
    # bubble column: small bubbles near the bottom growing as they rise, stacking into foam at the top
    bub = mats["bubble"]
    z = z0 + 0.007
    while z < fz - 0.006:
        t = (z - z0) / (fz - z0)
        r = 0.0007 + 0.0018 * t
        parts.append(xk.prim("uv_sphere", f"Bub{i}_{int(z*1e5)}", bub, loc=(rng.uniform(-0.0004, 0.0004), rng.uniform(-0.0004, 0.0004), z),
                             radius=r, segments=12, ring_count=8, scale=(1, 1, 0.85)))
        z += r * 2 + rng.uniform(0.0012, 0.004)
    for k in range(6):   # foam head
        a = rng.uniform(0, 6.28); rr = rng.uniform(0, 0.0022)
        parts.append(xk.prim("uv_sphere", f"Foam{i}_{k}", bub, loc=(math.cos(a) * rr, math.sin(a) * rr, fz - 0.003 + rng.uniform(0, 0.0025)),
                             radius=rng.uniform(0.0011, 0.0019), segments=12, ring_count=8))
    # warm bulb glow seen faintly at the vial foot
    parts.append(xk.prim("uv_sphere", f"BulbGlow{i}", xk.mat("Bulb glow", (1, 0.8, 0.5), emit=(1, 0.75, 0.45), emit_strength=3),
                         loc=(0, 0, 0.038), radius=0.0026, segments=12, ring_count=8))
    bpy.context.view_layer.update()
    M = Matrix.Translation(P)
    for o in parts:
        o.matrix_world = M @ o.matrix_world

def build():
    rng = random.Random(7)
    mats = dict(pvc=xk.mat("Green PVC", (0.010, 0.065, 0.018), rough=0.38, coat=0.2),
                base=xk.mat("Ivory plastic", (0.78, 0.70, 0.52), rough=0.35, coat=0.3),
                steel=xk.mat("Spring steel", (0.6, 0.6, 0.62), rough=0.3, metal=1.0),
                glass=xk.mat("Vial glass", (0.95, 0.97, 0.97), rough=0.03, trans=1.0, ior=1.5),
                crystal=xk.mat("Starter crystals", (0.9, 0.88, 0.8), rough=0.4, trans=0.4),
                bubble=xk.mat("Bubbles", (1.0, 0.95, 0.85), rough=0.1, trans=0.3, emit=(1, 0.95, 0.85), emit_strength=2.5))
    cols = [("red", (0.9, 0.04, 0.03)), ("green", (0.05, 0.7, 0.1)), ("amber", (0.9, 0.3, 0.01)),
            ("blue", (0.05, 0.25, 0.95)), ("pink", (0.95, 0.2, 0.45))]
    N = 1400
    xs = np.linspace(-0.52, 0.52, N)
    path = [Vector((x, 0.06 * math.sin(x * 7.0), 0)) for x in xs]
    acc = [0.0]
    for a, b in zip(path, path[1:]): acc.append(acc[-1] + (b - a).length)
    total = acc[-1]
    spots = [total / 2 + (k - 2) * 0.20 for k in range(5)]
    idx = [int(np.searchsorted(acc, s)) for s in spots]
    WR = 0.0015
    def height(s):   # wire rises into each socket's side entry
        z = WR * 2
        for sp in spots:
            d = abs(s - sp)
            if d < 0.03: z = max(z, 2 * WR + 0.004 * (0.5 + 0.5 * math.cos(math.pi * d / 0.03)))
        return z
    for strand in range(2):
        pts = []
        for i in range(0, N, 6):
            P = path[i]; s = acc[i]
            T = (path[min(i + 1, N - 1)] - path[max(i - 1, 0)]).normalized()
            Nn = Vector((0, 0, 1)).cross(T).normalized(); U = T.cross(Nn)
            th = 2 * math.pi * s / 0.02 + strand * math.pi
            off = (Nn * math.cos(th) + U * math.sin(th)) * WR * 0.95
            pts.append(tuple(Vector((P.x, P.y, height(s))) + off))
        xk.tube(f"Wire{strand}", pts, WR, mats["pvc"], res=2, bevel_res=2)
    for k, i in enumerate(idx):
        light(k, path[i], cols[k], mats, rng)
    # end caps on the wire (moulded plug and end connector, simplified boxes)
    for nm, i, sgn in (("Plug", 0, -1), ("EndCap", N - 1, 1)):
        P = path[i]
        T = (path[i] - path[i - sgn]).normalized() if sgn > 0 else (path[0] - path[1]).normalized()
        b = xk.prim("cube", nm, mats["pvc"], loc=(P.x + T.x * 0.014, P.y + T.y * 0.014, 0.0072),
                    rot=(0, 0, math.atan2(T.y, T.x)), scale=(0.015, 0.011, 0.0072))
        xk.bevel(b, 0.0025, 3)
