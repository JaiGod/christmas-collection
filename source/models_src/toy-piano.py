"""Wooden child's toy piano (spinet style, 25 keys) with matching bench.
Construction follows the classic Schoenhut-style 25-key spinet: box case on four turned legs, two-octave
keyboard (C to C: 15 white + 10 black keys) between rounded key cheeks, upright back cabinet with an inset
front panel, a hinged key-cover (fallboard) folded up against the cabinet on two brass butt hinges,
an overhanging top lid, and a small four-legged bench with aprons."""
import math, bmesh
import numpy as np
import xk

META = dict(name="Wooden Toy Piano", category="Toys & Games",
            real_size="440 mm wide x 268 mm deep x 512 mm tall (piano); bench 300 x 140 x 240 mm",
            description="Child's 25-key wooden spinet toy piano in lacquered cherry with ivory and black keys, a "
                        "folded-up key cover on brass hinges, turned legs and a matching bench.",
            reference="Schoenhut-style 25-key traditional spinet toy piano with bench (approx. 20 x 10.5 x 20 in); "
                      "two-octave C-C layout, 3-to-4-year-old scale keys (~26 mm white key pitch)")


def wood_tex(seed=1, base=(0.40, 0.12, 0.055), dark=(0.30, 0.08, 0.035), n=512):
    rng = np.random.default_rng(seed)
    y = np.linspace(0, 1, n)[:, None]
    x = np.linspace(0, 1, n)[None, :]
    warp = 0.03 * np.sin(x * 6.0 + rng.random() * 6) + 0.015 * np.sin(x * 17 + rng.random() * 6)
    rings = np.sin((y + warp) * 2 * math.pi * 11 + 4 * np.sin(y * 7 + x * 3)) * 0.5 + 0.5
    rings = rings ** 4
    fine = np.repeat(rng.random((n // 2, 1)), 2, axis=0) * 0.5
    t = np.clip(rings * 0.6 + fine * 0.6, 0, 1)
    img = np.zeros((n, n, 4), np.float32)
    for c in range(3):
        img[..., c] = base[c] * (1 - t) + dark[c] * t
    img[..., 3] = 1
    return img


def box_uv(o, k=2.0):
    me = o.data
    if not me.uv_layers: me.uv_layers.new()
    uv = me.uv_layers.active.data
    for p in me.polygons:
        n = p.normal
        ax = max(range(3), key=lambda i: abs(n[i]))
        for li in p.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            if ax == 0: u, v = co.y, co.z
            elif ax == 1: u, v = co.x, co.z
            else: u, v = co.x, co.y
            uv[li].uv = (u * k + 0.13, v * k + 0.37)


def box(name, x0, x1, y0, y1, z0, z1, m, bev=0.0015, uv=True):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x = x0 + (v.co.x + 0.5) * (x1 - x0)
        v.co.y = y0 + (v.co.y + 0.5) * (y1 - y0)
        v.co.z = z0 + (v.co.z + 0.5) * (z1 - z0)
    o = xk.from_bmesh(name, bm, m, smooth=False)
    if uv: box_uv(o)
    if bev: xk.bevel(o, bev, 2)
    return o


def build():
    wood = xk.image_mat("Cherry lacquer", wood_tex(1), rough=0.32, coat=0.6)
    wood2 = xk.image_mat("Cherry lacquer end", wood_tex(5), rough=0.35, coat=0.5)
    ivory = xk.mat("Key white", (0.86, 0.84, 0.78), rough=0.25, coat=0.3)
    ebony = xk.mat("Key black", (0.015, 0.015, 0.017), rough=0.22, coat=0.4)
    felt = xk.mat("Red felt", (0.32, 0.02, 0.03), rough=0.95, sheen=0.6)
    brass = xk.mat("Hinge brass", (0.82, 0.62, 0.3), rough=0.28, metal=1.0)

    W = 0.44; HX = W / 2
    YF, YB = -0.125, 0.13          # case front / back
    ZB = 0.20                      # underside of case (leg height)
    ZKB = 0.300                    # key bed top
    YC = -0.030                    # cabinet front face
    ZTOP = 0.500

    # --- case ---------------------------------------------------------
    box("Case lower", -HX, HX, YF, YB, ZB, ZKB, wood, 0.003)
    box("Key cheek L", -HX, -HX + 0.022, YF, YC, ZKB, ZKB + 0.042, wood2, 0.006)
    box("Key cheek R", HX - 0.022, HX, YF, YC, ZKB, ZKB + 0.042, wood2, 0.006)
    box("Cabinet", -HX, HX, YC, YB, ZKB, ZTOP, wood, 0.003)
    # inset panel frame on cabinet front (raised moulding strips)
    pz0, pz1, px = ZKB + 0.15, ZTOP - 0.025, HX - 0.04
    for nm, a in (("Mould T", (-px, px, pz1 - 0.008, pz1)), ("Mould B", (-px, px, pz0, pz0 + 0.008))):
        box(nm, a[0], a[1], YC - 0.004, YC, a[2], a[3], wood2, 0.0012)
    for nm, x in (("Mould L", -px), ("Mould R", px - 0.008)):
        box(nm, x, x + 0.008, YC - 0.004, YC, pz0, pz1, wood2, 0.0012)
    # top lid, overhanging, with rounded front edge
    box("Top lid", -HX - 0.01, HX + 0.01, YC - 0.012, YB + 0.008, ZTOP, ZTOP + 0.012, wood2, 0.004)
    # plinth moulding around the bottom
    box("Plinth front", -HX - 0.004, HX + 0.004, YF - 0.004, YF, ZB, ZB + 0.018, wood2, 0.0015)

    # --- fallboard (key cover) folded up against cabinet, brass hinges at its lower edge ---
    fz0 = ZKB + 0.046
    box("Fallboard", -HX + 0.024, HX - 0.024, YC - 0.010, YC - 0.0005, fz0, fz0 + 0.095, wood, 0.003)
    for x in (-0.12, 0.12):
        h = box("Hinge", x - 0.014, x + 0.014, YC - 0.0115, YC - 0.0098, fz0 - 0.006, fz0 + 0.012, brass, 0.0006, uv=False)
        xk.prim("cylinder", "Hinge knuckle", brass, loc=(x, YC - 0.012, fz0 + 0.0005), rot=(0, math.pi / 2, 0),
                radius=0.0022, depth=0.028, vertices=12)
    # red felt key strip along the back of the keys
    box("Key felt", -HX + 0.022, HX - 0.022, YC - 0.006, YC - 0.0005, ZKB, ZKB + 0.022, felt, 0.0, uv=False)

    # --- keyboard: two octaves C..C ------------------------------------
    nW = 15
    kx0 = -HX + 0.022 + 0.001
    pitch = (W - 0.044 - 0.002) / nW
    gap = 0.0009
    kfront = YF - 0.006
    for i in range(nW):
        x0 = kx0 + i * pitch + gap / 2
        box("White key", x0, x0 + pitch - gap, kfront, YC - 0.007, ZKB + 0.001, ZKB + 0.016, ivory, 0.0012, uv=False)
    blk_len = 0.060
    for i in range(nW - 1):
        if i % 7 in (2, 6):  # no black key between E-F and B-C
            continue
        cx = kx0 + (i + 1) * pitch
        cx += {0: -0.15, 1: 0.15, 3: -0.2, 4: 0.0, 5: 0.2}[i % 7] * pitch * 0.5
        bw = pitch * 0.56
        o = box("Black key", cx - bw / 2, cx + bw / 2, YC - 0.007 - blk_len, YC - 0.007, ZKB + 0.016, ZKB + 0.027, ebony, 0.0018, uv=False)

    # --- turned legs ---------------------------------------------------
    leg_prof = [(0, 0), (0.011, 0), (0.012, 0.004), (0.010, 0.010), (0.0085, 0.06), (0.010, 0.11),
                (0.0125, 0.15), (0.011, 0.165), (0.014, 0.172), (0.016, 0.185), (0.016, ZB - 0.0005), (0, ZB - 0.0005)]
    for sx in (-1, 1):
        for sy in (-1, 1):
            leg = xk.lathe("Leg", leg_prof, wood2, segments=28)
            leg.location = (sx * (HX - 0.03), (YF + 0.03) if sy < 0 else (YB - 0.03), 0)

    # --- bench -----------------------------------------------------------
    by = -0.31
    BW, BD, BH = 0.30, 0.14, 0.24
    box("Bench seat", -BW / 2, BW / 2, by - BD / 2, by + BD / 2, BH - 0.018, BH, wood, 0.005)
    ah = 0.045
    box("Apron F", -BW / 2 + 0.02, BW / 2 - 0.02, by - BD / 2 + 0.018, by - BD / 2 + 0.032, BH - 0.018 - ah, BH - 0.0185, wood2, 0.0015)
    box("Apron B", -BW / 2 + 0.02, BW / 2 - 0.02, by + BD / 2 - 0.032, by + BD / 2 - 0.018, BH - 0.018 - ah, BH - 0.0185, wood2, 0.0015)
    for sx in (-1, 1):
        box("Apron S", sx * (BW / 2 - 0.032) - 0.007, sx * (BW / 2 - 0.032) + 0.007, by - BD / 2 + 0.03, by + BD / 2 - 0.03,
            BH - 0.018 - ah, BH - 0.0185, wood2, 0.0015)
    # tapered square legs
    for sx in (-1, 1):
        for sy in (-1, 1):
            cx, cy = sx * (BW / 2 - 0.032), by + sy * (BD / 2 - 0.032)
            bm = bmesh.new()
            bmesh.ops.create_cube(bm, size=1.0)
            for v in bm.verts:
                top = v.co.z > 0
                hw = 0.0115 if top else 0.0085
                v.co.x = cx + math.copysign(hw, v.co.x)
                v.co.y = cy + math.copysign(hw, v.co.y)
                v.co.z = (BH - 0.0185) if top else 0.0
            o = xk.from_bmesh("Bench leg", bm, wood2, smooth=False)
            box_uv(o); xk.bevel(o, 0.0015, 2)
