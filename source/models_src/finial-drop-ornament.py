"""Vintage mercury-glass finial / drop ornament.
Reference: 1950s-60s West-German / Shiny-Brite style silvered "finial" drops (~5.5-6.5 in, 14-16 cm):
neck + cap, small top bulb, large melon-ribbed main bulb, beaded collar, long ridged tapering spike."""
import math, bmesh
import numpy as np
import xk

META = dict(name="Vintage Mercury Glass Finial Ornament", category="Tree Ornaments",
            real_size="150 mm glass length (~165 mm with cap), 46 mm max diameter",
            description="Blown, silvered (mercury) glass drop: small top bulb, 16-rib melon main bulb painted "
                        "translucent red, beaded collars and a long eight-ridged spike, with crimped cap and wire loop.",
            reference="Mid-century West-German / Shiny-Brite mercury-glass finial drop ornaments (14-16 cm)")

# (z, r) control points in metres, tip -> neck
CTRL = [(0.000, 0.0004), (0.010, 0.0020), (0.030, 0.0042), (0.055, 0.0062), (0.068, 0.0072),
        (0.072, 0.0090), (0.076, 0.0094), (0.080, 0.0070),           # bead above spike
        (0.083, 0.0060), (0.087, 0.0110),                            # waist -> flare
        (0.094, 0.0185), (0.104, 0.0228), (0.112, 0.0225), (0.120, 0.0185), (0.126, 0.0110),
        (0.129, 0.0060),                                              # waist
        (0.132, 0.0080), (0.135, 0.0082), (0.137, 0.0062),           # small bead
        (0.140, 0.0085), (0.144, 0.0095), (0.147, 0.0075), (0.149, 0.0045), (0.155, 0.0042)]
L = 0.155
RIB_BALL = (0.088, 0.125)
SPIKE = (0.004, 0.068)


def profile(nz):
    zs = np.linspace(0, L, nz)
    cz, cr = zip(*CTRL)
    r = np.interp(zs, cz, cr)
    # gentle smoothing (keeps beads), keep the tip
    k = np.exp(-0.5 * (np.arange(-6, 7) / 2.2) ** 2); k /= k.sum()
    rp = np.pad(r, 6, mode="edge")
    rs = np.convolve(rp, k, mode="valid")
    rs[0] = 0.0004
    return zs, rs


def build():
    silver = xk.mat("Mercury silver", (0.93, 0.92, 0.9), rough=0.08, metal=1.0, coat=0.8)
    red = xk.mat("Red lacquer over silver", (0.62, 0.04, 0.06), rough=0.12, metal=0.55, coat=1.0)
    capm = xk.mat("Cap silver", (0.82, 0.8, 0.74), rough=0.3, metal=1.0)

    nz, nseg = 260, 128
    zs, rs = profile(nz)
    bm = bmesh.new()
    rings = []
    tip = bm.verts.new((0, 0, 0))
    for j in range(1, nz):
        z, r = zs[j], rs[j]
        mult = np.ones(nseg)
        a = np.arange(nseg) * 2 * np.pi / nseg
        if RIB_BALL[0] < z < RIB_BALL[1]:
            w = math.sin(math.pi * (z - RIB_BALL[0]) / (RIB_BALL[1] - RIB_BALL[0]))
            mult = 1 - 0.07 * w * (1 - np.abs(np.cos(8 * a)) ** 0.6)   # 16 melon lobes, creased valleys
        elif SPIKE[0] < z < SPIKE[1]:
            w = min(1.0, (z - SPIKE[0]) / 0.008, (SPIKE[1] - z) / 0.004)
            mult = 1 - 0.22 * w * (1 - np.abs(np.cos(4 * a + z * 25)) ** 0.5)  # 8 ridges, slight twist
        rings.append([bm.verts.new((r * mult[i] * math.cos(a[i]), r * mult[i] * math.sin(a[i]), z)) for i in range(nseg)])
    for i in range(nseg):
        bm.faces.new((tip, rings[0][i], rings[0][(i + 1) % nseg]))
    for r0, r1 in zip(rings, rings[1:]):
        for i in range(nseg):
            bm.faces.new((r0[i], r0[(i + 1) % nseg], r1[(i + 1) % nseg], r1[i]))
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    # material bands: red on the ribbed main bulb and on the spike ridges, silver beads/neck
    bm.faces.ensure_lookup_table()
    for f in bm.faces:
        zc = f.calc_center_median().z
        if RIB_BALL[0] + 0.002 < zc < RIB_BALL[1] - 0.001 or 0.012 < zc < 0.066:
            f.material_index = 1
    o = xk.from_bmesh("Finial glass", bm)
    o.data.materials.append(silver); o.data.materials.append(red)

    # crimped cap and loop
    z0 = L - 0.0045
    cap = xk.lathe("Cap", [(0.0060, z0), (0.0058, z0 + 0.0055), (0.0052, z0 + 0.008),
                           (0.0022, z0 + 0.0094), (0, z0 + 0.0094)], capm, segments=96)
    for v in cap.data.vertices:
        a = math.atan2(v.co.y, v.co.x); r = math.hypot(v.co.x, v.co.y)
        if r > 0.003:
            k = 1 + 0.07 * max(0, math.cos(a * 12)) * max(0.0, 1 - (v.co.z - z0) / 0.008)
            v.co.x *= k; v.co.y *= k
    xk.lathe("Cap rim", [(0.0054, z0), (0.0062, z0), (0.0062, z0 + 0.0004), (0.0054, z0 + 0.0004)], capm, segments=96)
    zt = z0 + 0.0094
    xk.tube("Cap loop", [(-0.002, 0, zt - 0.0012), (-0.0026, 0, zt + 0.0026), (0, 0, zt + 0.0056),
                         (0.0026, 0, zt + 0.0026), (0.002, 0, zt - 0.0012)], 0.00048, capm)
