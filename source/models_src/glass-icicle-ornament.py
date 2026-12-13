"""Twisted clear blown-glass icicle ornament with fluted cap, spring-wire loop and S-hook.
Reference: Lauscha / vintage West-German twisted clear glass icicle ornaments (~5-6 in / 13-15 cm),
star-section glass drawn and twisted ~2.5 turns, tapering to a fine point; crimped metal cap."""
import math, bmesh
import xk

META = dict(name="Twisted Glass Icicle Ornament", category="Tree Ornaments",
            real_size="140 mm glass length (~165 mm with cap and hook), 18 mm max width",
            description="Hand-drawn clear glass icicle with a four-lobed star section twisted along its length, "
                        "faintly iridescent, finished with a crimped silver cap, wire loop and ornament hook.",
            reference="Lauscha / vintage West-German twisted clear glass icicle ornaments (13-15 cm)")


def twisted_rev(name, length, radius_fn, lobes, lobe_depth, turns, m, nseg=96, nring=180, z0=0.0):
    """Revolve along Z with a twisted lobed cross-section. radius_fn(t) t=0 tip..1 top."""
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    rings = []
    tip = bm.verts.new((0, 0, z0))
    for j in range(1, nring + 1):
        t = j / nring
        z = z0 + t * length
        r = radius_fn(t)
        tw = turns * 2 * math.pi * (1 - t)
        dep = lobe_depth * min(1.0, (1 - t) / 0.06) if t > 0.94 else lobe_depth  # round neck at top
        ring = []
        for i in range(nseg):
            a = 2 * math.pi * i / nseg
            k = 1 - dep * (0.5 - 0.5 * math.cos(lobes * (a - tw)))
            ring.append(bm.verts.new((r * k * math.cos(a), r * k * math.sin(a), z)))
        rings.append(ring)
    for i in range(nseg):
        bm.faces.new((tip, rings[0][i], rings[0][(i + 1) % nseg]))
    for r0, r1 in zip(rings, rings[1:]):
        for i in range(nseg):
            bm.faces.new((r0[i], r0[(i + 1) % nseg], r1[(i + 1) % nseg], r1[i]))
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m)


def build():
    glass = xk.mat("Clear iridescent glass", (0.92, 0.96, 1.0), rough=0.02, trans=1.0, ior=1.5, coat=0.6)
    silver = xk.mat("Cap silver", (0.86, 0.86, 0.84), rough=0.25, metal=1.0)
    steel = xk.mat("Hook wire", (0.7, 0.7, 0.68), rough=0.35, metal=1.0)

    L = 0.140
    def rad(t):
        # needle tip -> long taper -> shoulder at 85% -> neck at top
        if t < 0.86:
            u = t / 0.86
            return 0.0004 + 0.0086 * (u ** 0.85)
        u = (t - 0.86) / 0.14
        return 0.009 - 0.0048 * (math.sin(u * math.pi / 2) ** 1.5)
    twisted_rev("Icicle glass", L, rad, lobes=4, lobe_depth=0.55, turns=2.5, m=glass)

    # glass neck (pontil stub) inside cap
    top = L
    xk.lathe("Neck", [(0.0042, top - 0.001), (0.0040, top + 0.004), (0, top + 0.004)], glass, segments=48)

    # crimped cap: sleeve with fluted skirt and domed top
    z0 = top - 0.0015
    cap = xk.lathe("Cap", [(0.0058, z0), (0.0056, z0 + 0.005), (0.0050, z0 + 0.0075),
                           (0.0022, z0 + 0.0088), (0, z0 + 0.0088)], silver, segments=96)
    for v in cap.data.vertices:
        a = math.atan2(v.co.y, v.co.x); r = math.hypot(v.co.x, v.co.y)
        if r > 0.003:
            k = 1 + 0.07 * max(0, math.cos(a * 12)) * max(0.0, 1 - (v.co.z - z0) / 0.0075)
            v.co.x *= k; v.co.y *= k
    # inner wall thickness ring at skirt
    xk.lathe("Cap rim", [(0.0052, z0), (0.0060, z0), (0.0060, z0 + 0.0004), (0.0052, z0 + 0.0004)], silver, segments=96)

    # spring-wire loop through cap top
    zt = z0 + 0.0088
    pts = [(-0.0019, 0, zt - 0.0012), (-0.0024, 0, zt + 0.0025), (0, 0, zt + 0.0052),
           (0.0024, 0, zt + 0.0025), (0.0019, 0, zt - 0.0012)]
    xk.tube("Cap loop", pts, 0.00045, silver)

    # S-shaped ornament hook through the loop (perpendicular plane)
    zl = zt + 0.0047
    hook = [(0, 0.0045, zl - 0.0035), (0, 0.0012, zl - 0.0045), (0, -0.0010, zl - 0.0010),
            (0, 0.0, zl + 0.004), (0, 0.0, zl + 0.012), (0, -0.0018, zl + 0.0185),
            (0, -0.0060, zl + 0.0195), (0, -0.0085, zl + 0.0155), (0, -0.0070, zl + 0.011)]
    xk.tube("Ornament hook", hook, 0.00038, steel)
