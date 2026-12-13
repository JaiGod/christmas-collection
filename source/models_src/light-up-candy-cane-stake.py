"""Light-up candy cane pathway marker (lawn stake).
Reference: typical 28 in (71 cm) lighted candy cane pathway markers (Northlight / Gemmy style):
~32 mm translucent blow-moulded PE tube printed with a red helical stripe, ~16 cm wide hook,
lamp socket inside, black PP ground spike pushed into the open bottom, through-wire cord
exiting a grommet in the spike collar and running along the ground to the next marker."""
import math, bmesh
import numpy as np
import xk
from mathutils import Vector

META = dict(name="Light-Up Candy Cane Pathway Stake", category="Outdoor Decor",
            real_size="68 cm tall overall (~27 in), 32 mm tube, 16 cm hook width, 15 cm ground spike",
            description="Translucent striped plastic candy-cane path light with internal lamp glow, black ground spike with cord grommet and lead cord.",
            reference="Common 28 in lighted candy cane pathway marker / lawn stake sets (Northlight, Gemmy, Brite Star)")


def sweep(name, pts, radius, m, nseg=32, vscale=1.0, cap_start=True, cap_end=True):
    """Tube along polyline pts with parallel-transport frames; UV u=around, v=arclength*vscale."""
    pts = [Vector(p) for p in pts]
    n = len(pts)
    tans = []
    for i in range(n):
        a = pts[max(i - 1, 0)]; b = pts[min(i + 1, n - 1)]
        tans.append((b - a).normalized())
    ref = Vector((0, 0, 1)) if abs(tans[0].z) < 0.9 else Vector((1, 0, 0))
    nor = tans[0].cross(ref).normalized()
    frames = []
    for i in range(n):
        if i > 0:
            nor = nor - tans[i] * nor.dot(tans[i]); nor.normalize()
        frames.append((nor.copy(), tans[i].cross(nor).normalized()))
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new()
    rings = []; s = 0.0; svals = []
    for i in range(n):
        if i: s += (pts[i] - pts[i - 1]).length
        svals.append(s)
        r = radius(i / (n - 1)) if callable(radius) else radius
        N, B = frames[i]
        ring = []
        for j in range(nseg):
            a = 2 * math.pi * j / nseg
            ring.append(bm.verts.new(pts[i] + (N * math.cos(a) + B * math.sin(a)) * r))
        rings.append(ring)
    for i in range(n - 1):
        for j in range(nseg):
            j2 = (j + 1) % nseg
            f = bm.faces.new((rings[i][j], rings[i][j2], rings[i + 1][j2], rings[i + 1][j]))
            uv = [(j / nseg, svals[i] * vscale), ((j + 1) / nseg, svals[i] * vscale),
                  ((j + 1) / nseg, svals[i + 1] * vscale), (j / nseg, svals[i + 1] * vscale)]
            for l, c in zip(f.loops, uv): l[uvl].uv = c
    for idx, cap in ((0, cap_start), (n - 1, cap_end)):
        if not cap: continue
        f = bm.faces.new(rings[idx] if idx else list(reversed(rings[idx])))
        for l in f.loops: l[uvl].uv = (0.99, 0.99)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, m)
    return o


def build():
    # ---------------- materials
    H, W = 2048, 128
    pitch = 0.07                      # one full red+white turn per 7 cm
    vscale = 1.0 / (pitch * 16)       # 16 turns of stripe tile vertically in texture
    yy, xx = np.mgrid[0:H, 0:W]
    u = xx / W; v = yy / H
    ph = (u + v * 16) % 1.0           # helical phase
    red = (ph < 0.38)
    thin = (np.abs(ph - 0.62) < 0.035)
    img = np.ones((H, W, 4), np.float32)
    img[..., 0] = 0.92; img[..., 1] = 0.9; img[..., 2] = 0.86
    for mask in (red, thin):
        img[mask, 0] = 0.72; img[mask, 1] = 0.03; img[mask, 2] = 0.04
    # soft edges
    img[0:2, 0:2] = img[0:2, 0:2]
    tube_m = xk.image_mat("Cane plastic", img, rough=0.35, coat=0.3)
    nt = tube_m.node_tree; b = nt.nodes.get("Principled BSDF")
    tex = [nd for nd in nt.nodes if nd.type == 'TEX_IMAGE'][0]
    nt.links.new(tex.outputs["Color"], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = 0.55        # lit from inside
    b.inputs["Subsurface Weight"].default_value = 0.3
    blackpp = xk.mat("Spike black PP", (0.02, 0.02, 0.022), rough=0.55)
    cord_m = xk.mat("Cord PVC green", (0.02, 0.05, 0.025), rough=0.45)
    cap_m = xk.mat("End cap white", (0.85, 0.84, 0.8), rough=0.4)

    # ---------------- cane centreline
    R = 0.016
    z0 = 0.165                        # bottom of plastic tube (spike top inside collar)
    shaft_top = 0.60
    hook_r = 0.064                    # centreline radius of the crook -> 16 cm outer width
    pts = []
    for i in range(60):
        pts.append((0, 0, z0 + (shaft_top - z0) * i / 59))
    cx = -hook_r
    for i in range(1, 49):
        a = math.pi * i / 48 * 1.08   # a touch past 180 deg
        pts.append((cx + hook_r * math.cos(a), 0, shaft_top + hook_r * math.sin(a)))
    # short straight tail continuing down
    last = Vector(pts[-1]); prev = Vector(pts[-2]); d = (last - prev).normalized()
    for i in range(1, 8):
        pts.append(tuple(last + d * 0.006 * i))
    cane = sweep("Cane tube", pts, R, tube_m, nseg=40, vscale=vscale, cap_start=False, cap_end=False)
    # end cap on hook tip (moulded domed plug)
    tip = Vector(pts[-1]); dt = (Vector(pts[-1]) - Vector(pts[-2])).normalized()
    cp = xk.prim("uv_sphere", "Tip cap", cap_m, loc=tip, radius=R * 1.0, segments=32, ring_count=16)
    cp.scale = (1, 1, 0.45)
    cp.rotation_euler = dt.to_track_quat('Z', 'Y').to_euler()

    # ---------------- black ground spike + collar
    collar = xk.lathe("Spike collar", [(0, z0 - 0.03), (0.0205, z0 - 0.03), (0.0215, z0 - 0.026),
                                       (0.0215, z0 + 0.018), (0.0185, z0 + 0.022), (0.0168, z0 + 0.022),
                                       (0, z0 + 0.022)], blackpp, segments=48)
    # cross-shaped (fin) spike: four tapered fins + core, pointing to Z=0
    zt = z0 - 0.03
    core = xk.lathe("Spike core", [(0, 0.0), (0.004, 0.012), (0.007, zt - 0.02), (0.012, zt)], blackpp, segments=24)
    for k in range(4):
        bm = bmesh.new()
        t = 0.0018
        prof = [(0.0, 0.004), (0.017, zt - 0.03), (0.019, zt), (0.0, zt)]
        vs = []
        for side in (-t, t):
            vs.append([bm.verts.new((x, side, z)) for x, z in prof])
        bm.faces.new(vs[0][::-1]); bm.faces.new(vs[1])
        for i in range(4):
            i2 = (i + 1) % 4
            bm.faces.new((vs[0][i], vs[0][i2], vs[1][i2], vs[1][i]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        fin = xk.from_bmesh(f"Spike fin {k}", bm, blackpp, smooth=False)
        fin.rotation_euler = (0, 0, k * math.pi / 2)
    # cord grommet on collar side + lead cord down to the ground and along the lawn
    gz = z0 - 0.012
    xk.prim("cylinder", "Cord grommet", blackpp, loc=(0, -0.024, gz), rot=(math.pi / 2, 0, 0),
            radius=0.0055, depth=0.008, vertices=20)
    cpts = [(0, -0.026, gz), (0, -0.045, gz - 0.01), (0.0, -0.07, 0.05), (0.01, -0.10, 0.012),
            (0.04, -0.16, 0.004), (0.09, -0.24, 0.004), (0.12, -0.31, 0.004)]
    xk.tube("Lead cord", cpts, 0.0032, cord_m, res=10, bevel_res=3)
    # moulded in-line connector at end of lead (to next marker)
    con = xk.prim("cylinder", "Cord connector", blackpp, loc=(0.125, -0.322, 0.008),
                  rot=(math.pi / 2, 0, math.atan2(0.03, 0.07) * -1), radius=0.0075, depth=0.035, vertices=20)
    xk.bevel(con, 0.0015, 2)
    # faint inner lamp (visible through tube only as glow; keeps model honest)
    glow = xk.mat("Lamp glow", (1.0, 0.85, 0.6), rough=0.5, emit=(1.0, 0.8, 0.55), emit_strength=3.0)
    xk.prim("cylinder", "Lamp socket", blackpp, loc=(0, 0, shaft_top - 0.05), radius=0.008, depth=0.02, vertices=16)
    xk.prim("uv_sphere", "Lamp bulb", glow, loc=(0, 0, shaft_top - 0.03), radius=0.0065, segments=16, ring_count=8)
