"""Faux-fur earmuffs on a knit-covered headband, standing upright on the two muffs.
Muffs: 105 mm diameter x ~55 mm thick plush pompom-style pads; surface built from ~1500 overlapping fur tufts
(displaced geometry) with crevice shading in vertex colour and a fibre-streak texture + sheen.
Headband: spring-steel/plastic band (28 x 10 mm section) inside a red stockinette knit tube with a cream
peerie band; stitch columns modelled as small ridges, V-stitches in the texture (~7 sts per inch)."""
import math, bmesh
import numpy as np
from mathutils import Vector
import bpy
import xk

META = dict(name="Knit Earmuffs", category="Winter Wear",
            real_size="0.23 m wide x 0.21 m tall x 0.115 m deep; fluffy muffs ~114 mm across, headband 28 mm wide",
            description="Cream faux-fur earmuffs joined by a red stockinette-knit covered headband with a cream "
                        "dotted peerie band; tufted plush pads with soft sheen.",
            reference="Common adult faux-fur earmuffs with knitted headband cover (muffs ~4 in / 10-11 cm across, "
                      "band ~1 in wide, adjustable steel band inside)")

RNG = np.random.default_rng(21)
RED = np.array([0.36, 0.015, 0.02]); CREAM = np.array([0.82, 0.77, 0.66])
PAD_X = 0.082          # muff centre offset from mid-plane
A_X, A_YZ = 0.021, 0.046   # muff core semi-axes (thickness, radius)

# ---------------------------------------------------------------- helpers
def sweep(name, pts, prof, m, ups=None, uscale=1.0, smooth=True):
    pts = [Vector(p) for p in pts]; n = len(pts)
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    rings, us, acc = [], [], 0.0
    for i, p in enumerate(pts):
        t = (pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized()
        u = Vector(ups[i]) if ups is not None else Vector((0, 0, 1))
        u = (u - t * u.dot(t)).normalized(); s = t.cross(u).normalized()
        rings.append([bm.verts.new(p + s * a + u * b) for (a, b) in prof])
        if i: acc += (p - pts[i - 1]).length
        us.append(acc * uscale)
    k = len(prof)
    for i in range(n - 1):
        a, b = rings[i], rings[i + 1]
        for j in range(k):
            f = bm.faces.new((a[j], a[(j + 1) % k], b[(j + 1) % k], b[j]))
            for lp, uv in zip(f.loops, ((us[i], j / k), (us[i], (j + 1) / k), (us[i + 1], (j + 1) / k), (us[i + 1], j / k))):
                lp[uvl].uv = uv
    bm.faces.new(list(reversed(rings[0]))); bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m, smooth)

def knit_profile(w, h, n_st, n_per=4, amp=0.00035):
    """rounded-rect perimeter with a small ridge per stitch column."""
    r = h / 2 * 0.95
    # build dense perimeter, then resample by arc length
    base = []
    for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        for i in range(40):
            a = math.radians(a0 + 90 * i / 39); base.append(np.array((cx + r * math.cos(a), cy + r * math.sin(a))))
    seg = [np.linalg.norm(base[(i + 1) % len(base)] - base[i]) for i in range(len(base))]
    per = sum(seg); N = n_st * n_per
    out = []; acc = 0.0; i = 0
    cum = np.concatenate([[0], np.cumsum(seg)])
    for k in range(N):
        s = per * k / N
        i = np.searchsorted(cum, s, side="right") - 1
        t = (s - cum[i]) / seg[i]
        p = base[i] * (1 - t) + base[(i + 1) % len(base)] * t
        tang = base[(i + 1) % len(base)] - base[i]; tang /= np.linalg.norm(tang)
        nrm = np.array((tang[1], -tang[0]))
        if np.dot(nrm, p) < 0: nrm = -nrm
        p = p + nrm * amp * (0.5 + 0.5 * math.cos(2 * math.pi * k / n_per))
        out.append((float(p[0]), float(p[1])))
    return out

def knit_texture(rows, cols, px=12):
    """u (image x) = along the band = rows; v (image y) = around = stitch columns."""
    chart = np.zeros((cols, rows), bool)                 # True = cream
    mid = rows // 2
    for r in range(rows):
        # cream peerie bands: 2 dotted bands near each end + centre band
        for c in range(cols):
            for r0 in (mid - 3, mid + 3):
                if r == r0: chart[c, r] = True
            if r == mid and c % 4 == 0: chart[c, r] = True
            if r in (mid - 1, mid + 1) and c % 4 in (1, 3): chart[c, r] = False
            if r in (mid - 1, mid + 1) and c % 4 == 2: chart[c, r] = True
    for r0 in (rows // 5, rows - rows // 5):
        chart[:, r0] = True
        for c in range(cols):
            if c % 3 == 0: chart[c, r0 + 2] = True; chart[c, r0 - 2] = True
    yy, xx = np.mgrid[0:px, 0:px] / px + 0.5 / px     # yy: across column (v), xx: along row (u)
    # V stitch: legs run along u, V opens in v
    left = np.exp(-(((yy - 0.27) - (xx - 0.5) * 0.42) / 0.17) ** 2)
    right = np.exp(-(((yy - 0.73) + (xx - 0.5) * 0.42) / 0.17) ** 2)
    knit = 0.55 + 0.45 * np.clip(left + right, 0, 1) * (0.75 + 0.25 * np.sin(np.pi * xx))
    img = np.zeros((cols * px, rows * px, 3), np.float32)
    for c in range(cols):
        for r in range(rows):
            col = CREAM if chart[c, r] else RED
            img[c * px:(c + 1) * px, r * px:(r + 1) * px] = col * (knit * (1 + (RNG.random() - 0.5) * 0.08))[..., None]
    img *= (1 + (RNG.random(img.shape[:2]) - 0.5) * 0.12)[..., None]
    out = np.ones(img.shape[:2] + (4,), np.float32); out[..., :3] = np.clip(img, 0, 1)
    return out

def fur_texture(n=512):
    """fine fibre streaks (tiling noise stretched in one direction)."""
    a = RNG.random((n // 4, n))
    a = np.repeat(a, 4, axis=0)
    a = (a + np.roll(a, 1, 1) + np.roll(a, -1, 1)) / 3
    base = np.array([0.86, 0.83, 0.78]); tip = np.array([0.95, 0.93, 0.90]); root = np.array([0.62, 0.58, 0.52])
    t = a[..., None]
    col = np.where(t > 0.5, base * (1.5 - t) + tip * (t - 0.5), root * (0.5 - t) * 2 + base * (t * 2))
    img = np.ones((n, n, 4), np.float32); img[..., :3] = np.clip(col, 0, 1)
    return img

def fur_mat():
    m = bpy.data.materials.new("Faux fur plush")
    m.use_nodes = True
    nt = m.node_tree; b = nt.nodes.get("Principled BSDF")
    img = bpy.data.images.new("fur_img", 512, 512, alpha=True)
    img.pixels.foreach_set(fur_texture().ravel()); img.pack()
    tex = nt.nodes.new("ShaderNodeTexImage"); tex.image = img
    vc = nt.nodes.new("ShaderNodeVertexColor"); vc.layer_name = "Col"
    mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = 'RGBA'; mix.blend_type = 'MULTIPLY'
    mix.inputs["Factor"].default_value = 1.0
    nt.links.new(tex.outputs["Color"], mix.inputs["A"]); nt.links.new(vc.outputs["Color"], mix.inputs["B"])
    nt.links.new(mix.outputs["Result"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.9
    try:
        b.inputs["Sheen Weight"].default_value = 0.6; b.inputs["Sheen Roughness"].default_value = 0.35
    except Exception: pass
    return m

def muff(name, cx, cz, m):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=6, radius=1.0)
    V = np.array([v.co[:] for v in bm.verts], np.float32)   # unit sphere directions
    # tufts: random centres on the sphere, two size classes (locks + fine fluff)
    T = 3600
    tc = RNG.normal(size=(T, 3)).astype(np.float32); tc /= np.linalg.norm(tc, axis=1)[:, None]
    tr = np.where(np.arange(T) < 900, RNG.uniform(0.11, 0.20, T), RNG.uniform(0.045, 0.09, T)).astype(np.float32)
    th = np.where(np.arange(T) < 900, RNG.uniform(0.6, 1.0, T), RNG.uniform(0.25, 0.55, T)).astype(np.float32)
    tuft = np.zeros(len(V), np.float32); soft = np.zeros(len(V), np.float32)
    for k0 in range(0, T, 300):
        d2 = ((V[:, None, :] - tc[None, k0:k0 + 300, :]) ** 2).sum(-1)
        f = th[None, k0:k0 + 300] * np.exp(-d2 / (tr[None, k0:k0 + 300] ** 2))
        tuft = np.maximum(tuft, f.max(1)); soft += (f ** 2).sum(1)
    soft = soft ** 0.5
    disp = 0.0045 + 0.0065 * np.clip(0.65 * tuft + 0.35 * np.clip(soft, 0, 1.2) / 1.2, 0, 1)
    disp += RNG.uniform(-0.0009, 0.0009, len(V))
    # ellipsoid core
    P = V * np.array([A_X, A_YZ, A_YZ])
    Nn = V / np.array([A_X, A_YZ, A_YZ]); Nn /= np.linalg.norm(Nn, axis=1)[:, None]
    # flatter fur on the inner (head) face, which is pressed when worn
    inner = np.clip(-V[:, 0] * np.sign(cx), 0, 1)
    disp *= (1 - 0.45 * inner ** 3)
    P = P + Nn * disp[:, None]
    for v, p in zip(bm.verts, P):
        v.co = (p[0] + cx, p[1], p[2] + cz)
    # vertex colour: crevices darker
    occ = np.clip((disp - 0.0045) / 0.0065, 0, 1)
    col = 0.55 + 0.45 * occ ** 0.7
    cl = bm.loops.layers.color.new("Col")
    for fce in bm.faces:
        for lp in fce.loops:
            c = col[lp.vert.index]; lp[cl] = (c, c, c * 0.98, 1.0)
    # spherical UVs for the fibre texture (streaks radiate from the centre of each face)
    uvl = bm.loops.layers.uv.new("UVMap")
    for fce in bm.faces:
        for lp in fce.loops:
            d = V[lp.vert.index]
            lp[uvl].uv = (math.atan2(d[2], d[1]) / (2 * math.pi) * 3, abs(d[0]) * 2.5)
    return xk.from_bmesh(name, bm, m, smooth=True)

def build():
    fur = fur_mat()
    rows, cols = 120, 22
    knit = xk.image_mat("Red stockinette knit", knit_texture(rows, cols), rough=0.95)
    try:
        knit.node_tree.nodes.get("Principled BSDF").inputs["Sheen Weight"].default_value = 0.25
    except Exception: pass
    zc = A_YZ + 0.011                 # muff centre height so the fluff touches the ground
    for sg in (-1, 1):
        muff("Muff", sg * PAD_X, zc, fur)
    # headband: semi-ellipse from inside the top of one muff to the other
    pts, ups = [], []
    a, b = PAD_X + 0.012, 0.128
    z0 = zc + 0.018
    for th in np.linspace(math.radians(-8), math.radians(188), 61):
        x = a * math.cos(th); z = z0 + b * math.sin(th)
        pts.append((x, 0.0, z))
        ups.append((-math.cos(th) * b, 0, -math.sin(th) * a))   # inward normal of the ellipse
    band = sweep("Headband", pts, knit_profile(0.028, 0.010, cols, 4), knit, ups=ups, uscale=1.0)
    # UV: u along band 0..1 across the whole length, v around -> scale u so the image spans the band once
    L = sum((Vector(pts[i + 1]) - Vector(pts[i])).length for i in range(len(pts) - 1))
    uv = band.data.uv_layers[0]
    for d in uv.data:
        d.uv = (d.uv[0] / L, d.uv[1])
    # lift so the lowest point rests on Z=0
    mz = min((o.matrix_world @ v.co).z for o in bpy.context.scene.objects if o.type == 'MESH' for v in o.data.vertices)
    for o in bpy.context.scene.objects:
        if o.type == 'MESH': o.location.z -= mz
