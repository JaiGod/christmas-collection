"""Erzgebirge Räuchermann (incense smoker).
Reference: traditional Seiffen/Erzgebirge turned-wood smokers, ~18-20 cm tall. Two-part body: the lower
part (plinth, legs, coat skirt) holds the incense cone on a small metal tray; the upper part (torso, arms,
head) lifts off at the waist joint. Smoke exits through a drilled mouth hole where the pipe is fitted."""
import math, bmesh
import numpy as np
import xk

META = dict(name="Erzgebirge Incense Smoker (Räuchermann)", category="Decorations",
            real_size="approx. 19 cm tall, 8 cm plinth diameter",
            description="Turned and hand-painted wooden pipe smoker: two-part body split at the waist (incense cone "
                        "chamber inside), drilled mouth hole, long clay-style pipe, top hat, beard and brass buttons.",
            reference="Traditional Erzgebirge (Seiffen) Räuchermann pipe smoker, two-part turned body, 18-20 cm")

def wood_tex(base=(0.55, 0.36, 0.20), dark=(0.33, 0.19, 0.09), n=512, seed=3):
    rng = np.random.default_rng(seed)
    y = np.linspace(0, 1, n)[:, None]; x = np.linspace(0, 1, n)[None, :]
    warp = 0.03 * np.sin(x * 9 + rng.random() * 6)
    rings = np.sin((y + warp) * 2 * math.pi * 22 + 3 * np.sin(x * 4)) * 0.5 + 0.5
    t = np.clip(rings ** 3 * 0.75 + rng.random((n, 1)) * 0.25, 0, 1)
    img = np.zeros((n, n, 4), np.float32)
    for c in range(3): img[..., c] = base[c] * (1 - t) + dark[c] * t
    img[..., 3] = 1
    return img

def uv_plan(o, scale=8.0):
    me = o.data
    uvl = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        n = poly.normal
        for li in poly.loop_indices:
            v = me.vertices[me.loops[li].vertex_index].co
            if abs(n.z) > 0.5: uvl.data[li].uv = (v.y * scale, v.x * scale)
            else: uvl.data[li].uv = (math.atan2(v.y, v.x) / 6.283, v.z * scale * 2)

def place(o, loc=None, rot=None, scale=None):
    if loc: o.location = loc
    if rot: o.rotation_euler = rot
    if scale: o.scale = scale
    return o

def build():
    wood = xk.image_mat("Plinth wood", wood_tex(), rough=0.5, coat=0.15)
    coat = xk.mat("Coat green", (0.04, 0.20, 0.10), rough=0.5)
    red = xk.mat("Paint red", (0.50, 0.04, 0.03), rough=0.45)
    black = xk.mat("Paint black", (0.015, 0.015, 0.015), rough=0.35, coat=0.2)
    trousers = xk.mat("Trousers grey", (0.12, 0.12, 0.14), rough=0.55)
    skin = xk.mat("Paint skin", (0.86, 0.62, 0.48), rough=0.5)
    cheek = xk.mat("Paint cheek", (0.85, 0.38, 0.33), rough=0.5)
    white = xk.mat("Beard white", (0.90, 0.89, 0.86), rough=0.85, sheen=0.4)
    brass = xk.mat("Brass", (0.85, 0.66, 0.33), rough=0.3, metal=1.0)
    pipe_m = xk.mat("Pipe brown", (0.22, 0.10, 0.05), rough=0.4, coat=0.3)
    hole = xk.mat("Mouth hole", (0.01, 0.005, 0.004), rough=0.9)

    # ---------------- lower part: plinth, shoes, legs, coat skirt
    p = xk.lathe("Plinth", [(0, 0), (0.040, 0), (0.041, 0.003), (0.040, 0.008), (0.036, 0.011), (0.034, 0.013), (0, 0.013)], None, segments=64)
    uv_plan(p); xk.assign(p, wood)
    for sx in (-1, 1):
        x = 0.0105 * sx
        sh = xk.prim("uv_sphere", f"Shoe {sx}", black, loc=(x, -0.006, 0.017), radius=0.010, segments=20, ring_count=10)
        sh.scale = (0.85, 1.45, 0.5)
        leg = xk.lathe(f"Leg {sx}", [(0, 0.014), (0.0085, 0.014), (0.0080, 0.040), (0.0090, 0.058), (0, 0.058)], trousers, segments=24)
        leg.location.x = x
    skirt = xk.lathe("Coat skirt (lower part)", [(0, 0.050), (0.0275, 0.050), (0.0285, 0.054), (0.0270, 0.066), (0.0245, 0.084),
                                                 (0.0238, 0.0905), (0, 0.0905)], coat, segments=48)
    # red trim band at coat hem
    xk.lathe("Coat hem trim", [(0.0279, 0.051), (0.0292, 0.0525), (0.0292, 0.0555), (0.0284, 0.057)], red, segments=48)

    # ---------------- waist joint (visible seam) + upper part
    xk.lathe("Waist seam groove", [(0.0232, 0.0905), (0.0225, 0.0915), (0.0232, 0.0925)], hole, segments=48)
    torso = xk.lathe("Torso (upper part)", [(0, 0.0925), (0.0238, 0.0925), (0.0240, 0.100), (0.0228, 0.118), (0.0210, 0.128),
                                            (0.0165, 0.134), (0.0100, 0.137), (0, 0.137)], coat, segments=48)
    belt = xk.lathe("Belt", [(0.0242, 0.0960), (0.0246, 0.0965), (0.0246, 0.1010), (0.0241, 0.1015)], black, segments=48)
    xk.prim("cube", "Belt buckle", brass, loc=(0, -0.0247, 0.0988), scale=(0.0042, 0.0012, 0.0034))
    # collar
    xk.lathe("Collar", [(0.0100, 0.1345), (0.0150, 0.1345), (0.0140, 0.1385), (0.0095, 0.1395)], red, segments=32)
    # brass buttons down the coat front
    for i, z in enumerate((0.072, 0.082, 0.108, 0.118)):
        r = 0.0272 if z < 0.09 else (0.0236 if z < 0.115 else 0.0226)
        b = xk.prim("uv_sphere", f"Button {i}", brass, loc=(0, -r, z), radius=0.0018, segments=10, ring_count=6)
        b.scale = (1, 0.55, 1)

    # ---------------- head
    hz = 0.155
    head = xk.prim("uv_sphere", "Head", skin, loc=(0, 0, hz), radius=0.0185, segments=40, ring_count=24)
    xk.prim("cylinder", "Neck", skin, loc=(0, 0, 0.139), radius=0.008, depth=0.006, vertices=20)
    nose = xk.prim("uv_sphere", "Nose", skin, loc=(0, -0.0185, hz + 0.001), radius=0.0042, segments=16, ring_count=10)
    nose.scale = (0.9, 1.0, 1.05)
    for sx in (-1, 1):
        e = xk.prim("uv_sphere", f"Eye {sx}", black, loc=(0.0062 * sx, -0.0168, hz + 0.0055), radius=0.0016, segments=10, ring_count=6)
        e.scale = (1, 0.5, 1.2)
        brow = xk.prim("uv_sphere", f"Eyebrow {sx}", white, loc=(0.0065 * sx, -0.0162, hz + 0.0095), radius=0.0022, segments=10, ring_count=6)
        brow.scale = (1.6, 0.6, 0.55)
        c = xk.prim("uv_sphere", f"Cheek {sx}", cheek, loc=(0.0098 * sx, -0.0148, hz - 0.002), radius=0.0030, segments=10, ring_count=6)
        c.scale = (1, 0.35, 0.8)
        ear = xk.prim("uv_sphere", f"Ear {sx}", skin, loc=(0.0183 * sx, 0, hz), radius=0.0040, segments=12, ring_count=8)
        ear.scale = (0.4, 0.8, 1.1)
        # moustache halves (painted carved wood)
        mo = xk.prim("uv_sphere", f"Moustache {sx}", white, loc=(0.0045 * sx, -0.0178, hz - 0.0045), radius=0.0040, segments=12, ring_count=8)
        mo.scale = (1.3, 0.6, 0.55); mo.rotation_euler = (0, 0.35 * sx, 0)
    # full beard: lathe blob pushed to the front of the chin
    beard = xk.prim("uv_sphere", "Beard", white, loc=(0, -0.0105, hz - 0.0125), radius=0.0125, segments=28, ring_count=16)
    beard.scale = (1.05, 0.75, 1.15)
    for v in beard.data.vertices:
        # pointed lower tip
        if v.co.z < 0: v.co.z *= 1 + 0.4 * max(0, 1 - abs(v.co.x) / 0.012)
    # drilled mouth hole where the smoke comes out
    xk.prim("cylinder", "Mouth hole", hole, loc=(0, -0.0168, hz - 0.0075), rot=(math.pi / 2, 0, 0), radius=0.0026, depth=0.0035, vertices=16)

    # ---------------- top hat
    hb = hz + 0.0135
    xk.lathe("Hat brim", [(0, hb), (0.0265, hb), (0.0270, hb + 0.0015), (0.0260, hb + 0.0030), (0, hb + 0.0030)], black, segments=48)
    xk.lathe("Hat crown", [(0, hb + 0.0025), (0.0165, hb + 0.0025), (0.0172, hb + 0.026), (0.0168, hb + 0.0295), (0.0140, hb + 0.0310), (0, hb + 0.0310)], black, segments=48)
    xk.lathe("Hat band", [(0.0167, hb + 0.0035), (0.0174, hb + 0.0035), (0.0176, hb + 0.0085), (0.0169, hb + 0.0085)], red, segments=48)

    # ---------------- arms (turned, glued at shoulders) + hands
    for sx in (-1, 1):
        pts = [(0.0200 * sx, 0.002, 0.130), (0.0265 * sx, -0.002, 0.117), (0.0285 * sx, -0.010, 0.103),
               (0.0200 * sx, -0.024, 0.098), (0.0090 * sx, -0.031, 0.099)]
        xk.tube(f"Arm {sx}", pts, 0.0062, coat, res=8, bevel_res=4)
        cuff = xk.lathe(f"Cuff {sx}", [(0.0062, 0), (0.0071, 0.0005), (0.0071, 0.0035), (0.0062, 0.004)], red, segments=20, cap=False)
        # orient cuff along the forearm direction
        d = xk.Vector(pts[4]) - xk.Vector(pts[3]); d.normalize()
        cuff.rotation_euler = d.to_track_quat('Z', 'Y').to_euler()
        cuff.location = xk.Vector(pts[3]) + d * 0.004
        h = xk.prim("uv_sphere", f"Hand {sx}", skin, loc=(0.0060 * sx, -0.0335, 0.0995), radius=0.0058, segments=16, ring_count=10)
        h.scale = (1.0, 1.0, 0.9)

    # ---------------- long pipe: mouthpiece in the mouth, stem down to bowl held in both hands
    stem = [(0, -0.0180, hz - 0.0075), (0.0010, -0.0280, hz - 0.016), (0.0030, -0.0360, 0.118),
            (0.0045, -0.0395, 0.104), (0.0060, -0.0405, 0.094)]
    xk.tube("Pipe stem", stem, 0.0015, pipe_m, res=10, bevel_res=3)
    bowl = xk.lathe("Pipe bowl", [(0, 0), (0.0045, 0), (0.0062, 0.004), (0.0066, 0.012), (0.0064, 0.017), (0.0049, 0.017),
                                  (0.0049, 0.004), (0, 0.004)], pipe_m, segments=24)
    bowl.location = (0.0060, -0.0412, 0.083)
    xk.lathe("Pipe bowl rim", [(0.0063, 0.0168), (0.0068, 0.0168), (0.0068, 0.0185), (0.0049, 0.0185), (0.0049, 0.0170)], brass, segments=24).location = bowl.location
    tob = xk.lathe("Tobacco", [(0, 0.0130), (0.0049, 0.0130), (0.0049, 0.0145), (0, 0.0145)], hole, segments=16)
    tob.location = bowl.location
