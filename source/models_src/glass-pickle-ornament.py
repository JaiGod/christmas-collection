"""German-tradition Christmas pickle (Weihnachtsgurke) blown-glass ornament.
Reference: Lauscha / Kaethe Wohlfahrt glossy glass pickle, 9-10 cm long (~4 in), ~2.5 cm thick,
slightly curved gherkin with warty skin and faint lengthwise ridges, silvered inside and lacquered green,
crimped cap and wire loop at the stem end."""
import math, random, bmesh
import numpy as np
import xk

META = dict(name="Glass Christmas Pickle Ornament", category="Tree Ornaments",
            real_size="98 mm glass length (~110 mm with cap), 25 mm diameter",
            description="Mouth-blown, silvered glass gherkin lacquered glossy green: gently curved body, "
                        "raised warts with lighter tips, faint lengthwise ridges, rounded blossom end, crimped cap and loop.",
            reference="Lauscha / Kaethe Wohlfahrt glossy glass Christmas pickle (9-10 cm)")

L = 0.098
R = 0.0125


def radius(t):
    # t=0 blossom end (bottom), t=1 stem end (top, narrower, with neck)
    base = R * (1 - 0.10 * t)            # stem end slimmer
    if t < 0.13:
        u = t / 0.13
        base *= math.sqrt(max(0.0, 1 - (1 - u) ** 2))
    if t > 0.84:
        u = min(1.0, (t - 0.84) / 0.16)
        base *= math.sqrt(max(0.0, 1 - u ** 2)) * 0.62 + 0.38 * max(0.0, 1 - u) ** 0.5
    return base


def build():
    rng = random.Random(7)
    nseg, nz = 112, 200
    # wart positions (u=angle 0..1, t along length)
    warts = []
    while len(warts) < 62:
        u, t = rng.random(), rng.uniform(0.08, 0.86)
        if all(min(abs(u - w[0]), 1 - abs(u - w[0])) * 2 * math.pi * R > 0.0055 or abs(t - w[1]) * L > 0.0055 for w in warts):
            warts.append((u, t, rng.uniform(0.55, 1.0)))

    def wart_field(u, t):
        h = 0.0
        for wu, wt, s in warts:
            du = min(abs(u - wu), 1 - abs(u - wu)) * 2 * math.pi * R
            dt = (t - wt) * L
            d2 = du * du + dt * dt
            if d2 < 1e-5:
                h += s * math.exp(-d2 / (2 * 0.0011 ** 2))
        return h

    # texture: deep green, lighter yellow-green on warts and ridges, darker toward blossom end
    TW, TH = 512, 512
    img = np.zeros((TH, TW, 4), np.float32)
    uu, tt = np.meshgrid(np.linspace(0, 1, TW), np.linspace(0, 1, TH))
    wf = np.zeros_like(uu)
    for wu, wt, s in warts:
        du = np.minimum(np.abs(uu - wu), 1 - np.abs(uu - wu)) * 2 * math.pi * R
        dt = (tt - wt) * L
        wf += s * np.exp(-(du ** 2 + dt ** 2) / (2 * 0.0010 ** 2))
    wf = np.clip(wf, 0, 1)
    ridge = 0.5 + 0.5 * np.cos(uu * 2 * math.pi * 8)
    dark = np.array([0.025, 0.16, 0.035]); light = np.array([0.22, 0.42, 0.05])
    mix = np.clip(0.15 + 0.75 * wf + 0.12 * ridge + 0.15 * tt, 0, 1)[..., None]
    img[..., :3] = dark * (1 - mix) + light * mix
    img[..., 3] = 1
    green = xk.image_mat("Pickle green lacquer", img, rough=0.12, metal=0.25, coat=1.0)
    capm = xk.mat("Cap silver", (0.84, 0.82, 0.76), rough=0.3, metal=1.0)

    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("UVMap")
    rows = []
    for j in range(nz + 1):
        t = j / nz
        z = t * L
        bend = 0.0045 * math.sin(math.pi * t)  # gentle gherkin curve in X
        r0 = radius(t)
        row = []
        for i in range(nseg):
            u = i / nseg; a = 2 * math.pi * u
            r = r0
            if r0 > 1e-5:
                r += 0.00025 * math.cos(8 * a)                # lengthwise ridges
                r += 0.0011 * wart_field(u, t) * min(1.0, r0 / (R * 0.8))
            row.append(bm.verts.new((bend + r * math.cos(a), r * math.sin(a), z)))
        rows.append(row)
    bm.verts.ensure_lookup_table()
    for j in range(nz):
        for i in range(nseg):
            i2 = (i + 1) % nseg
            f = bm.faces.new((rows[j][i], rows[j][i2], rows[j + 1][i2], rows[j + 1][i]))
            uvs = [(i / nseg, j / nz), ((i + 1) / nseg, j / nz), ((i + 1) / nseg, (j + 1) / nz), (i / nseg, (j + 1) / nz)]
            for lp, uv in zip(f.loops, uvs): lp[uvl].uv = uv
    bmesh.ops.remove_doubles(bm, verts=rows[0] + rows[-1], dist=1e-7)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    body = xk.from_bmesh("Pickle glass", bm, green)

    # lift so the lowest point rests on Z=0 and centre the bend
    zmin = min(v.co.z for v in body.data.vertices)
    for v in body.data.vertices: v.co.z -= zmin
    xs = [v.co.x for v in body.data.vertices]
    cx = (max(xs) + min(xs)) / 2
    for v in body.data.vertices: v.co.x -= cx
    top = max(v.co.z for v in body.data.vertices)
    topx = -cx

    # glass neck + crimped cap + loop at the stem end
    xk.lathe("Neck", [(0.0034, top - 0.003), (0.0032, top + 0.002), (0, top + 0.002)], green, segments=48).location.x = topx
    z0 = top - 0.0025
    cap = xk.lathe("Cap", [(0.0050, z0), (0.0048, z0 + 0.0045), (0.0043, z0 + 0.0068),
                           (0.0018, z0 + 0.0080), (0, z0 + 0.0080)], capm, segments=80)
    for v in cap.data.vertices:
        a = math.atan2(v.co.y, v.co.x); r = math.hypot(v.co.x, v.co.y)
        if r > 0.0025:
            k = 1 + 0.08 * max(0, math.cos(a * 10)) * max(0.0, 1 - (v.co.z - z0) / 0.0068)
            v.co.x *= k; v.co.y *= k
    cap.location.x = topx
    zt = z0 + 0.0080
    loop = xk.tube("Cap loop", [(-0.0017, 0, zt - 0.001), (-0.0022, 0, zt + 0.0022), (0, 0, zt + 0.0048),
                                (0.0022, 0, zt + 0.0022), (0.0017, 0, zt - 0.001)], 0.00042, capm)
    loop.location.x = topx
