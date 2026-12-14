"""Folded red/green tartan wool throw with twisted fringe on both short ends.
Reference: typical lambswool/wool tartan throw 130 x 170 cm (+ ~8 cm fringe), ~3 mm thick 2/2 twill,
displayed folded in thirds across the width (43 cm) then accordion-folded in four along the length (~43 cm)."""
import math
import numpy as np
import bpy
import xk

META = dict(name="Plaid Throw Blanket", category="Cosy Home",
            real_size="unfolded 130 x 170 cm + 8 cm fringe; folded stack approx. 44 x 44 x 4.9 cm (52 cm deep incl. fringe)",
            description="Brushed wool throw in a red tartan with dark-green blocks, black and gold overchecks, woven as a 2/2 twill. Folded in thirds then accordion-folded, with soft rounded folds and twisted fringes on both ends - one end draped over the front edge, the other lying on the surface.",
            reference="Standard 130 x 170/180 cm tartan wool and lambswool throws (e.g. Scottish mill throws, Dunelm/Mango fringed check blankets); ~3 mm cloth, 6-9 cm twisted fringe")

# ---------------------------------------------------------------- tartan texture
COL = dict(R=(0.42, 0.018, 0.022), G=(0.018, 0.105, 0.045), K=(0.012, 0.012, 0.014), Y=(0.70, 0.52, 0.12))
SETT = [("R", 56), ("G", 22), ("K", 4), ("G", 22), ("R", 8), ("Y", 2), ("R", 8), ("K", 10)]
SETT_M = 0.16          # one full (mirrored) repeat in metres

def sett_threads():
    half = []
    for c, n in SETT: half += [c] * n
    return half + half[::-1]

def tartan_image(px=2):
    th = sett_threads(); n = len(th)
    cols = np.array([COL[c] for c in th], np.float32)
    i, j = np.mgrid[0:n, 0:n]
    twill = ((i + j) // 2) % 2 == 0           # 2/2 twill: warp or weft on top
    warp = cols[j]; weft = cols[i]
    img = np.where(twill[..., None], warp, weft)
    img = np.repeat(np.repeat(img, px, 0), px, 1)
    rng = np.random.default_rng(4)
    # brushed wool: soften (blur) + fibre noise
    k = img.copy()
    for sh in ((1, 0), (-1, 0), (0, 1), (0, -1)): k += np.roll(img, sh, (0, 1))
    img = k / 5
    img *= (0.9 + 0.2 * rng.random(img.shape[:2]))[..., None]
    out = np.ones(img.shape[:2] + (4,), np.float32); out[..., :3] = img
    return out

def fringe_color_at(y_m):
    th = sett_threads(); n = len(th)
    idx = int((y_m / SETT_M) * n) % n
    return th[idx]

# ---------------------------------------------------------------- mesh helper
def grid_mesh(name, P, UV, m=None):
    nr, nc = P.shape[:2]
    idx = np.arange(nr * nc).reshape(nr, nc)
    a = idx[:-1, :-1].ravel(); b = idx[:-1, 1:].ravel(); c = idx[1:, 1:].ravel(); d = idx[1:, :-1].ravel()
    faces = np.stack([a, b, c, d], 1).tolist()
    me = bpy.data.meshes.new(name)
    me.from_pydata(P.reshape(-1, 3).tolist(), [], faces)
    uvl = me.uv_layers.new(name="UVMap")
    vi = np.zeros(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", vi)
    uvl.data.foreach_set("uv", UV.reshape(-1, 2)[vi].ravel().astype(np.float32))
    me.update()
    o = xk.link(bpy.data.objects.new(name, me))
    xk.shade_smooth(o)
    if m: xk.assign(o, m)
    return o

# ---------------------------------------------------------------- build
def build():
    L = 0.43; W = 0.433; NL = 4
    T = 0.0100                 # 3 plies of ~3 mm cloth per layer
    P_ = 0.0118                # layer pitch (gap of 1.8 mm between layers)
    r = P_ / 2
    xc = L / 2 - r
    # centreline path (x, z, s-normal) : layer 0 front->back, fold, layer1 back->front, ...
    path = []
    ns, na = 50, 16
    for k in range(NL):
        z = T / 2 + k * P_
        d = -1 if k % 2 == 0 else 1          # direction of travel in x
        x0 = xc * (1 if k % 2 == 0 else -1)
        if k == 0: x0 = L / 2 - 0.004
        x1 = -x0 if k not in (NL - 1,) else L / 2 - 0.004
        if k == NL - 1: x1 = L / 2 - 0.004
        else: x1 = xc * d
        for i in range(ns):
            t = i / (ns - 1)
            if i == ns - 1 and k < NL - 1: continue
            path.append((x0 + (x1 - x0) * t, z, 1.0 if (0.08 < t < 0.92) else 0.0, k))
        if k < NL - 1:
            cx = x1; cz = z + r
            for i in range(na):
                a = -math.pi / 2 + math.pi * i / na
                if d > 0: px = cx + r * math.cos(a)
                else: px = cx - r * math.cos(a)
                path.append((px, cz + r * math.sin(a), 0.0, k))
    path = np.array(path, np.float32)
    seg = np.r_[0, np.cumsum(np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1])))]
    nc = 48
    ys = np.linspace(-W / 2, W / 2, nc)
    nr = len(path)
    P = np.zeros((nr, nc, 3), np.float32); UV = np.zeros((nr, nc, 2), np.float32)
    rng = np.random.default_rng(11)
    ph = rng.random(8) * 6.28
    for i in range(nr):
        x, z, flat, k = path[i]
        s = seg[i]
        # soft cloth: gentle ripples on the flat runs, more relaxed on the top layer
        amp = (0.0011 + 0.0011 * (k == NL - 1)) * flat
        dz = amp * (np.sin(x / 0.11 * 6.28 + ph[int(k)]) * np.cos(ys / W * 2.4 + ph[int(k) + 2]) + 0.6)
        dz = dz * (1 - (np.abs(ys) / (W / 2)) ** 6) if flat else dz
        # layers not perfectly squared: small y drift along the length
        yoff = 0.0035 * math.sin(s * 2.1 + ph[5]) + 0.002 * math.sin(s * 5.3)
        # top layer relaxes and droops a touch at its free edge
        P[i, :, 0] = x; P[i, :, 1] = ys + yoff; P[i, :, 2] = z + dz
        UV[i, :, 0] = s / SETT_M; UV[i, :, 1] = (ys + W / 2) / SETT_M
    # a 3-ply stack: the width-folded edges round over (soft rolled sides)
    wool = xk.image_mat("Tartan wool", tartan_image(), rough=0.95)
    wool.node_tree.nodes["Principled BSDF"].inputs["Sheen Weight"].default_value = 0.12
    o = grid_mesh("Throw", P, UV, wool)
    sd = o.modifiers.new("Solid", 'SOLIDIFY'); sd.thickness = T; sd.offset = 0.0; sd.use_even_offset = True
    xk.bevel(o, width=0.003, segments=2, angle=50)

    # ---- fringe: twisted tassels, ~1 cm spacing, coloured by the warp stripe they continue
    fmats = {c: xk.mat("Fringe " + c, COL[c], rough=0.95, sheen=0.12) for c in COL}
    ntas = 40
    ztop = T / 2 + (NL - 1) * P_
    end_y_top = ys + 0.0035 * math.sin(seg[-1] * 2.1 + ph[5]) + 0.002 * math.sin(seg[-1] * 5.3)
    for j in range(ntas):
        yy = -W / 2 + 0.006 + (W - 0.012) * j / (ntas - 1)
        col = fringe_color_at(yy + W / 2)
        jit = rng.uniform(-0.003, 0.003, 6)
        x0 = L / 2 - 0.006
        # top end: over the front fold, down the face, kinks out onto the surface below
        lean = 0.004 * math.sin(j * 1.7)
        pts = [(x0, yy, ztop + 0.002), (x0 + 0.010, yy + lean * 0.3, ztop + 0.001),
               (L / 2 + 0.010 + jit[0] * 0.5, yy + lean, ztop - 0.016),
               (L / 2 + 0.011 + jit[1] * 0.5, yy + lean * 1.3, 0.012),
               (L / 2 + 0.022 + jit[2], yy + lean * 1.6 + jit[3], 0.0056),
               (L / 2 + 0.042 + jit[4], yy + lean * 1.8 + jit[5], 0.0052)]
        t = xk.tube(f"Fringe_top_{j}", pts, 0.0016, fmats[col], res=5, bevel_res=1)
        # bottom end: lies flat on the surface, fanning out
        x0b = L / 2 - 0.006
        pb = [(x0b, yy, 0.0018), (L / 2 + 0.02, yy + jit[0], 0.0017),
              (L / 2 + 0.05, yy + jit[1] * 2 + lean, 0.0017), (L / 2 + 0.076 + jit[2] * 2, yy + jit[3] * 3 + lean * 2, 0.0017)]
        pb = [(p[0], p[1] + 0.0, p[2]) for p in pb]
        xk.tube(f"Fringe_bot_{j}", pb, 0.0016, fmats[col], res=4, bevel_res=1)
