"""Mantel garland swag, 6 ft (1.83 m) of Eastern white pine on a wire rope, ~24 cm thick.
Hung from two mantel hooks: one shallow swag between them and short tails dropping at each end.
Soft 5-needle fascicles (white pine), a wired red ribbon with gold edges spiralling through,
a 35-bulb warm-white mini-light string on green twisted wire and long white-pine cones."""
import math, random, os, importlib.util
import numpy as np
from mathutils import Vector
import xk

_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evergreen-wreath.py")
_s = importlib.util.spec_from_file_location("evergreen_wreath_helpers", _p)
H = importlib.util.module_from_spec(_s); _s.loader.exec_module(H)
V = H.V

META = dict(name="Pine Garland Swag", category="Wreaths & Garlands",
            real_size="1.83 m (6 ft) garland, ~24 cm thick; 1.2 m swag span, ~1.5 m overall width",
            description="Mantel-length white pine garland hung in a swag with dropped tails, wired red-and-gold ribbon, "
                        "warm mini lights and long white-pine cones.",
            reference="6 ft x 9-10 in pine mantel garland with ~35 warm-white mini lights; Eastern white pine "
                      "(5 needles per bundle, 7-12 cm), 2.5 in wired ribbon, 10-15 cm white-pine cones")

def centreline(n=240):
    """Tail L (bottom->hook) + catenary swag + tail R (hook->bottom), in the XZ plane (front = -Y)."""
    H0 = 0.40; span = 0.60; sag = 0.21
    a = 0.6  # catenary shape parameter (relative)
    pts = []
    # left tail: hangs a little outward/curved
    for i in range(20):
        t = i / 20
        pts.append(V(-span - 0.06 * (1 - t) ** 2 - 0.02 * math.sin(t * math.pi), 0, H0 - 0.27 * (1 - t)))
    ch = math.cosh(1 / a)
    for i in range(80):
        x = -1 + 2 * i / 79
        z = H0 - sag * (ch - math.cosh(x / a)) / (ch - 1)
        pts.append(V(span * x, 0, z + 0.03 * (1 - x * x) ** 0.5 * 0))
    for i in range(1, 21):
        t = i / 20
        pts.append(V(span + 0.06 * t ** 2 + 0.02 * math.sin(t * math.pi), 0, H0 - 0.27 * t))
    # resample evenly
    out = [p for p, T, f in H._resample(pts, 0.01)]
    return out

def frame(pts, i):
    T = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
    Y = V(0, 1, 0); U = T.cross(Y).normalized()  # in-plane normal
    return T, U, Y

def ribbon_texture():
    h, w = 64, 128
    img = np.zeros((h, w, 4), np.float32); img[..., 3] = 1
    v = (np.arange(h) / (h - 1))[:, None]
    red = np.array([0.36, 0.012, 0.02]); gold = np.array([0.75, 0.52, 0.16])
    rng = np.random.default_rng(3)
    weave = 0.92 + 0.08 * ((np.arange(w)[None, :] + np.arange(h)[:, None]) % 2)
    img[..., :3] = red * weave[..., None]
    edge = (v < 0.07) | (v > 0.93)
    img[..., :3] = np.where(edge[..., None], gold * (0.9 + 0.1 * rng.random((h, w, 1))), img[..., :3])
    thin = ((v > 0.10) & (v < 0.12)) | ((v > 0.88) & (v < 0.90))
    img[..., :3] = np.where(thin[..., None], gold * 0.8, img[..., :3])
    return img

def build():
    rng = random.Random(6)
    C = centreline()
    zmin = min(p.z for p in C) - 0.12
    C = [p - V(0, 0, zmin) for p in C]
    n = len(C)

    # --- wire rope core (two twisted brown-wrapped wires) the tufts are wound onto
    core = H.MeshBatch(); twig_m = xk.mat("Garland core wire", (0.10, 0.07, 0.04), rough=0.8)
    for ph0 in (0, math.pi):
        pts = []
        for i in range(n):
            T, U, Y = frame(C, i); a = ph0 + i * 0.01 * 2 * math.pi / 0.025
            pts.append(C[i] + (U * math.cos(a) + Y * math.sin(a)) * 0.0025)
        H.twig(core, pts, [0.0018] * n, 0, sides=5)
    core.build("Wire core", [twig_m])

    # --- white pine tufts radiating round the rope, tips raking along the run
    pm = [xk.mat("Pine twig", (0.12, 0.075, 0.04), rough=0.8),
          xk.mat("White pine needle", (0.008, 0.050, 0.022), rough=0.5),
          xk.mat("White pine needle blue", (0.016, 0.065, 0.045), rough=0.45),
          xk.mat("White pine needle dark", (0.005, 0.032, 0.012), rough=0.5)]
    g = H.MeshBatch()
    step = 2  # every 2 cm
    for i in range(0, n, step):
        T, U, Y = frame(C, i)
        for k in range(4):
            a = rng.uniform(0, 2 * math.pi) if k else (i * 1.3)
            rad = U * math.cos(a) + Y * math.sin(a)
            if rad.y > 0.6: rad = (rad - Y * 0.8).normalized()   # fewer to the wall side
            dirn = (rad * rng.uniform(0.75, 1.0) + T * rng.uniform(0.25, 0.6) * (1 if i < n / 2 else -1)).normalized()
            H.pine_tuft(g, rng, C[i] + rad * 0.004, dirn, rng.uniform(0.04, 0.06), 0, [1, 2, 3], needle_len=0.095, spacing=0.012)
    g.build("White pine", pm)

    # --- ribbon spiralling through the garland, puffing out between tuck points
    rmat = xk.image_mat("Wired ribbon red gold", ribbon_texture(), rough=0.55)
    rb = H.MeshBatch()
    pts = []; ups = []
    turns_per_m = 1.0 / 0.42
    for i in range(0, n, 1):
        T, U, Y = frame(C, i)
        s = i * 0.01
        a = 2 * math.pi * turns_per_m * s + 1.2
        rr = 0.085 + 0.035 * max(0.0, math.sin(a - 1.0)) ** 2
        rad = U * math.cos(a) + Y * math.sin(a)
        if i > 3 and i < n - 4: pts.append(C[i] + rad * rr)
        else: pts.append(C[i] + rad * 0.05)
        ups.append((T * 0.8 + rad.cross(T) * 0.6).normalized())
    H.ribbon(rb, pts, ups, 0.063, 0.0008, 0, notch_start=True, notch_end=True, cup=0.15, uv_tile=0.12)
    rb.build("Ribbon", [rmat])

    # --- mini light string: green twisted pair spiralling at r~6 cm, 35 bulbs pointing outward
    wire = xk.mat("Light wire green", (0.02, 0.09, 0.03), rough=0.4)
    sock = xk.mat("Bulb socket", (0.025, 0.11, 0.04), rough=0.45)
    bulb = xk.mat("Mini bulb warm", (1.0, 0.75, 0.42), rough=0.15, emit=(1.0, 0.62, 0.26), emit_strength=10)
    L = H.MeshBatch(); wpts = []
    total = (n - 1) * 0.01
    ang = lambda s: 2 * math.pi * s / 0.30 + 0.4
    for i in range(n):
        T, U, Y = frame(C, i); a = ang(i * 0.01)
        wpts.append(C[i] + (U * math.cos(a) + Y * math.sin(a)) * 0.06)
    for ph in (0.0, math.pi):   # twisted pair
        tw = []
        for i in range(n):
            T, U, Y = frame(C, i)
            q = ph + i * 2 * math.pi * 0.01 / 0.02
            off = (U * math.cos(q) + Y * math.sin(q)) * 0.0012
            tw.append(wpts[i] + off)
        H.twig(L, tw, [0.0009] * n, 0, sides=5)
    nb = 35
    for b in range(nb):
        s = 0.03 + (total - 0.06) * b / (nb - 1)
        i = int(round(s / 0.01))
        T, U, Y = frame(C, i); a = ang(i * 0.01)
        out = (U * math.cos(a) + Y * math.sin(a))
        d = (out + T * 0.25).normalized()
        base = wpts[i]
        # socket: short cylinder, bulb: 5 mm conical-dome LED cap
        uu = H._perp(d); ww = d.cross(uu); vs = []; fs = []
        prof = [(0.0035, 0.0), (0.0035, 0.011), (0.0028, 0.012)]
        seg = 10
        for r, z in prof:
            for k in range(seg):
                q = 2 * math.pi * k / seg
                vs.append(base + d * z + (uu * math.cos(q) + ww * math.sin(q)) * r)
        for j in range(2):
            for k in range(seg):
                a0, a1 = j * seg + k, j * seg + (k + 1) % seg
                fs.append((a0, a1, a1 + seg, a0 + seg))
        fs.append(tuple(reversed(range(seg)))); fs.append(tuple(range(2 * seg, 3 * seg)))
        L.add(vs, fs, 1)
        vs = []; fs = []
        bprof = [(0.0026, 0.0115), (0.0026, 0.016), (0.0022, 0.019), (0.0012, 0.0205)]
        for r, z in bprof:
            for k in range(seg):
                q = 2 * math.pi * k / seg
                vs.append(base + d * z + (uu * math.cos(q) + ww * math.sin(q)) * r)
        vs.append(base + d * 0.021)
        for j in range(3):
            for k in range(seg):
                a0, a1 = j * seg + k, j * seg + (k + 1) % seg
                fs.append((a0, a1, a1 + seg, a0 + seg))
        for k in range(seg): fs.append((3 * seg + k, 3 * seg + (k + 1) % seg, 4 * seg))
        fs.append(tuple(reversed(range(seg))))
        L.add(vs, fs, 2)
    L.build("Mini lights", [wire, sock, bulb])

    # --- long white-pine cones: cluster of 3 at the swag low point, 2 at each hook
    cm = H.cone_mats(); c = H.MeshBatch()
    mid = n // 2
    i0 = min(range(n), key=lambda i: abs(C[i].x + 0.60)); i1 = min(range(n), key=lambda i: abs(C[i].x - 0.60))
    spots = [(mid, V(-0.25, -0.5, -1)), (mid, V(0.3, -0.5, -1)), (mid + 4, V(0.05, -1, -0.6)),
             (i0, V(-0.4, -0.6, -1)), (i0 + 3, V(0.2, -0.7, -1)), (i1, V(0.4, -0.6, -1)), (i1 - 3, V(-0.2, -0.7, -1))]
    for idx, d in spots:
        d = d.normalized()
        base = C[idx] + V(0, -0.05, 0) + V(d.x, 0, 0) * 0.02
        # stalk at the top (tied to the rope), cone hanging tip-down
        H.pine_cone(c, rng, base, d, 0.12, 0.042, [0, 1], 2, n_scales=80)
    c.build("Pine cones", cm)
