"""Tabletop decorated fir (~90 cm incl. star) in a burlap-wrapped pot.
Real construction: central trunk pole, branch whorls of 4-7 flat fir fronds (main stem + alternating
side branchlets), two-ranked needles ~18 mm long, branches shortening towards a leader. Glass baubles
hang on wire hooks from branch tips; a faceted gold star sits on the leader. The pot is a burlap sack
gathered at the neck with a jute twine tie, the fabric fanning out in pleats above the tie."""
import math, bpy
import numpy as np
from mathutils import Vector
import xk

META = dict(name="Tabletop Christmas Tree", category="Trees & Greenery",
            real_size="~91 cm tall incl. star, ~52 cm wide; pot 23 cm dia x 20 cm",
            description="Decorated 3 ft tabletop fir in a burlap-sack pot tied with jute: whorled branch tiers with "
                        "side branchlets and two-ranked needles, 60 mm glass baubles on wire hooks and a gold star.",
            reference="3 ft 'tree in burlap base' tabletop firs (National Tree Co./Puleo class, ~36 in x 20 in) "
                      "and real Fraser/Nordmann fir branch structure")

RNG = np.random.default_rng(2024)


# ------------------------------------------------------------------ helpers
def _mesh(name, verts, faces, m=None, cols=None, uvs=None, smooth=True):
    me = bpy.data.meshes.new(name)
    verts = np.asarray(verts, dtype=np.float32)
    me.vertices.add(len(verts)); me.vertices.foreach_set("co", verts.ravel())
    faces = list(faces)
    sizes = np.array([len(f) for f in faces], dtype=np.int32)
    me.loops.add(int(sizes.sum()))
    me.loops.foreach_set("vertex_index", np.fromiter((i for f in faces for i in f), dtype=np.int32, count=int(sizes.sum())))
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.r_[0, np.cumsum(sizes)[:-1]].astype(np.int32))
    me.polygons.foreach_set("loop_total", sizes)
    me.update(); me.validate()
    if cols is not None:
        ca = me.color_attributes.new("Color", 'FLOAT_COLOR', 'POINT')
        ca.data.foreach_set("color", np.ascontiguousarray(cols, dtype=np.float32).ravel())
    if uvs is not None:
        uv = me.uv_layers.new(name="UVMap")
        li = np.zeros(len(me.loops), dtype=np.int32); me.loops.foreach_get("vertex_index", li)
        uv.data.foreach_set("uv", np.ascontiguousarray(np.asarray(uvs)[li], dtype=np.float32).ravel())
    o = xk.link(bpy.data.objects.new(name, me))
    me.polygons.foreach_set("use_smooth", np.full(len(faces), smooth, dtype=bool))
    if m: xk.assign(o, m)
    return o


def _vcol_mat(name, rough=0.6, sheen=0.0, coat=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; b = nt.nodes.get("Principled BSDF")
    a = nt.nodes.new("ShaderNodeVertexColor"); a.layer_name = "Color"
    nt.links.new(a.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = rough
    if sheen: b.inputs["Sheen Weight"].default_value = sheen
    if coat: b.inputs["Coat Weight"].default_value = coat
    return m


def _norm(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def _burlap_tex(n=512, threads=48, seed=5):
    rng = np.random.default_rng(seed)
    x = np.arange(n); cell = n / threads
    ix = (x // cell).astype(int); fx = (x % cell) / cell
    tw_w = 0.85 + 0.3 * rng.random(threads); tw_h = 0.85 + 0.3 * rng.random(threads)   # uneven jute yarn
    IX, IY = np.meshgrid(ix, ix); FX, FY = np.meshgrid(fx, fx)
    over = (IX + IY) % 2 == 0
    prof_v = np.clip(np.sin(np.pi * FX) * tw_w[IX], 0, 1)    # vertical yarn across x
    prof_h = np.clip(np.sin(np.pi * FY) * tw_h[IY], 0, 1)
    top = np.where(over, prof_v, prof_h); other = np.where(over, prof_h, prof_v)
    lum = np.maximum(top, other * 0.75)
    gap = lum < 0.18
    base = np.array([0.42, 0.29, 0.15])
    tone = 0.85 + 0.25 * rng.random((threads, threads))[IY, IX]
    img = np.zeros((n, n, 4), np.float32)
    img[..., :3] = base * (0.35 + 0.75 * lum[..., None]) * tone[..., None]
    img[gap, :3] = base * 0.12
    img[..., 3] = 1
    return img


# ------------------------------------------------------------------ foliage
def _frame(T, up=np.array([0, 0, 1.0])):
    side = _norm(np.cross(up, T))
    side[np.linalg.norm(side, axis=1) < 1e-6] = [1, 0, 0]
    nrm = _norm(np.cross(T, side))
    return side, nrm


def _stem_tube(P, r0, r1, sides=4):
    P = np.asarray(P)
    T = _norm(np.gradient(P, axis=0))
    side, nrm = _frame(T)
    rad = np.linspace(r0, r1, len(P))
    V = []
    for q in range(sides):
        a = 2 * math.pi * q / sides + math.pi / 4
        V.append(P + (side * math.cos(a) + nrm * math.sin(a)) * rad[:, None])
    V = np.stack(V, 1).reshape(-1, 3)
    F = []
    for j in range(len(P) - 1):
        for q in range(sides):
            q2 = (q + 1) % sides
            F.append((j * sides + q, j * sides + q2, (j + 1) * sides + q2, (j + 1) * sides + q))
    F.append(tuple(range((len(P) - 1) * sides + sides - 1, (len(P) - 1) * sides - 1, -1)))
    return V, F


def _needles_on(P, spacing, length, young):
    """Two-ranked fir needles along polyline P: pairs flaring sideways & up, plus sparse top needles."""
    P = np.asarray(P)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    s = np.arange(spacing * 0.5, d[-1], spacing)
    if len(s) == 0: return None
    pts = np.stack([np.interp(s, d, P[:, k]) for k in range(3)], 1)
    T = np.stack([np.interp(s, d, np.gradient(P, axis=0)[:, k]) for k in range(3)], 1); T = _norm(T)
    side, nrm = _frame(T)
    frac = s / d[-1]
    L = length * (1 - 0.45 * frac ** 3)          # shorter needles towards the bud at the tip
    dirs, bases, lens, tipf = [], [], [], []
    for sg in (-1, 1):
        beta = np.radians(62 + RNG.normal(0, 6, len(s)))
        gam = np.radians(18 + RNG.normal(0, 7, len(s)))
        dv = _norm(np.cos(beta)[:, None] * T + sg * np.sin(beta)[:, None] * side + np.tan(gam)[:, None] * nrm)
        dirs.append(dv); bases.append(pts); lens.append(L * RNG.uniform(0.85, 1.1, len(s))); tipf.append(frac)
    k = RNG.random(len(s)) < 0.45                  # upper-row needles laid forward over the twig
    if k.any():
        dv = _norm(0.75 * T[k] + 0.55 * nrm[k] + RNG.normal(0, 0.25, (k.sum(), 1)) * side[k])
        dirs.append(dv); bases.append(pts[k]); lens.append(L[k] * 0.8); tipf.append(frac[k])
    return np.concatenate(dirs), np.concatenate(bases), np.concatenate(lens), np.concatenate(tipf)


def _needle_mesh(D, B, L, tipf, young_mask):
    n = len(D)
    up = np.array([0, 0, 1.0])
    w = _norm(np.cross(D, up)); w[np.linalg.norm(w, axis=1) < 1e-6] = [1, 0, 0]
    t = _norm(np.cross(w, D))
    hw, ht = 0.00068, 0.00032
    v0 = B + w * hw - t * ht; v1 = B - w * hw - t * ht; v2 = B + t * ht
    v3 = B + D * L[:, None]
    V = np.stack([v0, v1, v2, v3], 1).reshape(-1, 3)
    base = np.arange(n) * 4
    F = np.stack([np.stack([base, base + 1, base + 3], 1), np.stack([base + 1, base + 2, base + 3], 1),
                  np.stack([base + 2, base, base + 3], 1), np.stack([base, base + 2, base + 1], 1)], 1).reshape(-1, 3)
    # colour: dark fir green, silvery-blue underside hint, fresh lighter green near branch tips
    dark = np.array([0.010, 0.040, 0.016]); mid = np.array([0.018, 0.070, 0.024]); fresh = np.array([0.05, 0.13, 0.035])
    tone = RNG.random(n)
    c = dark + (mid - dark) * tone[:, None]
    yk = np.clip((tipf - 0.75) / 0.25, 0, 1) * young_mask
    c = c * (1 - yk[:, None]) + fresh * yk[:, None]
    C = np.repeat(np.c_[c, np.ones(n)], 4, axis=0)
    C.reshape(n, 4, 4)[:, 3, :3] *= 1.25            # tips slightly lighter
    C.reshape(n, 4, 4)[:, 2, :3] *= 0.8
    return V, F, C


def build():
    # ---------------- burlap sack pot
    burlap = xk.image_mat("Burlap jute", _burlap_tex(), rough=0.95)
    seg = 160
    prof = [(0.0, 0.0), (0.098, 0.0), (0.110, 0.006), (0.115, 0.03), (0.116, 0.08), (0.113, 0.13), (0.100, 0.165),
            (0.075, 0.185), (0.058, 0.196), (0.056, 0.203), (0.066, 0.215), (0.082, 0.232), (0.092, 0.245),
            (0.091, 0.249), (0.080, 0.243), (0.060, 0.228), (0.035, 0.214), (0.016, 0.208)]
    prof = np.array(prof)
    dl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]
    # resample for smoother pleats
    t = np.linspace(0, dl[-1], 70)
    pr = np.interp(t, dl, prof[:, 0]); pz = np.interp(t, dl, prof[:, 1])
    th = np.linspace(0, 2 * math.pi, seg + 1)
    ph = RNG.uniform(0, 6.3, 4)
    pleat = (0.55 * np.sin(14 * th + ph[0]) + 0.3 * np.sin(23 * th + ph[1]) + 0.25 * np.sin(9 * th + ph[2]))
    V, UV = [], []
    for j in range(len(t)):
        zn = pz[j]
        gather = np.clip((zn - 0.14) / 0.06, 0, 1)          # pleats strongest where gathered at the neck
        A = 0.012 * (0.15 + gather) if pr[j] > 0.01 else 0
        A = A * (0.5 if zn < 0.05 else 1)
        rr = pr[j] + A * pleat
        zz = zn + (0.008 * gather * np.sin(7 * th + ph[3]) if zn > 0.21 else 0)   # wavy top edge
        V.append(np.c_[rr * np.cos(th), rr * np.sin(th), np.full(seg + 1, zz)])
        UV.append(np.c_[th / (2 * math.pi) * 15.0, np.full(seg + 1, t[j] / 0.048)])
    V = np.concatenate(V); UV = np.concatenate(UV)
    W = seg + 1
    F = [(j * W + i, j * W + i + 1, (j + 1) * W + i + 1, (j + 1) * W + i) for j in range(len(t) - 1) for i in range(seg)]
    sack = _mesh("Burlap_sack", V, F, burlap, uvs=UV)
    import bmesh
    bm = bmesh.new(); bm.from_mesh(sack.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(sack.data); bm.free()

    # jute twine: two wraps round the gathered neck + reef knot with tails
    jute = xk.mat("Jute twine", (0.36, 0.25, 0.12), rough=0.95, sheen=0.3)
    for k, zt in enumerate((0.197, 0.2025)):
        pts = []
        for i in range(48):
            a = 2 * math.pi * i / 48
            r = 0.058 + 0.0045 + 0.012 * 0.6 * max(0, (0.55 * math.sin(14 * a + ph[0]) + 0.3 * math.sin(23 * a + ph[1]) + 0.25 * math.sin(9 * a + ph[2])))
            pts.append((r * math.cos(a), r * math.sin(a), zt))
        xk.tube(f"Twine_wrap{k}", pts, 0.0019, jute, res=3, bevel_res=2, closed=True)
    kx, ky = 0.0, -0.073
    xk.prim("uv_sphere", "Twine_knot", jute, loc=(kx, ky, 0.200), scale=(1.3, 0.8, 1), radius=0.006, segments=16, ring_count=10)
    xk.tube("Twine_tail1", [(kx - 0.003, ky - 0.004, 0.199), (kx - 0.012, ky - 0.012, 0.18), (kx - 0.014, ky - 0.020, 0.15),
                            (kx - 0.01, ky - 0.028, 0.125)], 0.0019, jute, res=6, bevel_res=2)
    xk.tube("Twine_tail2", [(kx + 0.003, ky - 0.004, 0.199), (kx + 0.010, ky - 0.014, 0.182), (kx + 0.02, ky - 0.024, 0.16),
                            (kx + 0.026, ky - 0.029, 0.14)], 0.0019, jute, res=6, bevel_res=2)

    # ---------------- trunk pole
    bark = xk.mat("Trunk bark", (0.10, 0.06, 0.035), rough=0.85)
    ZT0, ZTOP = 0.205, 0.835
    xk.lathe("Trunk", [(0.0, ZT0 - 0.01), (0.0135, ZT0 - 0.01), (0.012, ZT0 + 0.1), (0.008, 0.6), (0.0035, ZTOP - 0.03),
                       (0.0022, ZTOP), (0, ZTOP + 0.002)], bark, segments=16)

    # ---------------- branches
    Vs, Fs, Cs = [], [], []; voff = 0
    ND, NB, NL, NT, NY = [], [], [], [], []
    stem_col = np.array([0.075, 0.05, 0.025])
    tips = []
    whorls = 12
    zw = np.linspace(0.255, 0.78, whorls)
    for wi, z in enumerate(zw):
        h = (z - zw[0]) / (zw[-1] - zw[0])
        Lb = 0.255 * (1 - h) ** 0.95 + 0.045
        nb = int(round(7 - 3 * h))
        rot0 = RNG.uniform(0, 6.3)
        rt = 0.012 - 0.008 * h
        for bi in range(nb):
            phi = rot0 + 2 * math.pi * bi / nb + RNG.normal(0, 0.15)
            L = Lb * RNG.uniform(0.9, 1.08)
            ex = np.array([math.cos(phi), math.sin(phi), 0]); ey = np.array([-math.sin(phi), math.cos(phi), 0]); ez = np.array([0, 0, 1.0])
            rise = 0.10 + 0.25 * h                      # upper branches angle upward more
            sag = 0.16 * (1 - h)
            ss = np.linspace(0, 1, 9)
            def mpt(s, lat=0.0):
                return (ex * (rt + L * s)[..., None] + ey * lat + ez * (z + L * (rise * s - sag * s ** 2))[..., None])
            P = mpt(ss) + ey * (0.012 * np.sin(ss * 3 + bi))[:, None]
            v, f = _stem_tube(P, 0.0032 - 0.0015 * h, 0.0009)
            Vs.append(v); Fs.append(np.array(f, dtype=object)); Cs.append(np.tile(stem_col, (len(v), 1)));
            Fs[-1] = [tuple(i + voff for i in ff) for ff in f]; voff += len(v)
            r = _needles_on(P, 0.0036, 0.019, True)
            if r: ND.append(r[0]); NB.append(r[1]); NL.append(r[2]); NT.append(r[3]); NY.append(np.ones(len(r[0])))
            tips.append((P[-2], phi, h))
            # alternating side branchlets in the plane of the frond
            nside = max(2, int(L / 0.028))
            for k in range(nside):
                s0 = 0.12 + 0.72 * k / max(1, nside - 1)
                sg = 1 if k % 2 == 0 else -1
                base = np.interp(s0, ss, np.arange(9))
                i0 = int(base); fr = base - i0
                b0 = P[i0] * (1 - fr) + P[min(i0 + 1, 8)] * fr
                Tm = _norm(P[min(i0 + 1, 8)] - P[i0])
                sd = _norm(np.cross(ez, Tm))
                ln = (0.42 * L * (1 - s0) + 0.025) * RNG.uniform(0.85, 1.1)
                dvec = _norm(Tm * 0.75 + sd * sg * 0.7)
                q = np.linspace(0, 1, 4)
                Q = b0 + dvec * (ln * q)[:, None] + ez * (ln * (0.10 * q - 0.12 * q ** 2) + 0.02 * ln * q)[:, None]
                v, f = _stem_tube(Q, 0.0013, 0.0006, sides=3)
                Vs.append(v); Cs.append(np.tile(stem_col, (len(v), 1)))
                Fs[-1:] = Fs[-1:]
                Fs.append([tuple(i + voff for i in ff) for ff in f]); voff += len(v)
                r = _needles_on(Q, 0.0042, 0.017, True)
                if r: ND.append(r[0]); NB.append(r[1]); NL.append(r[2]); NT.append(r[3]); NY.append(np.ones(len(r[0])))
    # leader with its own needles
    Ld = np.array([[0, 0, zw[-1]], [0.001, 0, 0.80], [0, 0.001, ZTOP + 0.015]])
    r = _needles_on(np.array([Ld[0], (Ld[0] + Ld[2]) / 2, Ld[2]]), 0.004, 0.016, True)
    if r:
        ND.append(r[0]); NB.append(r[1]); NL.append(r[2]); NT.append(r[3]); NY.append(np.ones(len(r[0])))
    stemsV = np.concatenate(Vs); stemsF = [f for ff in Fs for f in ff]; stemsC = np.c_[np.concatenate(Cs), np.ones(len(stemsV))]
    D = np.concatenate(ND); B = np.concatenate(NB); L = np.concatenate(NL); TF = np.concatenate(NT); Y = np.concatenate(NY)
    Vn, Fn, Cn = _needle_mesh(D, B, L, TF, Y * (RNG.random(len(D)) < 0.7))
    allV = np.concatenate([stemsV, Vn]); allC = np.concatenate([stemsC, Cn])
    allF = stemsF + [tuple(int(i) + len(stemsV) for i in f) for f in Fn]
    fol = _vcol_mat("Fir foliage", rough=0.55, sheen=0.15)
    _mesh("Fir_foliage", allV, allF, fol, cols=allC, smooth=False)

    # ---------------- glass baubles on wire hooks
    glass = {"red": xk.mat("Bauble red gloss", (0.45, 0.012, 0.02), rough=0.08, metal=0.3, coat=1.0),
             "gold": xk.mat("Bauble gold satin", (0.75, 0.52, 0.18), rough=0.3, metal=1.0),
             "cream": xk.mat("Bauble cream matte", (0.75, 0.70, 0.58), rough=0.55, coat=0.3)}
    capm = xk.mat("Bauble cap", (0.80, 0.66, 0.38), rough=0.3, metal=1.0)
    hook = xk.mat("Hook wire", (0.6, 0.6, 0.58), rough=0.3, metal=1.0)
    srcs = {}
    for nm, m in glass.items():
        R = 0.03
        pr = [(0, 0)] + [(R * math.cos(-math.pi / 2 + math.pi * i / 32 * 0.95), R + R * math.sin(-math.pi / 2 + math.pi * i / 32 * 0.95)) for i in range(1, 33)]
        top = pr[-1][1]; pr += [(0.0065, top + 0.003), (0, top + 0.003)]
        srcs[nm] = xk.lathe("_b_" + nm, pr, m, segments=40)
    cap = xk.lathe("_cap", [(0.0085, 0.057), (0.0085, 0.0625), (0.0045, 0.064), (0, 0.064)], capm, segments=24)
    # pick well-spread branch tips (not the top 2 whorls), favour every tier & all directions
    cand = [t for t in tips if t[2] < 0.8]
    order = RNG.permutation(len(cand))
    chosen = []
    for i in order:
        p, phi, h = cand[i]
        if all(np.linalg.norm(p - c[0]) > 0.11 for c in chosen):
            chosen.append(cand[i])
        if len(chosen) >= 20: break
    names = list(srcs)
    for n, (p, phi, h) in enumerate(chosen):
        hang = 0.022
        top = np.array(p) + np.array([0, 0, -0.004])
        bz = top[2] - hang - 0.064
        b = np.array([top[0], top[1], bz])
        nm = names[n % 3]
        xk.dup(srcs[nm], loc=tuple(b), rot=(0, 0, RNG.uniform(0, 6.3)))
        xk.dup(cap, loc=tuple(b))
        # S-hook: loop through cap, straight shank, hook over the twig
        xk.tube(f"Hook{n}", [(b[0], b[1], bz + 0.0638), (b[0] + 0.002, b[1], bz + 0.067), (b[0], b[1], bz + 0.072),
                             (top[0], top[1], top[2] - 0.004), (top[0] + 0.003, top[1], top[2] + 0.0035),
                             (top[0] + 0.006, top[1], top[2] - 0.001)], 0.0005, hook, res=4, bevel_res=1)
    for o in list(srcs.values()) + [cap]:
        bpy.data.objects.remove(o)

    # ---------------- faceted 3-D star topper on a collar tube
    gold = xk.mat("Star gold", (0.85, 0.62, 0.22), rough=0.22, metal=1.0)
    zc = ZTOP + 0.055
    R1, R2, T = 0.048, 0.020, 0.010
    verts = [(0, -T, 0), (0, T, 0)]
    for i in range(10):
        a = math.pi / 2 + i * math.pi / 5
        r = R1 if i % 2 == 0 else R2
        verts.append((r * math.cos(a), 0, r * math.sin(a)))
    faces = []
    for i in range(10):
        j = (i + 1) % 10
        faces.append((0, 2 + j, 2 + i)); faces.append((1, 2 + i, 2 + j))
    sv = [(x, y, z + zc) for (x, y, z) in verts]
    st = _mesh("Star", sv, faces, gold, smooth=False)
    xk.bevel(st, width=0.0012, segments=2, angle=20)
    xk.lathe("Star_collar", [(0.0045, ZTOP - 0.035), (0.006, ZTOP - 0.035), (0.0055, zc - R2 * 0.9),
                             (0.0035, zc - R2 * 0.9), (0.003, ZTOP - 0.035)], gold, segments=16)
