"""Metallic foil tinsel garland: two-ply twisted core cord with thousands of thin crimped foil strips
radiating all round it (~7.5 cm across), lying on the floor in a loose coil.
Reference: standard unlit metallic foil tinsel garland, 3 in diameter (6-ply, 9-15 ft lengths)."""
import math
import numpy as np
import bpy
import xk

META = dict(name="Tinsel Garland", category="Tree Decor",
            real_size="7.5 cm (3 in) diameter strand, 1.9 m length shown, coiled to 59 x 54 cm",
            description="Gold metallic foil tinsel garland: a twisted two-ply core with dense radiating foil "
                        "strips, loosely coiled on the floor with the strips squashed flat underneath.",
            reference="Common 3 in metallic foil tinsel garlands (e.g. 9 ft x 3 in unlit retail garlands)")

rng = np.random.default_rng(23)
ZC = 0.026            # core height when lying on the floor (strips underneath are squashed)

def path(n):
    """loose floor coil: 1.3 turns of a spiral plus a short loose tail."""
    turns = 1.3
    th = np.linspace(0, 2 * math.pi * turns, n)
    r = 0.275 - 0.135 * th / th[-1]
    x = r * np.cos(th); y = r * np.sin(th)
    # loose tail off the outer end, curving away
    m = n // 6
    s = np.linspace(0.22, 0.01, m)                  # distance back along the tail
    tx = 0.275 + 0.35 * s * s
    ty = -s
    P = np.stack([np.concatenate([tx, x]), np.concatenate([ty, y]), np.zeros(n + m)], 1)
    P[:, 2] = ZC + 0.003 * np.sin(np.linspace(0, 17, n + m))
    # resample by arc length
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    L = np.concatenate([[0], np.cumsum(seg)])
    u = np.linspace(0, L[-1], n)
    Q = np.stack([np.interp(u, L, P[:, k]) for k in range(3)], 1)
    return Q, L[-1]

def frames(P):
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
    N = np.cross(np.array([0, 0, 1.0]), T); N /= np.linalg.norm(N, axis=1, keepdims=True)
    B = np.cross(T, N)
    return T, N, B

def mesh(name, V, F, mats=None, mat_idx=None, smooth=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata(V.tolist(), [], [list(f) for f in F])
    me.validate()
    o = xk.link(bpy.data.objects.new(name, me))
    for m in mats: me.materials.append(m)
    if mat_idx is not None:
        me.polygons.foreach_set("material_index", mat_idx.astype(np.int32))
    if smooth:
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    return o

def build():
    golds = [xk.mat("Foil gold", (1.0, 0.74, 0.32), rough=0.12, metal=1.0),
             xk.mat("Foil gold deep", (0.92, 0.6, 0.2), rough=0.18, metal=1.0),
             xk.mat("Foil gold pale", (1.0, 0.84, 0.5), rough=0.1, metal=1.0)]
    cord = xk.mat("Core cord", (0.7, 0.5, 0.2), rough=0.35, metal=0.9)

    # ---------------- twisted two-ply core ----
    NC = 1100
    P, length = path(NC)
    T, N, B = frames(P)
    s = np.linspace(0, length, NC)
    pitch, off, rc, ns = 0.009, 0.00105, 0.00085, 5
    for k in range(2):
        ph = 2 * math.pi * s / pitch + k * math.pi
        C = P + off * (np.cos(ph)[:, None] * N + np.sin(ph)[:, None] * B)
        a = np.linspace(0, 2 * math.pi, ns, endpoint=False)
        V = (C[:, None, :] + rc * (np.cos(a)[None, :, None] * N[:, None, :] + np.sin(a)[None, :, None] * B[:, None, :])).reshape(-1, 3)
        F = []
        for i in range(NC - 1):
            for j in range(ns):
                F.append((i * ns + j, i * ns + (j + 1) % ns, (i + 1) * ns + (j + 1) % ns, (i + 1) * ns + j))
        V = np.vstack([V, C[0], C[-1]])
        e0, e1 = len(V) - 2, len(V) - 1
        F = [list(f) for f in F]
        for j in range(ns):
            F.append([e0, (j + 1) % ns, j]); F.append([e1, (NC - 1) * ns + j, (NC - 1) * ns + (j + 1) % ns])
        mesh(f"Core{k}", V, F, [cord], smooth=True)

    # ---------------- radiating foil strips ----
    S = 14000
    idx = rng.integers(0, NC, S)
    t, n, b, base = T[idx], N[idx], B[idx], P[idx]
    psi = rng.uniform(0, 2 * math.pi, S)
    d = np.cos(psi)[:, None] * n + np.sin(psi)[:, None] * b
    d = d + rng.normal(0, 0.3, S)[:, None] * t           # strips lean along the strand
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    L = rng.uniform(0.031, 0.038, S)
    p0 = base + d * 0.0014
    tip = p0 + d * L[:, None]
    tip[:, 2] -= rng.uniform(0, 0.004, S)                 # slight droop of the foil
    # strips pressed against the floor lie flat and splay outwards
    low = tip[:, 2] < 0.0009
    if low.any():
        zt = 0.0006 + rng.uniform(0, 0.0025, low.sum())
        dz = zt - p0[low, 2]
        h = tip[low, :2] - p0[low, :2]
        hn = np.linalg.norm(h, axis=1, keepdims=True) + 1e-9
        hl = np.sqrt(np.maximum(L[low] ** 2 - dz ** 2, 0.0001))
        tip[low, :2] = p0[low, :2] + h / hn * hl[:, None]
        tip[low, 2] = zt
    dd = tip - p0; dd /= np.linalg.norm(dd, axis=1, keepdims=True)
    # width direction: random rotation round the strip, twisted ~ +-35 deg base to tip (crimped foil)
    ref = np.cross(dd, t); ref /= np.linalg.norm(ref, axis=1, keepdims=True) + 1e-9
    ref2 = np.cross(dd, ref)
    al = rng.uniform(0, math.pi, S); be = al + rng.normal(0, 0.6, S)
    w0 = np.cos(al)[:, None] * ref + np.sin(al)[:, None] * ref2
    w1 = np.cos(be)[:, None] * ref + np.sin(be)[:, None] * ref2
    hw, th = 0.0011, 0.0001                               # 2.2 mm wide foil, 0.1 mm section
    n0 = np.cross(dd, w0); n1 = np.cross(dd, w1)
    V = np.stack([p0 - w0 * hw, p0 + w0 * hw, p0 + n0 * th,
                  tip - w1 * hw * 0.9, tip + w1 * hw * 0.9, tip + n1 * th], 1).reshape(-1, 3)
    o6 = (np.arange(S) * 6)[:, None]
    quads = np.array([[0, 1, 4, 3], [1, 2, 5, 4], [2, 0, 3, 5]])
    tris = np.array([[0, 2, 1], [3, 4, 5]])
    Fq = (o6[:, None, :] + quads[None]).reshape(-1, 4)
    Ft = (o6[:, None, :] + tris[None]).reshape(-1, 3)
    me = bpy.data.meshes.new("Strips")
    me.from_pydata(V.tolist(), [], [list(f) for f in Fq] + [list(f) for f in Ft])
    me.validate()
    o = xk.link(bpy.data.objects.new("FoilStrips", me))
    for m in golds: me.materials.append(m)
    tone = rng.choice(3, S, p=[0.5, 0.25, 0.25])
    mi = np.concatenate([np.repeat(tone, 3), np.repeat(tone, 2)]).astype(np.int32)
    me.polygons.foreach_set("material_index", mi)
    me.update()
