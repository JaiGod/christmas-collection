"""Cut-glass candy dish filled with old-fashioned folded ribbon candy.
Reference: thin ribbon candy (Sevigny's / Washburn style): a flat pulled-sugar ribbon ~22 mm wide and
~1.6 mm thick with lengthwise colour stripes, crimped back and forth into rounded omega-shaped loops,
pieces ~87 mm long x ~37 mm tall.  Dish: pressed/cut lead-crystal bowl, 180 mm across, 50 mm tall,
with strawberry-diamond (pyramid) cutting on the outside, a sawtooth rim and a low foot ring."""
import math, bmesh
import numpy as np
import xk

META = dict(name="Ribbon Candy Dish", category="Sweets",
            real_size="Dish 180 mm diameter x 51 mm tall (heaped candy to 99 mm); each ribbon candy ~87 x 37 x 22 mm",
            description="Footed cut-glass candy dish with diamond-point cutting and a sawtooth rim, piled with striped, "
                        "looped ribbon candy.",
            reference="Old-fashioned thin ribbon candy (22 mm pulled-sugar ribbon crimped into loops) in an "
                      "American brilliant-style cut-glass candy bowl")

MM = 0.001

# ------------------------------------------------------------------ cut-glass bowl
N_TH = 96                     # segments around (even -> diamond lattice closes)
T_GLASS = 4.5                 # mm wall thickness


def outer_curve(a):
    r = 48 + 42 * math.sin(a)
    z = 8 + 47 * (1 - math.cos(a))
    return r, z


A_END = 0.43 * math.pi


def bowl_profile():
    """Return list of (r_mm, z_mm, tag) closed profile from underside centre, round the outside,
    over the rim and down the inside to the inner centre. tag: 'cut' rows get diamond cutting."""
    P = []
    P += [(0.0, 3.0, 's'), (20, 3.0, 's'), (37, 3.0, 's'), (39, 1.2, 'f'), (40.5, 0.0, 'f'), (45.5, 0.0, 'f'),
          (47.0, 1.5, 'f'), (47.5, 5.5, 'f')]
    # outer bowl wall; sample so that row spacing ~= circumferential spacing (square diamond cells)
    fine = np.linspace(0, A_END, 2000)
    pts = [outer_curve(a) for a in fine]
    last = pts[0]
    P.append((last[0], last[1], 'o'))
    acc = 0.0
    a_cut0, a_cut1 = 0.10 * A_END, 0.86 * A_END
    for a, p in zip(fine[1:], pts[1:]):
        acc += math.dist(p, last); last = p
        step = 2 * math.pi * p[0] / N_TH
        if acc >= step:
            P.append((p[0], p[1], 'cut' if a_cut0 <= a <= a_cut1 else 'o')); acc = 0.0
    r_end, z_end = outer_curve(A_END)
    if math.dist((r_end, z_end), P[-1][:2]) > 1.0:
        P.append((r_end, z_end, 'o'))
    # rim band (short smooth band continuing the flare) and flat rim top
    P.append((r_end + 0.5, z_end + 3.0, 'o'))
    P.append((r_end + 0.6, z_end + 4.0, 'rim'))
    P.append((r_end + 0.6 - T_GLASS + 0.4, z_end + 4.0, 'rim'))
    # inner wall: offset of outer curve inwards by T_GLASS along the normal
    inner = []
    for a in np.linspace(A_END, 0.0, 40):
        r, z = outer_curve(a)
        dr, dz = 42 * math.cos(a), 47 * math.sin(a)
        L = math.hypot(dr, dz)
        nr, nz = dz / L, -dr / L          # outward normal (points down/out)
        inner.append((r - T_GLASS * nr, z - T_GLASS * nz + 1.5, 'i'))
    P += inner
    zf = inner[-1][1]
    P += [(30, zf, 'i'), (15, zf, 'i'), (0.0, zf, 'i')]
    return P


def build_bowl():
    P = bowl_profile()
    glass = xk.mat("Cut lead crystal", (0.96, 0.97, 0.98), rough=0.02, trans=1.0, ior=1.54)
    bm = bmesh.new()
    rings = []
    tags = []
    for j, (r, z, tag) in enumerate(P):
        if r <= 1e-6:
            rings.append([bm.verts.new((0, 0, z * MM))]); tags.append(tag); continue
        ring = []
        for i in range(N_TH):
            th = 2 * math.pi * i / N_TH
            rr, zz = r, z
            if tag == 'cut' and (i + j) % 2 == 0:
                # pyramid apex: push outward along the profile normal
                a_prev = P[j - 1]; a_next = P[j + 1]
                tr, tz = a_next[0] - a_prev[0], a_next[1] - a_prev[1]
                L = math.hypot(tr, tz)
                nr, nz = tz / L, -tr / L
                depth = 0.22 * 2 * math.pi * r / N_TH
                rr += depth * nr; zz += depth * nz
            if tag == 'rim' and i % 2 == 0:
                zz += 2.2                      # sawtooth rim
            ring.append(bm.verts.new((rr * MM * math.cos(th), rr * MM * math.sin(th), zz * MM)))
        rings.append(ring); tags.append(tag)
    faces_flat = []
    for j in range(len(rings) - 1):
        r0, r1 = rings[j], rings[j + 1]
        flat = tags[j] in ('cut', 'rim', 'f') or tags[j + 1] in ('cut', 'rim')
        if len(r0) == 1:
            for i in range(N_TH):
                f = bm.faces.new((r0[0], r1[(i + 1) % N_TH], r1[i])); faces_flat.append((f, flat))
            continue
        if len(r1) == 1:
            for i in range(N_TH):
                f = bm.faces.new((r0[i], r0[(i + 1) % N_TH], r1[0])); faces_flat.append((f, flat))
            continue
        for i in range(N_TH):
            i1 = (i + 1) % N_TH
            a, b, c, d = r0[i], r0[i1], r1[i1], r1[i]
            # split along the diagonal joining the two "valley" (odd) corners -> planar pyramid facets
            if (i + j) % 2 == 0:
                tris = [(a, b, d), (b, c, d)]
            else:
                tris = [(a, b, c), (a, c, d)]
            for t in tris:
                f = bm.faces.new(t); faces_flat.append((f, flat))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f, flat in faces_flat:
        f.smooth = not flat
    me = bpy_mesh("CutGlassDish", bm)
    o = xk.link(xk.bpy.data.objects.new("CutGlassDish", me))
    xk.assign(o, glass)
    return o, P


def bpy_mesh(name, bm):
    me = xk.bpy.data.meshes.new(name); bm.to_mesh(me); bm.free(); return me


# ------------------------------------------------------------------ ribbon candy
W = 22.0     # ribbon width mm
T = 1.6      # ribbon thickness mm
R_LOOP = 6.5  # centreline radius of each fold
H = 11.0     # half vertical distance between top and bottom fold centres
D = 8.05     # horizontal distance between successive folds (loops nearly touch)
N_LOOPS = 10


def tangent_pts(cA, sA, cB, sB, r):
    """internal tangent between circle A (dir sA) and B (dir sB=-sA)."""
    ux, uz = cB[0] - cA[0], cB[1] - cA[1]
    Dd = math.hypot(ux, uz)
    ang = math.atan2(uz, ux)
    phi = math.acos(2 * r / Dd)
    for sgn in (1, -1):
        a = ang + sgn * phi
        n = (math.cos(a), math.sin(a))
        pA = (cA[0] + r * n[0], cA[1] + r * n[1])
        pB = (cB[0] - r * n[0], cB[1] - r * n[1])
        vel = (sA * -n[1], sA * n[0])
        if vel[0] * (pB[0] - pA[0]) + vel[1] * (pB[1] - pA[1]) > 0:
            return pA, pB
    raise RuntimeError("no tangent")


def ribbon_centerline(step=1.35):
    centers = []
    for k in range(-1, N_LOOPS + 1):
        top = (k % 2 == 0)
        centers.append(((k * D), (H if top else -H), (-1 if top else 1)))   # clockwise on top
    tans = []
    for A, B in zip(centers, centers[1:]):
        tans.append(tangent_pts((A[0], A[1]), A[2], (B[0], B[1]), B[2], R_LOOP))
    pts = []

    def seg_line(p, q, include_end=False):
        n = max(1, int(math.dist(p, q) / step))
        for t in range(n + (1 if include_end else 0)):
            pts.append((p[0] + (q[0] - p[0]) * t / n, p[1] + (q[1] - p[1]) * t / n))

    # start at middle of the tangent entering loop 0
    pA, pB = tans[0]
    seg_line(((pA[0] + pB[0]) / 2, (pA[1] + pB[1]) / 2), pB)
    for k in range(1, N_LOOPS + 1):            # centers index k is loop k-1
        cx, cz, s = centers[k]
        entry = tans[k - 1][1]; exit_ = tans[k][0]
        a0 = math.atan2(entry[1] - cz, entry[0] - cx)
        a1 = math.atan2(exit_[1] - cz, exit_[0] - cx)
        sweep = (a1 - a0) % (2 * math.pi) if s > 0 else -((a0 - a1) % (2 * math.pi))
        n = max(2, int(abs(sweep) * R_LOOP / step))
        for t in range(n):
            a = a0 + sweep * t / n
            pts.append((cx + R_LOOP * math.cos(a), cz + R_LOOP * math.sin(a)))
        p, q = tans[k]
        if k == N_LOOPS:
            seg_line(p, ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2), include_end=True)
        else:
            seg_line(p, q)
    return pts


def section():
    """Rounded-rectangle ribbon cross-section (w across width, t through thickness), counter-clockwise.
    Returns list of (w, t, u) with u = texture coordinate across the width."""
    sec = []
    nw = 5
    rc = T / 2
    # top face (t=+T/2) from -w to +w, rounded edge, bottom face back
    for i in range(nw + 1):
        w = -W / 2 + rc + (W - 2 * rc) * i / nw
        sec.append((w, T / 2))
    for i in range(1, 5):
        a = math.pi / 2 - math.pi * i / 5
        sec.append((W / 2 - rc + rc * math.cos(a), rc * math.sin(a)))
    for i in range(nw + 1):
        w = W / 2 - rc - (W - 2 * rc) * i / nw
        sec.append((w, -T / 2))
    for i in range(1, 5):
        a = -math.pi / 2 - math.pi * i / 5
        sec.append((-W / 2 + rc + rc * math.cos(a), rc * math.sin(a)))
    return [(w, t, (w + W / 2) / W) for (w, t) in sec]


def ribbon_arrays():
    """Vertices (mm, local: x along piece, y across width, z up in side view), faces, uvs."""
    cl = np.array(ribbon_centerline())
    N = len(cl)
    tg = np.gradient(cl, axis=0)
    tg /= np.linalg.norm(tg, axis=1)[:, None]
    nrm = np.stack([-tg[:, 1], tg[:, 0]], 1)      # in-plane normal
    sec = section()
    S = len(sec)
    V = np.zeros((N, S, 3))
    UV = np.zeros((N, S, 2))
    s_len = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(cl, axis=0), axis=1))])
    for j, (w, t, u) in enumerate(sec):
        V[:, j, 0] = cl[:, 0] + nrm[:, 0] * t
        V[:, j, 2] = cl[:, 1] + nrm[:, 1] * t
        V[:, j, 1] = w
        UV[:, j, 0] = u
        UV[:, j, 1] = s_len / 300.0
    faces = []
    for i in range(N - 1):
        for j in range(S):
            j1 = (j + 1) % S
            faces.append((i * S + j, i * S + j1, (i + 1) * S + j1, (i + 1) * S + j))
    # end caps: fill section polygons
    caps = [list(range(S))[::-1], [(N - 1) * S + j for j in range(S)]]
    V = V.reshape(-1, 3); UV = UV.reshape(-1, 2)
    V[:, 0] -= (V[:, 0].min() + V[:, 0].max()) / 2
    return V, faces, caps, UV


def stripe_tex(bands, base):
    Wt = 256
    u = (np.arange(Wt) + 0.5) / Wt
    col = np.tile(np.array(base, np.float32), (Wt, 1))
    for (c, w, rgb) in bands:
        m = np.clip((w / 2 - np.abs(u - c)) * Wt / 1.5 + 0.5, 0, 1)[:, None]
        col = col * (1 - m) + np.array(rgb)[None, :] * m
    # faint pulled-sugar streaking along the length
    col *= (1 + 0.04 * np.sin(u * 2 * math.pi * 37))[:, None]
    img = np.ones((16, Wt, 4), np.float32)
    img[..., :3] = np.clip(col, 0, 1)[None, :, :]
    return img


def candy_mat(name, bands, base):
    m = xk.image_mat(name, stripe_tex(bands, base), rough=0.12, coat=1.0)
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Subsurface Weight"].default_value = 0.15
    return m


def rot_matrix(rx, ry, rz):
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


class HeightField:
    def __init__(self, inner_profile, half=100.0, res=0.6):
        self.res = res; self.half = half
        n = int(2 * half / res) + 1
        self.n = n
        xs = (np.arange(n) * res - half)
        X, Y = np.meshgrid(xs, xs, indexing='ij')
        R = np.hypot(X, Y)
        pr = np.array([p[0] for p in inner_profile]); pz = np.array([p[1] for p in inner_profile])
        o = np.argsort(pr)
        self.h = np.interp(R, pr[o], pz[o], right=200.0)

    def idx(self, xy):
        ij = np.round((xy + self.half) / self.res).astype(int)
        return np.clip(ij, 0, self.n - 1)

    def drop(self, V):
        ij = self.idx(V[:, :2])
        return float(np.max(self.h[ij[:, 0], ij[:, 1]] - V[:, 2]))

    def stamp(self, V):
        ij = self.idx(V[:, :2])
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                a = np.clip(ij[:, 0] + di, 0, self.n - 1); b = np.clip(ij[:, 1] + dj, 0, self.n - 1)
                np.maximum.at(self.h, (a, b), V[:, 2])


def build():
    import bpy
    xk.bpy = bpy
    dish, P = build_bowl()
    inner = [(r, z) for (r, z, tag) in P if tag == 'i']
    hf = HeightField(inner)

    V0, faces, caps, UV = ribbon_arrays()
    mats = [
        candy_mat("Ribbon candy red-white", [(0.12, 0.10, (0.95, 0.93, 0.88)), (0.5, 0.05, (0.95, 0.93, 0.88)),
                                              (0.88, 0.10, (0.95, 0.93, 0.88)), (0.5, 0.015, (0.05, 0.35, 0.08))],
                  (0.70, 0.02, 0.03)),
        candy_mat("Ribbon candy green-white", [(0.2, 0.12, (0.95, 0.93, 0.88)), (0.8, 0.12, (0.95, 0.93, 0.88)),
                                                (0.5, 0.06, (0.75, 0.04, 0.05))], (0.05, 0.40, 0.10)),
        candy_mat("Ribbon candy pastel", [(0.1, 0.08, (0.98, 0.85, 0.2)), (0.3, 0.08, (0.95, 0.40, 0.55)),
                                           (0.5, 0.08, (0.98, 0.96, 0.92)), (0.7, 0.08, (0.35, 0.60, 0.95)),
                                           (0.9, 0.08, (0.95, 0.55, 0.15))], (0.96, 0.94, 0.90)),
        candy_mat("Ribbon candy pink-white", [(0.25, 0.18, (0.97, 0.95, 0.92)), (0.75, 0.18, (0.97, 0.95, 0.92))],
                  (0.92, 0.32, 0.45)),
    ]
    # pieces: x, y, yaw(deg), material, upright? (0 = lying on its side with the ribbon width vertical)
    plan = [(0, 0, 4, 0, 0), (-2, -37, -3, 1, 0), (2, 37, 6, 2, 0),
            (-22, 2, 88, 3, 1), (24, -4, 94, 0, 0)]
    rng = np.random.default_rng(7)
    for k, (x, y, yaw, mi, up) in enumerate(plan):
        best = None
        for tx in np.radians(np.arange(-30, 31, 5)):
            for ty in np.radians(np.arange(-30, 31, 5)):
                Rm = rot_matrix((0.0 if up else math.pi / 2) + tx, ty, math.radians(yaw))
                V = V0 @ Rm.T
                V[:, 0] += x; V[:, 1] += y
                V[:, 2] -= V[:, 2].min()
                lift = hf.drop(V) + 0.15
                cz = V[:, 2].mean() + lift
                if best is None or cz < best[0] - 0.05:
                    best = (cz, V.copy(), lift)
        _, V, lift = best
        V[:, 2] += lift
        hf.stamp(V)
        bm = bmesh.new()
        uvl = bm.loops.layers.uv.new("UVMap")
        bv = [bm.verts.new(tuple(p * MM)) for p in V]
        for f in faces:
            face = bm.faces.new([bv[i] for i in f])
            for lp, vi in zip(face.loops, f):
                lp[uvl].uv = tuple(UV[vi])
        for c in caps:
            face = bm.faces.new([bv[i] for i in c])
            for lp, vi in zip(face.loops, c):
                lp[uvl].uv = tuple(UV[vi])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        xk.from_bmesh(f"RibbonCandy_{k}", bm, mats[mi])
