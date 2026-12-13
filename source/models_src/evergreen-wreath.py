"""Evergreen door wreath, 60 cm (24 in) Fraser-fir style.
Construction modelled like a real hand-tied wreath: a two-ring galvanised wire frame with
fir sprigs tied on in overlapping bunches (all running the same direction around the ring),
flat 2-ranked needles that sweep up toward the viewer, open pine cones, glossy berry clusters
on wire stems and a wired velvet bow with two loops per side, a wrapped knot and V-notched tails.

This file also hosts the shared evergreen helpers (MeshBatch, fir_sprig, pine_tuft, pine_cone,
berry_cluster, ribbon) used by advent-wreath.py and pine-garland-swag.py."""
import math, random
import bpy, bmesh
from mathutils import Vector, Matrix
import xk

META = dict(name="Evergreen Door Wreath", category="Wreaths & Garlands",
            real_size="60 cm (24 in) outer diameter, ~12 cm deep",
            description="Hand-tied Fraser fir door wreath on a double-ring wire frame with open pine cones, "
                        "red berry clusters and a wired velvet bow with V-notched tails.",
            reference="Standard 24 in Fraser/Balsam fir door wreath (14 in double-ring wire frame, 1.5-2.5 cm flat "
                      "needles), 2.5 in wired velvet ribbon bow, ~7 cm open pine cones, 10 mm holly-type berries")

# =============================================================== shared helpers
class MeshBatch:
    """Accumulates many small parts into ONE mesh (fast, few draw calls)."""
    def __init__(self):
        self.v = []; self.f = []; self.m = []; self.uv = []
    def add(self, verts, faces, mi=0, vuv=None):
        o = len(self.v)
        self.v.extend(verts)
        self.uv.extend(vuv if vuv is not None else [(0.0, 0.0)] * len(verts))
        for fc in faces:
            self.f.append(tuple(o + k for k in fc)); self.m.append(mi)
    def build(self, name, mats, smooth=True):
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(p) for p in self.v], [], self.f)
        for m in mats: me.materials.append(m)
        me.polygons.foreach_set("material_index", self.m)
        ul = me.uv_layers.new(name="UVMap")
        lv = [0] * len(me.loops); me.loops.foreach_get("vertex_index", lv)
        flat = []
        for vi in lv: flat.extend(self.uv[vi])
        ul.data.foreach_set("uv", flat)
        me.polygons.foreach_set("use_smooth", [smooth] * len(self.f))
        bm = bmesh.new(); bm.from_mesh(me)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(me); bm.free(); me.update()
        return xk.link(bpy.data.objects.new(name, me))

def V(*a): return Vector(a)

def _perp(d):
    ref = V(0, 0, 1) if abs(d.z) < 0.9 else V(1, 0, 0)
    return d.cross(ref).normalized()

def twig(mb, pts, radii, mi, sides=5):
    """Tapered polyline tube with closed tip."""
    n = len(pts); verts = []; faces = []
    prev = None
    for i, p in enumerate(pts):
        t = (pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized()
        if prev is None: u = _perp(t)
        else: u = (prev - t * prev.dot(t)).normalized()
        prev = u; w = t.cross(u)
        for k in range(sides):
            a = 2 * math.pi * k / sides
            verts.append(p + (u * math.cos(a) + w * math.sin(a)) * radii[i])
    for i in range(n - 1):
        for k in range(sides):
            a, b = i * sides + k, i * sides + (k + 1) % sides
            faces.append((a, b, b + sides, a + sides))
    tip = len(verts); verts.append(pts[-1] + (pts[-1] - pts[-2]).normalized() * radii[-1])
    for k in range(sides):
        faces.append(((n - 1) * sides + k, (n - 1) * sides + (k + 1) % sides, tip))
    faces.append(tuple(reversed(range(sides))))
    mb.add(verts, faces, mi)

def needle(mb, b, d, w, L, hw, ht, mi, mid=0.35, bend=None):
    """Closed spindle needle, triangular section, 6 tris. d=dir, w=width dir (flat face normal = d x w)."""
    n = d.cross(w)
    m = b + d * (L * mid)
    t = b + d * L + (bend if bend is not None else V(0, 0, 0))
    vs = [b, m + w * hw - n * ht * 0.4, m + n * ht, m - w * hw - n * ht * 0.4, t]
    mb.add(vs, [(0, 2, 1), (0, 3, 2), (0, 1, 3), (4, 1, 2), (4, 2, 3), (4, 3, 1)], mi)

def _resample(pts, step):
    out = []; acc = 0.0
    seg = [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    total = sum((b - a).length for a, b in seg)
    s = step * 0.5
    while s < total:
        acc = 0.0
        for a, b in seg:
            l = (b - a).length
            if acc + l >= s:
                f = (s - acc) / max(l, 1e-9)
                out.append((a.lerp(b, f), (b - a).normalized(), s / total)); break
            acc += l
        s += step
    return out

def fir_needles(mb, rng, pts, N, needle_len, spacing, mis, twig_r=0.0015, top_prob=0.45):
    """Flat 2-ranked fir needles along a twig; needles sweep up toward N."""
    for p, T, f in _resample(pts, spacing):
        S = T.cross(N)
        if S.length < 1e-6: continue
        S.normalize(); n = S.cross(T).normalized()
        taper = 1.0 if f < 0.8 else 1.0 - (f - 0.8) * 2.2
        for side in (1, -1):
            a = math.radians(rng.uniform(50, 78))
            d = (T * math.cos(a) + S * side * math.sin(a) + n * rng.uniform(0.15, 0.5)).normalized()
            w = n.cross(d).normalized()
            L = needle_len * rng.uniform(0.8, 1.1) * taper
            needle(mb, p + d * twig_r, d, w, L, 0.00095, 0.00045, rng.choice(mis),
                   bend=n * L * rng.uniform(0.0, 0.12))
        if rng.random() < top_prob:
            d = (T * rng.uniform(0.5, 0.8) + n * 0.8 + S * rng.uniform(-0.3, 0.3)).normalized()
            w = S if abs(S.dot(d)) < 0.9 else T
            w = (w - d * w.dot(d)).normalized()
            L = needle_len * rng.uniform(0.6, 0.85) * taper
            needle(mb, p + d * twig_r, d, w, L, 0.00095, 0.00045, rng.choice(mis))

def fir_sprig(mb, rng, base, D, N, L, twig_mi, mis, needle_len=0.024, spacing=0.005, branchlets=2, top_prob=0.3):
    D = D.normalized(); S = D.cross(N).normalized(); N = S.cross(D).normalized()
    cs = rng.uniform(-0.18, 0.18); droop = rng.uniform(0.0, 0.12)
    pts = [base + D * (L * t) + S * (L * cs * t * t) - N * (L * droop * t * t) for t in [i / 8 for i in range(9)]]
    twig(mb, pts, [0.0022 * (1 - 0.65 * i / 8) for i in range(9)], twig_mi)
    fir_needles(mb, rng, pts, N, needle_len, spacing, mis, top_prob=top_prob)
    side = rng.choice((1, -1))
    for k in range(branchlets):
        t = rng.uniform(0.2, 0.35) + k * 0.22
        i = min(int(t * 8), 7); p0 = pts[i].lerp(pts[i + 1], t * 8 - i)
        T = (pts[i + 1] - pts[i]).normalized()
        ang = math.radians(rng.uniform(35, 55))
        d = (T * math.cos(ang) + S * side * math.sin(ang)).normalized()
        l = L * rng.uniform(0.4, 0.55) * (1 - t * 0.4)
        bp = [p0 + d * (l * s) - N * (l * 0.08 * s * s) for s in (0, 0.33, 0.66, 1.0)]
        twig(mb, bp, [0.0012, 0.001, 0.0008, 0.0005], twig_mi, sides=4)
        fir_needles(mb, rng, bp, N, needle_len * 0.92, spacing, mis, top_prob=top_prob)
        side = -side

def pine_tuft(mb, rng, base, D, L, twig_mi, mis, needle_len=0.085, spacing=0.009):
    """Eastern white pine shoot: twig with fascicles of 5 long slender needles + terminal brush."""
    D = D.normalized(); u = _perp(D)
    bend = u * rng.uniform(-0.15, 0.15) + D.cross(u) * rng.uniform(-0.15, 0.15)
    pts = [base + (D + bend * t) * (L * t) for t in (0, 0.33, 0.66, 1.0)]
    twig(mb, pts, [0.0025, 0.002, 0.0016, 0.0012], twig_mi, sides=5)
    stations = _resample(pts, spacing)
    stations = [s for s in stations if s[2] > 0.15] + [(pts[-1], (pts[-1] - pts[-2]).normalized(), 1.0)] * 3
    for p, T, f in stations:
        uu = _perp(T); vv = T.cross(uu)
        ph = rng.uniform(0, 2 * math.pi)
        rad = (uu * math.cos(ph) + vv * math.sin(ph))
        a = math.radians(rng.uniform(30, 55) if f < 1.0 else rng.uniform(8, 30))
        fd = (T * math.cos(a) + rad * math.sin(a)).normalized()
        for k in range(5):
            jj = _perp(fd); kk = fd.cross(jj); q = 2 * math.pi * k / 5
            d = (fd + (jj * math.cos(q) + kk * math.sin(q)) * rng.uniform(0.1, 0.28)).normalized()
            w = _perp(d)
            Ln = needle_len * rng.uniform(0.8, 1.15)
            needle(mb, p, d, w, Ln, 0.00055, 0.00045, rng.choice(mis), mid=0.3,
                   bend=V(0, 0, -1) * Ln * rng.uniform(0.04, 0.16))

def pine_cone(mb, rng, base, axis, length, width, mis, core_mi, n_scales=84):
    """Open pine cone: phyllotactic woody scales (golden angle) with thick apophysis tips."""
    A = axis.normalized(); U = _perp(A); W = A.cross(U)
    golden = math.radians(137.508)
    for i in range(n_scales):
        t = (i + 0.5) / n_scales
        z = length * (0.04 + 0.86 * t)
        prof = math.sin(math.pi * (0.12 + 0.82 * t)) ** 0.8
        rc = width * 0.11 * (0.6 + 0.6 * math.sin(math.pi * t))
        ph = i * golden + rng.uniform(-0.05, 0.05)
        radial = U * math.cos(ph) + W * math.sin(ph)
        open_a = math.radians(100 - 75 * t + rng.uniform(-6, 6))
        e = (A * math.cos(open_a) + radial * math.sin(open_a)).normalized()
        sl = width * 0.5 * (0.35 + 0.65 * prof) / max(math.sin(open_a), 0.55)
        sl = min(sl, width * 0.5 / max(math.sin(open_a), 0.3))
        sw = width * 0.30 * (0.5 + 0.5 * prof)
        side = radial.cross(A).normalized()
        nrm = e.cross(side).normalized()
        p0 = base + A * z + radial * rc
        secs = [(0.0, 0.40, 0.0025), (0.55, 1.0, 0.0018), (0.88, 0.95, 0.0034)]
        verts = []
        for s, ws, th in secs:
            c = p0 + e * (sl * s) + A * (sl * 0.18 * s * s)
            for (a, b) in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                verts.append(c + side * (a * sw * ws * 0.5) + nrm * (b * th * 0.5 * (width / 0.05)))
        verts.append(p0 + e * sl + A * (sl * 0.2))
        faces = []
        for s in range(2):
            for k in range(4):
                a, b = s * 4 + k, s * 4 + (k + 1) % 4
                faces.append((a, b, b + 4, a + 4))
        for k in range(4): faces.append((8 + k, 8 + (k + 1) % 4, 12))
        faces.append((3, 2, 1, 0))
        mb.add(verts, faces, mis[i % len(mis)])
    # woody core + stalk
    prof = [(0.0, -0.006), (width * 0.05, -0.006), (width * 0.06, 0.0)] + \
           [(width * 0.11 * (0.6 + 0.6 * math.sin(math.pi * t)) * 0.95, length * 0.9 * t) for t in (0.1, 0.3, 0.5, 0.7, 0.9)] + \
           [(width * 0.04, length * 0.93), (0.0, length * 0.95)]
    segs = 10; verts = []; faces = []
    for r, z in prof:
        for k in range(segs):
            a = 2 * math.pi * k / segs
            verts.append(base + A * z + (U * math.cos(a) + W * math.sin(a)) * max(r, 1e-5))
    for j in range(len(prof) - 1):
        for k in range(segs):
            a, b = j * segs + k, j * segs + (k + 1) % segs
            faces.append((a, b, b + segs, a + segs))
    mb.add(verts, faces, core_mi)

def sphere(mb, c, r, mi, seg=10, rings=7, scale=(1, 1, 1)):
    verts = [c + V(0, 0, -r * scale[2])]
    for j in range(1, rings):
        th = -math.pi / 2 + math.pi * j / rings
        for k in range(seg):
            ph = 2 * math.pi * k / seg
            verts.append(c + V(r * scale[0] * math.cos(th) * math.cos(ph), r * scale[1] * math.cos(th) * math.sin(ph), r * scale[2] * math.sin(th)))
    verts.append(c + V(0, 0, r * scale[2]))
    faces = []
    for k in range(seg): faces.append((0, 1 + (k + 1) % seg, 1 + k))
    for j in range(rings - 2):
        for k in range(seg):
            a = 1 + j * seg + k; b = 1 + j * seg + (k + 1) % seg
            faces.append((a, b, b + seg, a + seg))
    top = len(verts) - 1; o = 1 + (rings - 2) * seg
    for k in range(seg): faces.append((o + k, o + (k + 1) % seg, top))
    mb.add(verts, faces, mi)

def berry_cluster(mb, rng, base, D, n, berry_mi, dot_mi, stem_mi, r=0.005, spread=0.022):
    """Glossy berries on short wire stems radiating from a common stalk; dark calyx dot on each."""
    D = D.normalized(); U = _perp(D); W = D.cross(U)
    for i in range(n):
        ph = i * 2.39996 + rng.uniform(-0.3, 0.3)
        rr = spread * math.sqrt((i + 0.5) / n)
        tip = base + D * (spread * 0.9 - rr * 0.35 + rng.uniform(-0.003, 0.003)) + (U * math.cos(ph) + W * math.sin(ph)) * rr
        mid = base.lerp(tip, 0.5) + D * 0.004
        twig(mb, [base, mid, tip], [0.0007, 0.0006, 0.0005], stem_mi, sides=4)
        rb = r * rng.uniform(0.85, 1.12)
        out = (tip - base).normalized()
        c = tip + out * rb * 0.9
        sphere(mb, c, rb, berry_mi)
        sphere(mb, c + out * rb * 0.93, rb * 0.22, dot_mi, seg=6, rings=4, scale=(1, 1, 0.5))

def ribbon(mb, pts, ups, width, thick, mi, wscale=None, notch_start=False, notch_end=False, cup=0.12, uv_tile=0.1):
    """Ribbon with real thickness swept along pts. Section has a centre rib so it can cup and be V-notched.
    Faces and edge walls use separate vertices so the thin edges stay crisp under smooth shading.
    ups: width direction per point (will be orthogonalised)."""
    n = len(pts); verts = []; vuv = []; faces = []; acc = 0.0
    for i, p in enumerate(pts):
        T = (pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized()
        Wd = (ups[i] - T * ups[i].dot(T)).normalized(); Nn = T.cross(Wd)
        h = width * 0.5 * (wscale[i] if wscale else 1.0)
        if i: acc += (p - pts[i - 1]).length
        back = 0.0
        if notch_end and i == n - 1: back = h * 0.9
        if notch_start and i == 0: back = -h * 0.9
        M = p - T * back + Nn * (cup * h * 0.3)
        sec = [p - Wd * h, M, p + Wd * h]
        u = acc / uv_tile; tn = Nn * thick * 0.5
        top = [s + tn for s in sec]; bot = [s - tn for s in sec]
        # 0-2 top, 3-5 bottom, 6-7 left wall (top,bot), 8-9 right wall (top,bot)
        verts += top + bot + [top[0], bot[0], top[2], bot[2]]
        vuv += [(u, 0.0), (u, 0.5), (u, 1.0), (u, 0.0), (u, 0.5), (u, 1.0), (u, 0.0), (u, 0.0), (u, 1.0), (u, 1.0)]
    S = 10
    for i in range(n - 1):
        a, b = i * S, (i + 1) * S
        faces += [(a, a + 1, b + 1, b), (a + 1, a + 2, b + 2, b + 1),
                  (a + 3, b + 3, b + 4, a + 4), (a + 4, b + 4, b + 5, a + 5),
                  (a + 6, b + 6, b + 7, a + 7), (a + 8, a + 9, b + 9, b + 8)]
    for o in (0, (n - 1) * S):
        faces.append((o + 0, o + 1, o + 4, o + 3)); faces.append((o + 1, o + 2, o + 5, o + 4))
    mb.add(verts, faces, mi, vuv)

def greens_mats():
    return [xk.mat("Fir twig", (0.11, 0.065, 0.035), rough=0.8),
            xk.mat("Fir needle dark", (0.006, 0.042, 0.010), rough=0.5),
            xk.mat("Fir needle mid", (0.012, 0.062, 0.016), rough=0.45),
            xk.mat("Fir needle silver", (0.03, 0.08, 0.05), rough=0.4)]

def cone_mats():
    return [xk.mat("Cone scale", (0.20, 0.10, 0.045), rough=0.8),
            xk.mat("Cone scale dark", (0.13, 0.065, 0.03), rough=0.85),
            xk.mat("Cone core", (0.10, 0.05, 0.025), rough=0.9)]

# =============================================================== the wreath
def build():
    rng = random.Random(24)
    Zc = 0.30
    def ring_pt(th, r, y): return V(r * math.cos(th), y, Zc + r * math.sin(th))
    def TRF(th): return V(-math.sin(th), 0, math.cos(th)), V(math.cos(th), 0, math.sin(th)), V(0, -1, 0)

    # --- wire frame (2 rings + zig-zag struts), galvanised steel, behind the greens
    wire = xk.mat("Galvanised wire", (0.55, 0.56, 0.58), rough=0.4, metal=1.0)
    fr = MeshBatch()
    for R in (0.150, 0.178):
        pts = [ring_pt(2 * math.pi * i / 72, R, 0.025) for i in range(73)]
        twig(fr, pts, [0.0018] * 73, 0, sides=6)
    for i in range(12):
        th = 2 * math.pi * i / 12
        twig(fr, [ring_pt(th, 0.150, 0.025), ring_pt(th + 0.13, 0.178, 0.025)], [0.0014] * 2, 0, sides=5)
    fr.build("Wire frame", [wire])

    # --- fir greens: bunches tied on, all running counter-clockwise, overlapping like shingles
    gm = greens_mats(); g = MeshBatch()
    nb = 36
    for j in range(nb):
        th0 = 2 * math.pi * j / nb
        for kind in ("out", "in", "front", ("in" if j % 2 else "out")):
            th = th0 + rng.uniform(-0.04, 0.04)
            T, R, F = TRF(th)
            if kind == "out":
                base = ring_pt(th, 0.182, rng.uniform(0.0, 0.02)); D = T * 0.75 + R * rng.uniform(0.45, 0.65) + F * 0.12
                Nn = F * 0.9 + R * 0.25; L = rng.uniform(0.13, 0.155)
            elif kind == "in":
                base = ring_pt(th, 0.155, rng.uniform(-0.005, 0.02)); D = T * 0.8 - R * rng.uniform(0.4, 0.6) + F * 0.22
                Nn = F * 0.9 - R * 0.2; L = rng.uniform(0.11, 0.13)
            else:
                base = ring_pt(th, rng.uniform(0.16, 0.18), -0.018); D = T * 0.8 + R * rng.uniform(-0.2, 0.2) + F * 0.42
                Nn = F * 0.5 - T * 0.4 + R * rng.uniform(-0.3, 0.3); L = rng.uniform(0.11, 0.13)
            fir_sprig(g, rng, base, D, Nn, L, 0, [1, 2, 3], branchlets=2)
    g.build("Fir greens", gm)

    # --- pine cones (3 pairs) and berry clusters beside them
    cm = cone_mats(); c = MeshBatch()
    bm_ = [xk.mat("Berry red", (0.55, 0.012, 0.02), rough=0.18, coat=0.6),
           xk.mat("Berry calyx", (0.03, 0.02, 0.015), rough=0.7),
           xk.mat("Berry stem wire", (0.12, 0.10, 0.06), rough=0.6)]
    b = MeshBatch()
    for thd in (210, 330, 270):
        th = math.radians(thd)
        T, R, F = TRF(th)
        for k, off in enumerate((-0.17, 0.17)):
            tt = th + off
            T2, R2, F2 = TRF(tt)
            ax = (T2 * (1 if off > 0 else -1) + R2 * 0.5 + F * 0.25).normalized()
            pine_cone(c, rng, ring_pt(tt, 0.168, -0.055) - ax * 0.03, ax, 0.072, 0.052, [0, 1], 2, n_scales=72)
        for off in (-0.06, 0.07):
            tt = th + off
            T2, R2, F2 = TRF(tt)
            berry_cluster(b, rng, ring_pt(tt, 0.17, -0.05), (F * 0.8 + R2 * 0.4 * (1 if off > 0 else -1)), 7, 0, 1, 2, r=0.0052)
    for thd in (150, 30):
        th = math.radians(thd); T, R, F = TRF(th)
        berry_cluster(b, rng, ring_pt(th, 0.175, -0.05), F * 0.8 + R * 0.3, 6, 0, 1, 2, r=0.005)
    c.build("Pine cones", cm)
    b.build("Berry clusters", bm_)

    # --- wired velvet bow at top: 2 loops each side, wrapped knot, two V-notched tails over the ring
    velvet = xk.mat("Red velvet ribbon", (0.26, 0.0, 0.004), rough=0.72)
    rb = MeshBatch(); W = 0.063; TH = 0.0012
    K = V(0, -0.085, Zc + 0.19)
    for sx in (1, -1):
        for tilt, Lx, dy, hb in ((22, 0.115, 0.0, 0.026), (-24, 0.10, 0.012, 0.022)):
            ta = math.radians(tilt)
            Ax = V(sx * math.cos(ta), 0, math.sin(ta)); Yd = V(0, -1, 0)
            up0 = Ax.cross(Yd).normalized()
            pts = []; ups = []; ws = []
            n = 44
            for i in range(n + 1):
                ph = 2 * math.pi * i / n
                a = Lx * (1 - math.cos(ph)) / 2
                bb = hb * math.sin(ph) * (1 + 0.25 * math.sin(ph / 2))
                pts.append(K + Ax * a + Yd * bb + V(0, dy, 0))
                tw = math.radians(12) * math.sin(ph)
                ups.append(up0 * math.cos(tw) + Ax * math.sin(tw) * 0.3)
                ws.append(0.38 + 0.62 * math.sin(ph / 2) ** 0.7)
            ribbon(rb, pts, ups, W, TH, 0, wscale=ws, cup=0.25)
        # tail lying over the front of the greens, following the ring, half twist, V notch
        pts = []; ups = []; ws = []
        n = 30
        for i in range(n + 1):
            t = i / n
            th = math.radians(90 - sx * (8 + 58 * t))
            r = 0.19 + 0.02 * math.sin(t * math.pi)
            y = -0.083 + 0.012 * t + 0.006 * math.sin(t * 7)
            p = V(r * math.cos(th), y, Zc + r * math.sin(th) - 0.01)
            if i == 0: p = K + V(sx * 0.005, 0.004, -0.012)
            pts.append(p)
            Rv = V(math.cos(th), 0, math.sin(th))
            tw = math.radians(35) * math.sin(t * math.pi) * sx
            ups.append(Rv * math.cos(tw) + V(0, 1, 0) * math.sin(tw))
            ws.append(0.45 + 0.55 * min(1, t * 4))
        ribbon(rb, pts, ups, W, TH, 0, wscale=ws, notch_end=True, cup=0.1)
    # knot band wrapped around the gathered centre
    pts = []; ups = []
    for i in range(41):
        ph = 2 * math.pi * i / 40
        pts.append(K + V(0, -0.016 * math.cos(ph), 0.019 * math.sin(ph)))
        ups.append(V(1, 0, 0))
    ribbon(rb, pts, ups, 0.036, TH, 0, cup=0.0)
    rb.build("Velvet bow", [velvet])
