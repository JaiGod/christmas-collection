"""26-point Moravian (Herrnhut) paper star lamp.
Reference: Herrnhuter Stern — rhombicuboctahedron core (18 square + 8 triangular faces) carrying
17 square-based and 8 triangular-based paper pyramid points; the 26th (top) square point is replaced by the
metal bulb-holder bracket the star hangs from. Indoor paper version 40 cm tip-to-tip."""
import math, itertools, bmesh
from mathutils import Vector
import xk

META = dict(name="Moravian Star Lamp", category="Lights & Lamps",
            real_size="40 cm tip-to-tip (indoor paper size), plus ~22 cm cord",
            description="White paper Herrnhut star: 25 glued paper points with fold-over tabs on a "
                        "rhombicuboctahedron core, metal lamp socket at the top point, hanging on a white cord.",
            reference="Herrnhuter Stern 40 cm paper star (18 square + 8 triangular points; top point = lamp holder)")

A = 0.074          # core edge length
R_TIP = 0.20       # tip radius from centre (40 cm span)


def core_faces():
    s = 1 + math.sqrt(2)
    verts = set()
    for perm in set(itertools.permutations((1, 1, s))):
        for sg in itertools.product((-1, 1), repeat=3):
            verts.add(tuple(p * q * A / 2 for p, q in zip(perm, sg)))
    verts = [Vector(v) for v in verts]
    normals = []
    for ax in range(3):
        for sg in (-1, 1):
            n = [0, 0, 0]; n[ax] = sg; normals.append((Vector(n), 4))
    for i, j in ((0, 1), (0, 2), (1, 2)):
        for a, b in itertools.product((-1, 1), repeat=2):
            n = [0, 0, 0]; n[i] = a; n[j] = b; normals.append((Vector(n).normalized(), 4))
    for sg in itertools.product((-1, 1), repeat=3):
        normals.append((Vector(sg).normalized(), 3))
    faces = []
    for n, k in normals:
        d = max(v.dot(n) for v in verts)
        fv = [v for v in verts if abs(v.dot(n) - d) < 1e-6]
        assert len(fv) == k, (n, len(fv))
        c = sum(fv, Vector()) / k
        u = (fv[0] - c).normalized(); w = n.cross(u)
        fv.sort(key=lambda v: math.atan2((v - c).dot(w), (v - c).dot(u)))
        faces.append((n, fv, c))
    return verts, faces


def build():
    paper = xk.mat("Paper white", (0.93, 0.92, 0.88), rough=0.75, sss=0.25,
                   emit=(1.0, 0.86, 0.62), emit_strength=0.2)
    core_m = xk.mat("Core paper", (0.85, 0.84, 0.8), rough=0.8)
    metal = xk.mat("Socket metal", (0.78, 0.78, 0.76), rough=0.3, metal=1.0)
    cord_m = xk.mat("Cord white PVC", (0.9, 0.9, 0.88), rough=0.45)

    verts, faces = core_faces()
    lift = R_TIP   # star resting on its lowest tip
    C = Vector((0, 0, lift))

    # core shell (mostly hidden, closes gaps between point bases)
    bm = bmesh.new()
    vm = {}
    for n, fv, c in faces:
        f = []
        for v in fv:
            k = tuple(round(x, 6) for x in v)
            if k not in vm: vm[k] = bm.verts.new(v * 0.985 + C)
            f.append(vm[k])
        bm.faces.new(f)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    xk.from_bmesh("Core", bm, core_m, smooth=False)

    top_n = Vector((0, 0, 1))
    for idx, (n, fv, c) in enumerate(faces):
        if n.dot(top_n) > 0.999:
            continue  # top point replaced by lamp bracket
        tip = n * R_TIP
        bm = bmesh.new()
        base = [bm.verts.new(v + C) for v in fv]
        t = bm.verts.new(tip + C)
        k = len(base)
        for i in range(k):
            bm.faces.new((base[i], base[(i + 1) % k], t))
        # fold-over glue tabs: short flaps bent along each base edge, lying on the core face plane
        for i in range(k):
            a, b = fv[i], fv[(i + 1) % k]
            mid = (a + b) / 2
            inward = (c - mid).normalized()
            off = inward * 0.0055 + n * 0.0006
            ta = bm.verts.new(a + C + n * 0.0006 + (c - a).normalized() * 0.002)
            tb = bm.verts.new(b + C + n * 0.0006 + (c - b).normalized() * 0.002)
            tc = bm.verts.new(b + C + off + (a - b).normalized() * 0.006)
            td = bm.verts.new(a + C + off + (b - a).normalized() * 0.006)
            bm.faces.new((ta, tb, tc, td))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:k])
        o = xk.from_bmesh(f"Point_{idx:02d}", bm, paper, smooth=False)
        xk.solidify(o, 0.0005)
        xk.bevel(o, 0.0004, 1, 50)

    # top lamp bracket: square sheet-metal collar on the open top face + E14 socket + strain relief
    ztop = lift + A / 2 * (1 + math.sqrt(2))
    plate = xk.prim("cube", "Bracket plate", metal, loc=(0, 0, ztop + 0.001), scale=(A / 2 + 0.003, A / 2 + 0.003, 0.001))
    xk.bevel(plate, 0.0008, 2)
    xk.lathe("Socket", [(0, ztop + 0.002), (0.0145, ztop + 0.002), (0.0145, ztop + 0.006), (0.0135, ztop + 0.008),
                        (0.0135, ztop + 0.034), (0.012, ztop + 0.037), (0.006, ztop + 0.039),
                        (0.006, ztop + 0.050), (0.004, ztop + 0.052), (0, ztop + 0.052)], metal, segments=48)
    # cord from socket top up to a hanging loop
    z0 = ztop + 0.052
    cord = [(0, 0, z0 - 0.002), (0, 0, z0 + 0.06), (0.002, 0, z0 + 0.14), (0, 0, z0 + 0.20)]
    xk.shade_smooth(xk.tube("Cord", cord, 0.0028, cord_m, res=8))
    loop = []
    for i in range(17):
        a = -math.pi / 2 + 2 * math.pi * i / 16
        loop.append((0.012 * math.cos(a), 0, z0 + 0.212 + 0.012 * math.sin(a)))
    xk.shade_smooth(xk.tube("Cord loop", loop, 0.0028, cord_m, res=6, closed=True))
