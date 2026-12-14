"""Lighted wire-frame lawn reindeer (48 in class).
Construction follows the common 3D wire yard reindeer: powder-coated steel rod frame
(longitudinal rails + cross-section hoops for body/neck/head, double-rod legs braced at the knee,
branching rod antlers, ear and tail loops), a mini-light string spiral-wrapped around every rod
with 5 mm clear warm-white bulbs in sockets, flat foot bars held by green U ground stakes,
and a lead cord with plug exiting the rear hoof."""
import math, random
import bpy, bmesh
from mathutils import Vector
import xk

META = dict(name="Wire-Frame Light-Up Lawn Reindeer", category="Outdoor Decor",
            real_size="1.32 m (52 in) tall to antler tips, 1.06 m nose-to-tail, 0.46 m across antlers (body 0.26 m wide)",
            description="Standing 3D wire lawn reindeer: white steel-rod frame wrapped with a warm-white mini-light "
                        "string, branching antlers, braced legs on foot bars with green U ground stakes and a plug lead.",
            reference="Typical 48 in lighted standing wire yard reindeer (e.g. Northlight / Sienna 4 ft 3D wire reindeer): "
                      "~5 mm powder-coated steel frame, 100-150 count mini lights wrapped on the rods, ground stakes at the hooves")

V = Vector

class MB:
    def __init__(s): s.v = []; s.f = []; s.m = []
    def add(s, verts, faces, mi=0):
        o = len(s.v); s.v.extend(verts)
        for fc in faces: s.f.append(tuple(o + k for k in fc)); s.m.append(mi)
    def build(s, name, mats):
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(p) for p in s.v], [], s.f)
        for m in mats: me.materials.append(m)
        me.polygons.foreach_set("material_index", s.m)
        me.polygons.foreach_set("use_smooth", [True] * len(s.f))
        bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
        return xk.link(bpy.data.objects.new(name, me))

def perp(d):
    ref = V((0, 0, 1)) if abs(d.z) < 0.9 else V((1, 0, 0))
    return d.cross(ref).normalized()

def catmull(pts, step, closed=False):
    P = [V(p) for p in pts]
    n = len(P); out = []
    segs = n if closed else n - 1
    for i in range(segs):
        p0 = P[(i - 1) % n] if (closed or i > 0) else P[0] * 2 - P[1]
        p1 = P[i]; p2 = P[(i + 1) % n]
        p3 = P[(i + 2) % n] if (closed or i + 2 < n) else P[-1] * 2 - P[-2]
        k = max(2, int((p2 - p1).length / step))
        for j in range(k):
            t = j / k; t2 = t * t; t3 = t2 * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    if not closed: out.append(P[-1])
    return out

def frames(pts, closed=False):
    n = len(pts); res = []; u = None
    for i in range(n):
        a = pts[(i - 1) % n] if (closed or i > 0) else pts[i]
        b = pts[(i + 1) % n] if (closed or i < n - 1) else pts[i]
        t = (b - a).normalized()
        u = perp(t) if u is None else (u - t * u.dot(t)).normalized()
        res.append((t, u, t.cross(u)))
    return res

def tube(mb, pts, r, mi, sides=8, closed=False, cap=True):
    fr = frames(pts, closed); n = len(pts); verts = []; faces = []
    for p, (t, u, w) in zip(pts, fr):
        for k in range(sides):
            a = 2 * math.pi * k / sides
            verts.append(p + (u * math.cos(a) + w * math.sin(a)) * r)
    rng = n if closed else n - 1
    for i in range(rng):
        j = (i + 1) % n
        for k in range(sides):
            faces.append((i * sides + k, i * sides + (k + 1) % sides, j * sides + (k + 1) % sides, j * sides + k))
    if cap and not closed:
        faces.append(tuple(reversed(range(sides))))
        faces.append(tuple((n - 1) * sides + k for k in range(sides)))
    mb.add(verts, faces, mi)

def lathe_local(mb, base, d, prof, mi, segs=8):
    u = perp(d); w = d.cross(u); verts = []; faces = []; rings = []
    for (r, z) in prof:
        c = base + d * z
        if r < 1e-7:
            rings.append([len(verts)]); verts.append(c)
        else:
            ring = []
            for k in range(segs):
                a = 2 * math.pi * k / segs
                ring.append(len(verts)); verts.append(c + (u * math.cos(a) + w * math.sin(a)) * r)
            rings.append(ring)
    for r0, r1 in zip(rings, rings[1:]):
        if len(r0) == 1:
            for k in range(segs): faces.append((r0[0], r1[k], r1[(k + 1) % segs]))
        elif len(r1) == 1:
            for k in range(segs): faces.append((r0[k], r1[0], r0[(k + 1) % segs]))
        else:
            for k in range(segs): faces.append((r0[k], r0[(k + 1) % segs], r1[(k + 1) % segs], r1[k]))
    if len(rings[0]) > 1: faces.append(tuple(reversed(rings[0])))
    mb.add(verts, faces, mi)

WIRE_R = 0.0025

def wrap_lights(lw, bl, pts, rng, pitch=0.045, spacing=0.085, closed=False):
    """Spiral the light-string wire around a frame rod and put bulbs on it."""
    fr = frames(pts, closed)
    s = 0.0; helix = []; bulbs = []; nextb = rng.uniform(0.01, spacing)
    rr = WIRE_R + 0.0011
    for i, (p, (t, u, w)) in enumerate(zip(pts, fr)):
        if i: s += (p - pts[i - 1]).length
        a = 2 * math.pi * s / pitch
        radial = u * math.cos(a) + w * math.sin(a)
        helix.append(p + radial * rr)
        if s >= nextb:
            bulbs.append((p + radial * (rr + 0.0008), (radial * 0.85 + t * 0.35 * rng.choice((1, -1))).normalized()))
            nextb += spacing * rng.uniform(0.9, 1.1)
    # densify helix so the spiral is round
    dense = []
    for a, b in zip(helix, helix[1:]):
        dense.append(a); dense.append(a.lerp(b, 0.5))
    dense.append(helix[-1])
    tube(lw, dense, 0.0008, 0, sides=4, closed=False)
    for p, d in bulbs:
        lathe_local(bl, p, d, [(0.0, 0.0), (0.0033, 0.0005), (0.0034, 0.0075), (0.0026, 0.009), (0.0, 0.0092)], 0, segs=8)
        lathe_local(bl, p + d * 0.0088, d, [(0.0, 0.0), (0.0026, 0.0003), (0.0029, 0.0045), (0.0022, 0.0085), (0.0, 0.0102)], 1, segs=8)
    return len(bulbs)

def build():
    rng = random.Random(7)
    white = xk.mat("Powder-coated steel white", (0.82, 0.82, 0.80), rough=0.45)
    pvc = xk.mat("Light string PVC white", (0.88, 0.88, 0.86), rough=0.35)
    sock = xk.mat("Bulb socket clear-white", (0.9, 0.9, 0.86), rough=0.3, trans=0.3)
    bulb = xk.mat("Mini bulb warm white", (1.0, 0.86, 0.62), rough=0.1, emit=(1.0, 0.72, 0.38), emit_strength=16.0)
    green = xk.mat("Ground stake green", (0.06, 0.2, 0.08), rough=0.5)
    plug = xk.mat("Plug PVC green", (0.08, 0.22, 0.1), rough=0.45)
    copper = xk.mat("Plug blades", (0.8, 0.7, 0.45), rough=0.3, metal=1.0)

    frame = MB(); lw = MB(); bl = MB(); misc = MB()
    rods = []   # (dense points, closed)

    def rod(ctrl, closed=False, step=0.012):
        pts = catmull(ctrl, step, closed)
        tube(frame, pts, WIRE_R, 0, sides=8, closed=closed)
        rods.append((pts, closed))
        return pts

    # ---- body / neck / head spine (x, z, half-width, half-height)
    S = [(-0.40, 0.725, 0.02, 0.03), (-0.35, 0.70, 0.09, 0.115), (-0.24, 0.685, 0.125, 0.155), (-0.06, 0.68, 0.13, 0.165),
         (0.11, 0.69, 0.125, 0.165), (0.23, 0.73, 0.10, 0.135), (0.30, 0.845, 0.072, 0.085), (0.35, 0.965, 0.064, 0.07),
         (0.405, 1.03, 0.068, 0.068), (0.48, 1.025, 0.052, 0.05), (0.56, 0.99, 0.036, 0.035), (0.61, 0.97, 0.01, 0.012)]
    C = [V((x, 0, z)) for x, z, _, _ in S]
    def normal_at(i):
        a = C[max(i - 1, 0)]; b = C[min(i + 1, len(C) - 1)]
        t = (b - a).normalized(); return V((-t.z, 0, t.x)) if t.x >= 0 else V((t.z, 0, -t.x))
    def ring_pt(i, ang):
        x, z, hw, hh = S[i]; n = normal_at(i)
        return C[i] + V((0, hw * math.cos(ang), 0)) + n * (hh * math.sin(ang))
    # longitudinal rails
    for ang in (90, 35, -35, -90, -145, 145):
        a = math.radians(ang)
        rod([C[0]] + [ring_pt(i, a) for i in range(1, len(S) - 1)] + [C[-1]], step=0.012)
    # cross-section hoops
    for i in (2, 4, 6, 8):
        rod([ring_pt(i, math.radians(k * 30)) for k in range(12)], closed=True)

    # ---- legs: double rods (front & back edge) in XZ plane, braced at knee, foot bar on ground
    fl = [[(0.215, 0.58), (0.195, 0.41), (0.19, 0.30), (0.185, 0.12), (0.19, 0.03), (0.20, WIRE_R)],
          [(0.115, 0.58), (0.145, 0.41), (0.155, 0.30), (0.152, 0.12), (0.155, 0.03), (0.145, WIRE_R)]]
    hl = [[(-0.19, 0.59), (-0.215, 0.43), (-0.255, 0.32), (-0.245, 0.12), (-0.24, 0.03), (-0.23, WIRE_R)],
          [(-0.355, 0.63), (-0.34, 0.43), (-0.305, 0.31), (-0.285, 0.12), (-0.285, 0.03), (-0.295, WIRE_R)]]
    feet = []
    for leg in (fl, hl):
        for y in (-0.075, 0.075):
            for edge in leg:
                rod([(x, y, z) for x, z in edge])
            # knee brace and fetlock brace
            for zi in (2, 3):
                rod([(leg[0][zi][0], y, leg[0][zi][1]), (leg[1][zi][0], y, leg[1][zi][1])], step=0.01)
            # foot bar (lies on ground, extends a little beyond both rods)
            x0 = min(leg[0][-1][0], leg[1][-1][0]) - 0.02; x1 = max(leg[0][-1][0], leg[1][-1][0]) + 0.02
            rod([(x0, y, WIRE_R), (x1, y, WIRE_R)], step=0.01)
            feet.append(((x0 + x1) / 2, y))

    # ---- antlers: main beam sweeping up/back then forward, with three forward tines
    def A(pts, s):
        o = V((0.405, s * 0.035, 1.085))
        return [tuple(o + (V(p) - o) * 1.3) for p in pts]
    for s in (-1, 1):
        beam = [(0.405, s * 0.035, 1.085), (0.385, s * 0.08, 1.125), (0.345, s * 0.12, 1.16), (0.325, s * 0.15, 1.195),
                (0.335, s * 0.175, 1.225), (0.37, s * 0.185, 1.24)]
        beam = A(beam, s)
        rod(beam)
        rod([beam[1]] + A([(0.425, s * 0.095, 1.15), (0.45, s * 0.10, 1.175)], s))          # brow tine
        rod([beam[3]] + A([(0.355, s * 0.145, 1.225), (0.37, s * 0.14, 1.25)], s))          # mid tine
        rod([beam[2]] + A([(0.30, s * 0.15, 1.18), (0.275, s * 0.17, 1.20)], s))            # rear point
        # ear loop (leaf shape) pointing out and back
        b0 = V((0.395, s * 0.06, 1.065)); b1 = V((0.375, s * 0.06, 1.05))
        rod([b0, (0.385, s * 0.10, 1.085), (0.37, s * 0.135, 1.075), (0.37, s * 0.10, 1.055), b1])
    # tail: small upturned loop
    rod([(-0.395, -0.012, 0.74), (-0.43, -0.02, 0.78), (-0.445, 0.0, 0.80), (-0.43, 0.02, 0.78), (-0.395, 0.012, 0.74)])

    # ---- lights on every rod
    nb = 0
    for pts, closed in rods:
        nb += wrap_lights(lw, bl, pts, rng, closed=closed)

    # ---- green U ground stakes over each foot bar (shown driven in: only the bridge shows)
    for (x, y) in feet:
        for dx in (-0.035, 0.035):
            pts = catmull([(x + dx, y - 0.011, 0.0), (x + dx, y - 0.009, 0.0085), (x + dx, y, 0.0115),
                           (x + dx, y + 0.009, 0.0085), (x + dx, y + 0.011, 0.0)], 0.002)
            tube(misc, pts, 0.0018, 0, sides=6)
    # ---- lead cord from rear hoof with male plug
    hx, hy = -0.31, 0.075
    cord = catmull([(-0.29, hy, 0.03), (-0.30, hy, 0.008), (-0.34, hy + 0.01, 0.0035), (-0.42, hy + 0.05, 0.0035),
                    (-0.50, hy + 0.04, 0.0035), (-0.55, hy + 0.06, 0.0035)], 0.008)
    tube(misc, cord, 0.0025, 1, sides=6)
    d = (cord[-1] - cord[-2]).normalized(); d.z = 0; d.normalize()
    pb = cord[-1] + V((0, 0, 0.0035))
    lathe_local(misc, pb, d, [(0, 0), (0.0035, 0.0), (0.008, 0.012), (0.009, 0.032), (0.0, 0.033)], 1, segs=10)
    side = V((-d.y, d.x, 0))
    for o in (-1, 1):
        c = pb + d * 0.033 + side * (o * 0.0063)
        verts = [c + d * a + side * b + V((0, 0, h)) for a in (0, 0.016) for b in (-0.0004, 0.0004) for h in (-0.003, 0.003)]
        misc.add(verts, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], 2)

    frame.build("Steel frame", [white])
    lw.build("Light string wire", [pvc])
    bl.build("Mini bulbs", [sock, bulb])
    misc.build("Stakes and lead cord", [green, plug, copper])
    print("bulbs", nb)
