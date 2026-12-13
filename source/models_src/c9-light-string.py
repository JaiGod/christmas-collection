"""String of six C9 faceted 'strawberry' bulbs on green twisted wire, 12 in socket spacing, with plugs."""
import math, bmesh
import numpy as np
import bpy
import xk
from mathutils import Vector, Matrix

META = dict(name="C9 Christmas Light String", category="Candles & Lights",
            real_size="Bulbs C9 = 1-1/8 in (29 mm) dia x ~3-1/4 in (80 mm) long on E17 base; sockets 12 in (305 mm) apart; ~1.9 m of wire",
            description="Six faceted 'strawberry' C9 bulbs in red, green, blue, orange, yellow and red, glowing, each screwed into a green E17 socket clipped onto twisted green two-conductor wire, laid out in a gentle wave with a polarised male plug and a female end connector.",
            reference="Classic C9 Christmas stringer: C9 faceted (strawberry) replacement bulbs, intermediate E17 sockets on 12-inch centres, green twisted-pair wire, NEMA 1-15 style end plugs")

AX = 0.0143  # bulb max radius = height of the socket axis above the floor

def faceted_bulb(name, m):
    """Strawberry C9: rings offset by half a segment with alternate rings pushed out -> diamond facets."""
    seg = 14
    prof = []
    n = 14
    for i in range(n + 1):
        s = 0.004 + 0.054 * i / n
        if s < 0.022:
            r = 0.0088 + (0.0143 - 0.0088) * math.sin(math.pi / 2 * (s - 0.004) / 0.018)
        else:
            t = (s - 0.022) / 0.036
            r = 0.0143 * (1 - t) ** 0.9 + 0.0028 * t
        prof.append((r, s))
    bm = bmesh.new()
    rings = []
    for i, (r, s) in enumerate(prof):
        off = (i % 2) * math.pi / seg
        k = 1.0 if i % 2 == 0 else 1.06
        if i in (0, n): k = 1.0
        rings.append([bm.verts.new((r * k * math.cos(2 * math.pi * j / seg + off), r * k * math.sin(2 * math.pi * j / seg + off), s)) for j in range(seg)])
    for i in range(n):
        a, b = rings[i], rings[i + 1]
        for j in range(seg):
            if i % 2 == 0:
                bm.faces.new((a[j], a[(j + 1) % seg], b[j]))
                bm.faces.new((a[(j + 1) % seg], b[(j + 1) % seg], b[j]))
            else:
                bm.faces.new((a[j], a[(j + 1) % seg], b[(j + 1) % seg]))
                bm.faces.new((a[j], b[(j + 1) % seg], b[j]))
    tip = bm.verts.new((0, 0, 0.0615))
    for j in range(seg): bm.faces.new((rings[-1][j], rings[-1][(j + 1) % seg], tip))
    bm.faces.new(list(reversed(rings[0])))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m, smooth=False)

def light(i, P, T, col, mats):
    T = T.normalized()
    D = Vector((0, 0, 1)).cross(T).normalized() * -1   # point bulbs to the -Y side of the run
    Y = D.cross(T)
    M = Matrix.Translation(Vector((P.x, P.y, AX))) @ Matrix((
        (T.x, Y.x, D.x, 0), (T.y, Y.y, D.y, 0), (T.z, Y.z, D.z, 0), (0, 0, 0, 1)))
    parts = []
    # socket body: local z from 0.006 (top of wire clip) to 0.036 (mouth)
    sock = xk.lathe(f"Socket{i}", [(0, 0.004), (0.0098, 0.004), (0.0103, 0.0065), (0.0103, 0.032), (0.0112, 0.0335),
                                   (0.0115, 0.0355), (0.0106, 0.0362), (0.0094, 0.0362), (0.0094, 0.030), (0, 0.030)],
                    mats["pvc"], segments=40)
    parts.append(sock)
    for k in range(4):   # moulded grip ribs
        a = math.pi / 4 + k * math.pi / 2
        r = xk.prim("cube", f"SockRib{i}_{k}", mats["pvc"], loc=(math.cos(a) * 0.0104, math.sin(a) * 0.0104, 0.019),
                    rot=(0, 0, a), scale=(0.0012, 0.0008, 0.0105))
        parts.append(r)
    # wire clip housing at the socket base; the twisted pair runs through it along local X
    clip = xk.prim("cube", f"Clip{i}", mats["pvc"], loc=(0, 0, 0.0005), scale=(0.0155, 0.0072, 0.006))
    xk.bevel(clip, 0.0025, 3); parts.append(clip)
    # E17 brass screw base showing at the socket mouth, with thread ridges
    thr = [(0, 0.0345)]
    for k in range(4):
        z = 0.0345 + k * 0.0011
        thr += [(0.0086, z), (0.0091, z + 0.00055)]
    thr += [(0.0086, 0.039), (0.0086, 0.0405), (0, 0.0405)]
    parts.append(xk.lathe(f"Base{i}", thr, mats["brass"], segments=32))
    gm = xk.mat(f"Bulb {col[0]}", col[1], rough=0.12, trans=0.7, coat=0.5, emit=col[1], emit_strength=1.4)
    b = faceted_bulb(f"Bulb{i}", gm); b.location = (0, 0, 0.036); parts.append(b)
    # glowing filament glimpsed through the glass
    parts.append(xk.prim("uv_sphere", f"Glow{i}", xk.mat("Filament glow", (1, 0.8, 0.5), emit=(1, 0.75, 0.45), emit_strength=5),
                         loc=(0, 0, 0.056), radius=0.0035, segments=12, ring_count=8, scale=(1, 1, 1.6)))
    bpy.context.view_layer.update()
    for o in parts:
        o.matrix_world = M @ o.matrix_world

def plug(name, P, T, mats, male=True):
    T = T.normalized(); Y = Vector((0, 0, 1)).cross(T)
    M = Matrix.Translation(P) @ Matrix(((T.x, Y.x, 0, 0), (T.y, Y.y, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))
    parts = []
    body = xk.prim("cube", name, mats["pvc"], loc=(0.016 if male else -0.016, 0, 0.0075), scale=(0.016, 0.0115, 0.0075))
    xk.bevel(body, 0.003, 3); parts.append(body)
    if male:
        # polarised blades: one 6.3 mm, one 7.9 mm wide, 15.9 mm long, 12.7 mm apart
        for k, (yy, w) in enumerate([(-0.00635, 0.0063), (0.00635, 0.0079)]):
            parts.append(xk.prim("cube", f"{name}_blade{k}", mats["brass"], loc=(0.032 + 0.0079, yy, 0.0075), scale=(0.0079, 0.0004, w / 2)))
    else:
        for k, (yy, w) in enumerate([(-0.00635, 0.0063), (0.00635, 0.0079)]):
            parts.append(xk.prim("cube", f"{name}_slot{k}", mats["slot"], loc=(-0.0318, yy, 0.0075), scale=(0.0006, 0.0007, w / 2)))
    bpy.context.view_layer.update()
    for o in parts:
        o.matrix_world = M @ o.matrix_world

def build():
    mats = dict(pvc=xk.mat("Green PVC", (0.010, 0.065, 0.018), rough=0.38, coat=0.2),
                brass=xk.mat("Brass", (0.85, 0.66, 0.36), rough=0.3, metal=1.0),
                slot=xk.mat("Slot dark", (0.01, 0.01, 0.01), rough=0.9))
    cols = [("red", (0.85, 0.03, 0.02)), ("green", (0.01, 0.5, 0.04)), ("blue", (0.01, 0.06, 0.85)),
            ("orange", (0.95, 0.35, 0.02)), ("yellow", (0.95, 0.75, 0.05)), ("red", (0.85, 0.03, 0.02))]
    # centreline: gentle wave, sampled densely; arc-length positions for sockets every 305 mm
    N = 2000
    xs = np.linspace(-0.8, 0.8, N)
    path = [Vector((x, 0.14 * math.sin(x * 5.0), 0)) for x in xs]
    acc = [0.0]
    for a, b in zip(path, path[1:]): acc.append(acc[-1] + (b - a).length)
    total = acc[-1]
    spots = [total / 2 + (k - 2.5) * 0.305 for k in range(6)]
    idx = [int(np.searchsorted(acc, s)) for s in spots]
    WR = 0.0016
    def height(s):
        z = 2 * WR
        for sp in spots:
            d = abs(s - sp)
            if d < 0.05: z = max(z, 2 * WR + (AX - 2 * WR) * (0.5 + 0.5 * math.cos(math.pi * d / 0.05)))
        for sp, h in ((0, 0.0075), (total, 0.0075)):
            d = abs(s - sp)
            if d < 0.04: z = max(z, 2 * WR + (h - 2 * WR) * (0.5 + 0.5 * math.cos(math.pi * d / 0.04)))
        return z
    # twisted pair: two strands wound around the centreline, 22 mm lay
    step = 8
    for strand in range(2):
        pts = []
        for i in range(0, N, step):
            P = path[i]; s = acc[i]
            T = (path[min(i + 1, N - 1)] - path[max(i - 1, 0)]).normalized()
            Nn = Vector((0, 0, 1)).cross(T).normalized(); U = T.cross(Nn)
            th = 2 * math.pi * s / 0.022 + strand * math.pi
            off = (Nn * math.cos(th) + U * math.sin(th)) * WR * 0.95
            pts.append(tuple(Vector((P.x, P.y, height(s))) + off))
        xk.tube(f"Wire{strand}", pts, WR, mats["pvc"], res=2, bevel_res=2)
    for k, i in enumerate(idx):
        T = path[i + 1] - path[i - 1]
        light(k, path[i], T, cols[k], mats)
    plug("MalePlug", Vector((path[0].x, path[0].y, 0)), -(path[1] - path[0]), mats, True)
    plug("FemalePlug", Vector((path[-1].x, path[-1].y, 0)), -(path[-1] - path[-2]), mats, False)
