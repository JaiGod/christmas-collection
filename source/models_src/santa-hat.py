"""Red velvet Santa hat, shaped as worn (head-size opening), standing on its cuff.
Reference: adult one-size velvet Santa hats ~14-15 in long with ~3 in plush cuff and ~2.5 in pom-pom,
sized for ~22-23 in (56-58 cm) head circumference. The cone is sewn from velvet (modelled 2.5 mm thick, hollow,
with a back seam), the body flops over to one side with compression folds on the inside of the bend,
the faux-fur cuff is a rolled band, and the pom-pom is a fluffy ball stitched to the tip."""
import math, random, bmesh
from mathutils import Vector, noise
import xk

META = dict(name="Santa Hat", category="Wearables",
            real_size="58 cm head circumference, ~36 cm cone length, 7.5 cm cuff, 6.5 cm pom-pom",
            description="Classic red velvet Santa hat with a rolled white plush cuff, drooping tip with cloth folds, "
                        "hollow sewn cone with back seam and a fluffy pom-pom.",
            reference="Adult one-size velvet Santa hat (~14 in long, 3 in cuff, 22-23 in head circumference)")

R0 = 0.093         # cuff outer radius at head opening (58 cm circumference ~ 0.092 m radius)
CUFF_H = 0.075


def bez(p0, p1, p2, p3, t):
    u = 1 - t
    return p0 * u ** 3 + p1 * 3 * u * u * t + p2 * 3 * u * t * t + p3 * t ** 3


def build():
    random.seed(7)
    velvet = xk.mat("Red velvet", (0.22, 0.003, 0.008), rough=0.75, sheen=0.2)
    fur = xk.mat("White plush", (0.86, 0.85, 0.82), rough=0.95, sheen=0.5)
    lining = xk.mat("Lining", (0.35, 0.01, 0.015), rough=0.9)

    # ------------- spine of the cone: rises, then flops over toward +X and hangs down -------------
    p0 = Vector((0, 0, CUFF_H * 0.55)); p1 = Vector((0, 0, 0.21)); p2 = Vector((0.10, 0, 0.27)); p3 = Vector((0.175, 0, 0.115))
    N = 90; SEG = 72
    spine = [bez(p0, p1, p2, p3, i / N) for i in range(N + 1)]
    # parallel-transport frames
    tangents = [(spine[min(i + 1, N)] - spine[max(i - 1, 0)]).normalized() for i in range(N + 1)]
    nrm = Vector((1, 0, 0)); frames = []
    for t in tangents:
        nrm = (nrm - t * nrm.dot(t)).normalized()
        frames.append((nrm.copy(), t.cross(nrm).normalized()))
    bm = bmesh.new(); rings = []
    for i, (c, t, (n, b)) in enumerate(zip(spine, tangents, frames)):
        s = i / N
        r = (R0 - 0.006) * (1 - s) ** 1.05 + 0.006 * s           # taper to the tip
        if s < 0.12: r = R0 - 0.006 + 0.002 * (0.12 - s) / 0.12   # straight band under the cuff
        ring = []
        bend = math.exp(-((s - 0.55) / 0.22) ** 2)               # where the hat folds over
        for j in range(SEG):
            a = 2 * math.pi * j / SEG
            d = n * math.cos(a) + b * math.sin(a)
            # compression folds on the inside of the bend (inside faces -n... i.e. toward +X / down)
            inside = max(0.0, math.cos(a))
            k = 1.0
            k += 0.09 * bend * inside * math.sin(s * 48 + 0.8 * math.sin(a * 3))
            # soft lengthwise drape wrinkles + gentle noise so it is not a perfect cone
            k += 0.035 * math.sin(a * 5 + s * 9) * (0.3 + s)
            k += 0.03 * noise.noise(Vector((math.cos(a) * 2, math.sin(a) * 2, s * 6)))
            # slight flattening of the hanging part (fabric collapses)
            if s > 0.5:
                k *= 1 - 0.18 * (s - 0.5) * abs(math.sin(a))
            ring.append(bm.verts.new(c + d * r * max(k, 0.6)))
        rings.append(ring)
    for r0, r1 in zip(rings, rings[1:]):
        for j in range(SEG):
            bm.faces.new((r0[j], r0[(j + 1) % SEG], r1[(j + 1) % SEG], r1[j]))
    tip = bm.verts.new(spine[-1] + tangents[-1] * 0.004)
    for j in range(SEG):
        bm.faces.new((rings[-1][j], tip, rings[-1][(j + 1) % SEG]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    cone = xk.from_bmesh("VelvetCone", bm, velvet)
    md = cone.modifiers.new("Solid", 'SOLIDIFY'); md.thickness = 0.0025; md.offset = -1.0
    md.use_rim = True; md.material_offset = 0
    xk.subsurf(cone, 1)

    # back seam (raised stitched ridge running along the outside of the cone, opposite the fold)
    seam = []
    for i in range(0, N - 4, 3):
        n, b = frames[i]; s = i / N
        r = (R0 - 0.006) * (1 - s) ** 1.05 + 0.006 * s
        if s < 0.12: r = R0 - 0.006 + 0.002 * (0.12 - s) / 0.12
        seam.append(tuple(spine[i] - n * (r + 0.0012)))
    seam = [p for p in seam if p[2] > CUFF_H + 0.003 or p[0] > 0.05]
    xk.tube("BackSeam", seam, 0.0011, velvet, res=4, bevel_res=2)

    # ------------- rolled plush cuff (hollow ring, fluffy surface) -------------
    prof = []
    for k in range(25):
        a = -math.pi / 2 + math.pi * k / 24
        prof.append((R0 + 0.010 * math.cos(a) * 1.0 + 0.004, CUFF_H / 2 + (CUFF_H / 2) * math.sin(a)))
    # inner face of the roll (turned edge) back down
    for k in range(1, 12):
        prof.append((R0 - 0.004 - 0.003 * math.sin(math.pi * k / 12), CUFF_H * (1 - k / 11)))
    cuff = xk.lathe("FurCuff", prof, fur, segments=128, cap=False)
    me = cuff.data
    for v in me.vertices:
        p = v.co
        f = noise.noise(p * 260) * 0.0016 + noise.noise(p * 60) * 0.0012
        r = math.hypot(p.x, p.y)
        if r > 1e-5 and p.z > 0.0008:
            sc = (r + f) / r
            p.x *= sc; p.y *= sc
            if 0.004 < p.z < CUFF_H - 0.002: p.z += f * 0.4
    # inner lining band visible inside the opening
    xk.lathe("Lining", [(R0 - 0.0075, 0.001), (R0 - 0.0075, CUFF_H * 0.85)], lining, segments=96, cap=False)

    # ------------- pom-pom at the tip -------------
    tipc = spine[-1] + tangents[-1] * 0.024
    pom = xk.prim("ico_sphere", "PomPom", fur, loc=tuple(tipc), radius=0.032, subdivisions=5)
    for v in pom.data.vertices:
        d = v.co.normalized()
        f = 1 + 0.07 * noise.noise(d * 9) + 0.05 * noise.noise(d * 28) + 0.03 * (random.random() - 0.5)
        v.co = d * 0.032 * f

    # centre the bounding box on X/Y (resting on Z=0 already)
    import bpy
    xs = []; ys = []
    for o in bpy.context.scene.objects:
        if o.type == 'MESH':
            for v in o.data.vertices:
                w = o.matrix_world @ v.co; xs.append(w.x); ys.append(w.y)
    cx = (min(xs) + max(xs)) / 2; cy = (min(ys) + max(ys)) / 2
    for o in bpy.context.scene.objects:
        if o.type == 'MESH' and o.parent is None:
            o.location.x -= cx; o.location.y -= cy
