"""Popcorn & cranberry garland: the old-fashioned hand-strung tree garland.
Plain air-popped popcorn and fresh cranberries pushed onto heavy white cotton thread with a needle,
in a repeating 3-popcorn / 1-cranberry pattern, hung as a swag with a tied hanging loop at each end.

Construction notes used:
- Popcorn: "butterfly" (snowflake) popped kernels, ~18-28 mm across, made of several irregular puffed lobes
  ("wings") with a cauliflower-like surface; a small hard tip cap (where the kernel was attached to the cob)
  and curled pieces of golden, translucent hull (pericarp) usually stay stuck on.
- Cranberries (Vaccinium macrocarpon): glossy, waxy, deep red, ~13-17 mm, slightly oblong; a small dried
  calyx star at the blossom end and a pale stem scar at the other end. The needle goes through the middle.
- Thread: heavy-duty cotton / button thread ~0.5 mm diameter; visible only in the small gaps between pieces.
"""
import math, bmesh
import numpy as np
from mathutils import Vector, Matrix
import xk

META = dict(name="Popcorn & Cranberry Garland", category="Garlands & Decor",
            real_size="61 pieces on ~1.05 m of thread, hung as a ~0.86 m wide x 0.33 m deep swag; popcorn 21-29 mm, cranberries ~15 x 13 mm, 0.5 mm cotton thread",
            description="Hand-strung garland of irregular butterfly popcorn and fresh glossy cranberries on white cotton "
                        "thread in a 3-popcorn / 1-cranberry repeat, with knotted hanging loops at both ends.",
            reference="Traditional homemade popcorn-cranberry tree garland (needle + heavy cotton thread); "
                      "butterfly popcorn kernel morphology; American cranberry fruit size ~1.3-1.7 cm")

THREAD_R = 0.00025


# ------------------------------------------------------------------ helpers
def icosphere_dirs(subdiv):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=1.0)
    return bm


def popcorn_bm(rng, size):
    """Radial-function puffed kernel: soft union of 4-7 lobes + fine cauliflower bumps."""
    bm = icosphere_dirs(4)
    nl = int(rng.integers(4, 8))
    # butterfly popcorn: lobes spread roughly in a band, some opposite each other
    lobes = []
    axis = Vector(rng.normal(0, 1, 3)).normalized()
    for i in range(nl):
        d = Vector(rng.normal(0, 1, 3)).normalized()
        d = (d - axis * d.dot(axis) * 0.6).normalized()
        lobes.append((d, rng.uniform(0.5, 1.0), rng.uniform(3.0, 7.0)))
    bumps = [(Vector(rng.normal(0, 1, 3)).normalized(), rng.uniform(0.04, 0.11), rng.uniform(28, 70)) for _ in range(70)]
    p = 6.0
    for v in bm.verts:
        d = v.co.normalized()
        acc = 0.34 ** p
        for (l, a, k) in lobes:
            acc += (a * math.exp(k * (d.dot(l) - 1))) ** p
        r = acc ** (1 / p)
        for (l, a, k) in bumps:
            r += a * r * math.exp(k * (d.dot(l) - 1))
        v.co = d * r * size * 0.5
    # reduce to ~2.3k tris; collapse keeps the lobes and crevices
    me = bpy_mesh_from(bm)
    import bpy
    o = bpy.data.objects.new("_pc", me); bpy.context.scene.collection.objects.link(o)
    md = o.modifiers.new("dec", 'DECIMATE'); md.ratio = 0.45
    dg = bpy.context.evaluated_depsgraph_get()
    me2 = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
    bpy.data.objects.remove(o); bpy.data.meshes.remove(me)
    bm = bmesh.new(); bm.from_mesh(me2); bpy.data.meshes.remove(me2)
    return bm, axis


def stretch_to(bm):
    xs = [v.co.x for v in bm.verts]
    return min(xs), max(xs)


def catenary(L, S):
    lo, hi = 0.05, 20.0
    for _ in range(80):
        a = (lo + hi) / 2
        if 2 * a * math.sinh(S / (2 * a)) > L: lo = a
        else: hi = a
    a = (lo + hi) / 2

    def pt(s):
        x = a * math.asinh(s / a)
        p = Vector((x, 0, a * math.cosh(x / a) - a))
        t = Vector((1, 0, math.sinh(x / a))).normalized()
        return p, t
    return pt


def frame(t):
    side = Vector((0, 1, 0))
    n = t.cross(side).normalized()
    return Matrix((t, side, n)).transposed()   # columns = local x,y,z


def sweep(bm, pts, radius, ring=6, mat_idx=0):
    """Simple tube along a polyline (parallel-transport frames)."""
    prev = None
    nrm = Vector((0, 1, 0))
    rings = []
    for i, p in enumerate(pts):
        if i == 0: t = (pts[1] - pts[0]).normalized()
        elif i == len(pts) - 1: t = (pts[-1] - pts[-2]).normalized()
        else: t = (pts[i + 1] - pts[i - 1]).normalized()
        nrm = (nrm - t * nrm.dot(t))
        if nrm.length < 1e-6: nrm = t.orthogonal()
        nrm.normalize()
        b = t.cross(nrm)
        rr = []
        for k in range(ring):
            a = 2 * math.pi * k / ring
            rr.append(bm.verts.new(p + (nrm * math.cos(a) + b * math.sin(a)) * radius))
        rings.append(rr)
    for r0, r1 in zip(rings, rings[1:]):
        for k in range(ring):
            f = bm.faces.new((r0[k], r0[(k + 1) % ring], r1[(k + 1) % ring], r1[k])); f.material_index = mat_idx
    for rr, rev in ((rings[0], True), (rings[-1], False)):
        f = bm.faces.new(list(reversed(rr)) if rev else rr); f.material_index = mat_idx


def berry_tex(seed):
    rng = np.random.default_rng(seed)
    n = 128
    img = np.ones((n, n * 2, 4), np.float32)
    noise = rng.normal(0, 1, (n // 8, n // 4))
    noise = np.kron(noise, np.ones((8, 8)))                 # broad mottling, upsampled
    for _ in range(10):
        noise = (noise + np.roll(noise, 1, 0) + np.roll(noise, 1, 1) + np.roll(noise, -1, 0) + np.roll(noise, -1, 1)) / 5
    noise /= noise.std() + 1e-6
    v = np.linspace(0, 1, n)[:, None]
    # paler, pinker blush toward the stem end (+z), darkest crimson at the blossom end
    blush = np.clip((v - 0.62) * 2.0, 0, 1)
    r = 0.20 * (1 + 0.16 * noise) + 0.16 * blush
    g = 0.004 * (1 + 0.3 * noise) + 0.012 * blush
    b = 0.010 * (1 + 0.3 * noise) + 0.014 * blush
    # sparse tiny pale lenticels
    dots = rng.random((n, n * 2)) > 0.9975
    r = np.where(dots, r * 1.6 + 0.05, r); g = np.where(dots, g + 0.02, g); b = np.where(dots, b + 0.02, b)
    img[..., 0], img[..., 1], img[..., 2] = r, g, b
    np.clip(img, 0, 1, out=img)
    return img


def build():
    rng = np.random.default_rng(1225)
    pop_m = xk.mat("Popped corn", (0.86, 0.80, 0.64), rough=0.78, sss=0.08)
    pop2_m = xk.mat("Popped corn creamy", (0.84, 0.74, 0.52), rough=0.78, sss=0.08)
    hull_m = xk.mat("Popcorn hull", (0.55, 0.30, 0.07), rough=0.3, coat=0.4, sss=0.3)
    tip_m = xk.mat("Kernel tip cap", (0.42, 0.26, 0.08), rough=0.5)
    berry_ms = [xk.image_mat(f"Cranberry {i}", berry_tex(30 + i), rough=0.22, coat=0.6) for i in range(3)]
    calyx_m = xk.mat("Cranberry calyx", (0.10, 0.04, 0.02), rough=0.7)
    scar_m = xk.mat("Cranberry stem scar", (0.45, 0.30, 0.16), rough=0.7)
    thread_m = xk.mat("Cotton thread", (0.86, 0.85, 0.80), rough=0.9, sheen=0.4)

    # ---------- build each piece in its local frame (x = along the thread) ----------
    pattern = ["p", "p", "p", "c"]
    items = []
    n_items = 61
    for i in range(n_items):
        kind = pattern[i % 4] if i not in (0, n_items - 1) else "c"   # start & finish with a cranberry
        if kind == "p":
            size = rng.uniform(0.021, 0.029)
            bm, axis = popcorn_bm(rng, size)
            R = Matrix.Rotation(rng.uniform(0, 2 * math.pi), 3, Vector(rng.normal(0, 1, 3)).normalized())
            bmesh.ops.transform(bm, matrix=R.to_4x4(), verts=bm.verts)
            ax = R @ axis
            for f in bm.faces: f.material_index = 0
            # tip cap: small hard cone in a valley (smallest radius on the -axis side)
            tipdir = -ax
            best = min(bm.verts, key=lambda v: (v.co.normalized() - tipdir).length + 0.6 * v.co.length / size)
            tdir = best.co.normalized()
            base = best.co * 0.92
            cone = bmesh.new()
            bmesh.ops.create_cone(cone, cap_ends=True, segments=10, radius1=0.0017, radius2=0.0006, depth=0.0022)
            M = Matrix.Translation(base + tdir * 0.0009) @ tdir.to_track_quat('Z', 'Y').to_matrix().to_4x4()
            bmesh.ops.transform(cone, matrix=M, verts=cone.verts)
            # hull flake: thin curled shell piece stuck on the surface
            flake = bmesh.new()
            nd = Vector(rng.normal(0, 1, 3)).normalized()
            hv = max(bm.verts, key=lambda v: v.co.normalized().dot(nd))
            fr = hv.co.length
            hdir = hv.co.normalized()
            u = hdir.orthogonal().normalized(); w = hdir.cross(u)
            fw, fh = rng.uniform(0.0028, 0.0045), rng.uniform(0.002, 0.0032)
            grid = []
            for a in range(6):
                row = []
                for b in range(5):
                    x = (a / 5 - 0.5) * fw; y = (b / 4 - 0.5) * fh * (0.3 + 0.7 * math.sin(math.pi * (0.1 + 0.8 * a / 5)))
                    curl = -(x * x + y * y) * 60          # cupped like a piece of shell
                    edge = 0.00012 * math.sin(a * 2.3 + b * 1.7)
                    row.append(hv.co + hdir * (0.00035 + curl + edge) + u * x + w * y)
                grid.append(row)
            tv = []
            for off in (0.0, 0.00012):                   # real thickness (~0.1 mm pericarp)
                tv.append([[flake.verts.new(p + hdir * off) for p in row] for row in grid])
            for L, rev in ((tv[0], True), (tv[1], False)):
                for a in range(5):
                    for b in range(4):
                        q = (L[a][b], L[a + 1][b], L[a + 1][b + 1], L[a][b + 1])
                        flake.faces.new(tuple(reversed(q)) if rev else q)
            border = [(a, 0) for a in range(6)] + [(5, b) for b in range(1, 5)] + [(a, 4) for a in range(4, -1, -1)] + [(0, b) for b in range(3, 0, -1)]
            for (a0, b0), (a1, b1) in zip(border, border[1:] + border[:1]):
                flake.faces.new((tv[0][a0][b0], tv[0][a1][b1], tv[1][a1][b1], tv[1][a0][b0]))
            items.append(dict(kind="p", bm=bm, extras=[(cone, 2), (flake, 1)], tone=int(rng.random() < 0.35)))
        else:
            rl, rd = rng.uniform(0.0072, 0.0085), rng.uniform(0.0062, 0.0070)
            bm = bmesh.new()
            bmesh.ops.create_uvsphere(bm, u_segments=28, v_segments=18, radius=1.0)
            uvl = bm.loops.layers.uv.new("UVMap")
            for f in bm.faces:
                for lp in f.loops:
                    c = lp.vert.co
                    lp[uvl].uv = ((math.atan2(c.y, c.x) / (2 * math.pi)) % 1.0, (c.z + 1) / 2)
                f.material_index = 3
            lob = rng.uniform(0, 2 * math.pi)
            for v in bm.verts:
                c = v.co.copy()
                a = math.atan2(c.y, c.x)
                wob = 1 + 0.025 * math.sin(3 * a + lob) * (1 - c.z * c.z)
                # blossom end (-z) a touch flatter, stem end slightly pointed
                zf = 1 - 0.06 * max(0, -c.z) ** 3 + 0.04 * max(0, c.z) ** 4
                v.co = Vector((c.x * rd * wob, c.y * rd * wob, c.z * rl * zf))
            # dimples at both ends
            for v in bm.verts:
                rz = math.hypot(v.co.x, v.co.y)
                if rz < 0.0018:
                    v.co.z -= math.copysign(0.0006 * (1 - rz / 0.0018) ** 2, v.co.z)
            zb = min(v.co.z for v in bm.verts)
            zt = max(v.co.z for v in bm.verts)
            # dried calyx: 4 tiny dark sepal points in the blossom-end dimple
            cal = bmesh.new()
            for k in range(4):
                ang = k * math.pi / 2 + 0.3
                d = Vector((math.cos(ang), math.sin(ang), 0))
                s = Vector((-d.y, d.x, 0))
                p0 = Vector((0, 0, zb + 0.00045))
                vs = [cal.verts.new(p0 + s * 0.0004 + Vector((0, 0, 0.0))),
                      cal.verts.new(p0 + d * 0.0016 + Vector((0, 0, 0.00018))),
                      cal.verts.new(p0 - s * 0.0004),
                      cal.verts.new(p0 + Vector((0, 0, -0.0002)))]
                vt = [cal.verts.new(v.co + Vector((0, 0, -0.00015))) for v in vs[:3]]
                cal.faces.new((vs[0], vs[1], vs[2]))
                cal.faces.new((vt[2], vt[1], vt[0]))
                for a_, b_ in ((0, 1), (1, 2), (2, 0)):
                    cal.faces.new((vs[a_], vt[a_], vt[b_], vs[b_]))
            scar = bmesh.new()
            bmesh.ops.create_circle(scar, cap_ends=True, segments=10, radius=0.0007)
            bmesh.ops.translate(scar, vec=(0, 0, zt - 0.00045), verts=scar.verts)
            sv = list(scar.verts)
            ext = bmesh.ops.extrude_face_region(scar, geom=list(scar.faces))
            bmesh.ops.translate(scar, vec=(0, 0, 0.0002), verts=[e for e in ext["geom"] if isinstance(e, bmesh.types.BMVert)])
            bmesh.ops.recalc_face_normals(scar, faces=scar.faces)
            # needle goes through the middle, sideways: long axis ends up across the thread
            R = Matrix.Rotation(rng.uniform(-0.5, 0.5), 3, 'X') @ Matrix.Rotation(math.pi / 2 + rng.uniform(-0.25, 0.25), 3, 'Y')
            R = Matrix.Rotation(rng.uniform(0, 2 * math.pi), 3, 'X') @ R
            for b_ in (bm, cal, scar):
                bmesh.ops.transform(b_, matrix=R.to_4x4(), verts=b_.verts)
            items.append(dict(kind="c", bm=bm, extras=[(cal, 4), (scar, 5)], berry=int(rng.integers(0, 3))))

    # ---------- lay them out along a catenary using true extents ----------
    gaps = []
    s = 0.0
    centres = []
    for i, it in enumerate(items):
        mn, mx = stretch_to(it["bm"])
        if i == 0:
            s = -mn
        else:
            g = rng.uniform(0.0008, 0.0035)
            s += prev_mx + g - mn
        centres.append(s)
        prev_mx = mx
    total = centres[-1] + prev_mx
    L_arc = total + 0.0
    S = total * 0.78
    pt = catenary(L_arc, S)

    final = bmesh.new()
    uvl_f = final.loops.layers.uv.new("UVMap")
    for it, c in zip(items, centres):
        p, t = pt(c - total / 2)
        F = frame(t)
        M = Matrix.Translation(p) @ F.to_4x4()
        parts = [(it["bm"], None)] + it["extras"]
        for b_, midx in parts:
            bmesh.ops.transform(b_, matrix=M, verts=b_.verts)
            me = bpy_mesh_from(b_)
            idx_before = len(final.faces)
            final.from_mesh(me)
            for f in list(final.faces)[idx_before:]:
                if it["kind"] == "c" and midx is None:
                    f.material_index = 3 + it["berry"]
                    f.smooth = True
                elif midx is None:
                    f.material_index = 9 if it["tone"] else 0; f.smooth = True
                else:
                    f.material_index = {1: 1, 2: 2, 4: 6, 5: 7}[midx]
                    f.smooth = midx in (1, 2)
            remove_mesh(me)

    # ---------- thread: runs through every piece; ends rise to knotted hanging loops ----------
    thread_pts = []
    n = 400
    for k in range(n + 1):
        sk = -total / 2 + total * k / n
        thread_pts.append(pt(sk)[0])
    ends = []
    for sign in (-1, 1):
        p_end, t_end = pt(sign * total / 2)
        tdir = t_end * sign
        knot = p_end + tdir * 0.003
        tail = [knot + tdir * 0.012 + Vector((0, 0, 0.004))]
        # hanging loop ~25 mm long, both legs meet at the overhand knot
        perp = tdir.cross(Vector((0, 1, 0))).normalized()
        loop = []
        for j in range(33):
            a = 2 * math.pi * j / 32
            along = 0.025 * (1 - math.cos(a)) / 2
            across = 0.0045 * math.sin(a) * (0.6 + 0.4 * (1 - math.cos(a)) / 2)
            loop.append(knot + tdir * along + perp * across + Vector((0, 0.0008 * math.sin(2 * a), 0)))
        ends.append((knot, loop, tail, tdir))
    # main strand extended to each knot
    left, right = ends[0], ends[1]
    strand = [left[0]] + thread_pts + [right[0]]
    sweep(final, strand, THREAD_R, ring=6, mat_idx=8)
    for knot, loop, tail, tdir in ends:
        sweep(final, loop, THREAD_R, ring=6, mat_idx=8)
        sweep(final, [knot, knot + tdir * 0.004 + Vector((0, 0.001, -0.002)), knot + tdir * 0.009 + Vector((0, 0.002, -0.006))],
              THREAD_R, ring=6, mat_idx=8)
        kb = bmesh.new()
        bmesh.ops.create_icosphere(kb, subdivisions=2, radius=0.0009)
        bmesh.ops.scale(kb, vec=(1.3, 1.0, 0.9), verts=kb.verts)
        bmesh.ops.translate(kb, vec=knot, verts=kb.verts)
        me = bpy_mesh_from(kb); i0 = len(final.faces); final.from_mesh(me)
        for f in list(final.faces)[i0:]: f.material_index = 8; f.smooth = True
        remove_mesh(me)

    bmesh.ops.recalc_face_normals(final, faces=final.faces)
    o = xk.from_bmesh("PopcornCranberryGarland", final, smooth=False)
    for m in (pop_m, hull_m, tip_m, *berry_ms, calyx_m, scar_m, thread_m, pop2_m):
        o.data.materials.append(m)
    mnz = min(v.co.z for v in o.data.vertices)
    cx = (min(v.co.x for v in o.data.vertices) + max(v.co.x for v in o.data.vertices)) / 2
    cy = (min(v.co.y for v in o.data.vertices) + max(v.co.y for v in o.data.vertices)) / 2
    for v in o.data.vertices:
        v.co.z -= mnz; v.co.x -= cx; v.co.y -= cy


def bpy_mesh_from(b_):
    import bpy
    me = bpy.data.meshes.new("_tmp")
    b_.to_mesh(me); b_.free()
    return me


def remove_mesh(me):
    import bpy
    bpy.data.meshes.remove(me)
