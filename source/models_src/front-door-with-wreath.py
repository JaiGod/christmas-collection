"""Panelled red front door in its frame with brass hardware and a hung evergreen wreath.
Modelled as a real stile-and-rail exterior door: 36 x 80 in x 1-3/4 in, two full-height stiles, bottom / lock /
frieze / top rails and centre muntins framing six raised panels (bevelled fields floating in grooves),
set in a white jamb with brickmould casing, interior stop and an oak sill. Brass ring knocker with strike
pad, knob with rose, keyed deadbolt and kick plate. A 22 in fir wreath (sprigs tied one direction around a
double-ring wire frame, pine cones, berry clusters, red velvet bow) hangs on an over-the-door hanger."""
import math, random
import bpy, bmesh
from mathutils import Vector
import xk

META = dict(name="Front Door with Wreath", category="Outdoor Decor",
            real_size="door 0.914 x 2.032 m (36 x 80 in) x 44 mm; with frame 1.04 m wide x 2.12 m tall; wreath 0.56 m (22 in)",
            description="Red six-panel stile-and-rail front door in a white jamb with brickmould and oak sill, brass ring "
                        "knocker, knob, deadbolt and kick plate, with a fir wreath on an over-the-door hanger.",
            reference="Standard US exterior door: 36 x 80 in slab, 1-3/4 in thick, 4-9/16 in jamb, 2 in brickmould, "
                      "2-3/8 in lock backset at ~36 in height; 22 in fresh fir door wreath with 2.5 in velvet bow")

V = Vector
class MB:
    def __init__(s): s.v = []; s.f = []; s.m = []; s.uv = []
    def add(s, verts, faces, mi=0, uvs=None):
        o = len(s.v); s.v.extend(verts); s.uv.extend(uvs if uvs else [(0.0, 0.0)] * len(verts))
        for fc in faces: s.f.append(tuple(o + k for k in fc)); s.m.append(mi)
    def build(s, name, mats, smooth=True):
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(p) for p in s.v], [], s.f)
        for m in mats: me.materials.append(m)
        me.polygons.foreach_set("material_index", s.m)
        ul = me.uv_layers.new(name="UVMap")
        lv = [0] * len(me.loops); me.loops.foreach_get("vertex_index", lv)
        flat = []
        for vi in lv: flat.extend(s.uv[vi])
        ul.data.foreach_set("uv", flat)
        me.polygons.foreach_set("use_smooth", [smooth] * len(s.f))
        bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
        return xk.link(bpy.data.objects.new(name, me))

def perp(d):
    ref = V((0, 0, 1)) if abs(d.z) < 0.9 else V((1, 0, 0))
    return d.cross(ref).normalized()

def tube(mb, pts, radii, mi, sides=6):
    n = len(pts); verts = []; faces = []; u = None
    for i, p in enumerate(pts):
        t = (pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized()
        u = perp(t) if u is None else (u - t * u.dot(t)).normalized(); w = t.cross(u)
        for k in range(sides):
            a = 2 * math.pi * k / sides
            verts.append(p + (u * math.cos(a) + w * math.sin(a)) * radii[i])
    for i in range(n - 1):
        for k in range(sides):
            faces.append((i * sides + k, i * sides + (k + 1) % sides, (i + 1) * sides + (k + 1) % sides, (i + 1) * sides + k))
    faces.append(tuple(reversed(range(sides)))); faces.append(tuple((n - 1) * sides + k for k in range(sides)))
    mb.add(verts, faces, mi)

def box(mb, x0, x1, y0, y1, z0, z1, mi, uvf):
    c = [V((x, y, z)) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
    quads = [((0, 4, 5, 1), 'y'), ((2, 3, 7, 6), 'y'), ((0, 1, 3, 2), 'x'), ((4, 6, 7, 5), 'x'), ((0, 2, 6, 4), 'z'), ((1, 5, 7, 3), 'z')]
    for q, ax in quads:
        vs = [c[i] for i in q]
        mb.add(vs, [(0, 1, 2, 3)], mi, [uvf(p, ax) for p in vs])

# ------------------------------------------------------------------ greenery
def needle(mb, b, d, w, L, mi):
    n = d.cross(w); m = b + d * (L * 0.35); t = b + d * L
    vs = [b, m + w * 0.0012 - n * 0.0003, m + n * 0.0005, m - w * 0.0012 - n * 0.0003, t]
    mb.add(vs, [(0, 2, 1), (0, 3, 2), (0, 1, 3), (4, 1, 2), (4, 2, 3), (4, 3, 1)], mi)

def sprig(mb, rng, base, D, N, L, twig_mi, nmis, nl=0.02):
    D = D.normalized(); S = D.cross(N).normalized(); N = S.cross(D).normalized()
    cs = rng.uniform(-0.15, 0.15)
    pts = [base + D * (L * t) + S * (L * cs * t * t) - N * (L * 0.08 * t * t) for t in [i / 8 for i in range(9)]]
    tube(mb, pts, [0.002 * (1 - 0.6 * i / 8) for i in range(9)], twig_mi, sides=5)
    def needles(pp, nl2):
        tot = sum((pp[i + 1] - pp[i]).length for i in range(len(pp) - 1)); s = 0.004
        while s < tot:
            acc = 0
            for i in range(len(pp) - 1):
                l = (pp[i + 1] - pp[i]).length
                if acc + l >= s:
                    p = pp[i].lerp(pp[i + 1], (s - acc) / l); Tt = (pp[i + 1] - pp[i]).normalized(); break
                acc += l
            Ss = Tt.cross(N).normalized(); nn = Ss.cross(Tt)
            f = s / tot; taper = 1.0 if f < 0.8 else 1.0 - (f - 0.8) * 2.5
            for side in (1, -1):
                a = math.radians(rng.uniform(55, 80))
                d = (Tt * math.cos(a) + Ss * side * math.sin(a) + nn * rng.uniform(0.1, 0.45)).normalized()
                needle(mb, p, d, nn.cross(d).normalized(), nl2 * rng.uniform(0.8, 1.1) * taper, rng.choice(nmis))
            if rng.random() < 0.35:
                d = (Tt * 0.6 + nn * 0.8).normalized()
                needle(mb, p, d, Ss, nl2 * 0.7 * taper, rng.choice(nmis))
            s += 0.0048
    needles(pts, nl)
    side = rng.choice((1, -1))
    for k in range(2):
        t = 0.25 + 0.25 * k; i = int(t * 8); p0 = pts[i]
        Tt = (pts[i + 1] - pts[i]).normalized()
        d = (Tt * math.cos(0.75) + S * side * math.sin(0.75)).normalized(); l = L * 0.45 * (1 - t * 0.4)
        bp = [p0 + d * (l * q) - N * (l * 0.06 * q * q) for q in (0, 0.33, 0.66, 1.0)]
        tube(mb, bp, [0.0012, 0.001, 0.0008, 0.0005], twig_mi, sides=4)
        needles(bp, nl * 0.9); side = -side

def pine_cone(mb, rng, base, A, length, width, mi, core_mi):
    A = A.normalized(); U = perp(A); Wv = A.cross(U); golden = math.radians(137.508); n = 70
    for i in range(n):
        t = (i + 0.5) / n; z = length * (0.05 + 0.85 * t)
        prof = math.sin(math.pi * (0.12 + 0.82 * t)) ** 0.8
        ph = i * golden; radial = U * math.cos(ph) + Wv * math.sin(ph)
        oa = math.radians(95 - 70 * t); e = (A * math.cos(oa) + radial * math.sin(oa)).normalized()
        sl = width * 0.5 * (0.35 + 0.65 * prof) / max(math.sin(oa), 0.6); sw = width * 0.28 * (0.5 + 0.5 * prof)
        side = radial.cross(A).normalized(); nrm = e.cross(side).normalized()
        p0 = base + A * z + radial * width * 0.08
        vs = []
        for s, ws, th in ((0.0, 0.4, 0.0025), (0.6, 1.0, 0.002), (0.92, 0.9, 0.0032)):
            c = p0 + e * (sl * s)
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                vs.append(c + side * (a * sw * ws * 0.5) + nrm * (b * th * 0.5))
        vs.append(p0 + e * sl * 1.02)
        fs = [(s * 4 + k, s * 4 + (k + 1) % 4, s * 4 + 4 + (k + 1) % 4, s * 4 + 4 + k) for s in range(2) for k in range(4)]
        fs += [(8 + k, 8 + (k + 1) % 4, 12) for k in range(4)] + [(3, 2, 1, 0)]
        mb.add(vs, fs, mi)
    tube(mb, [base - A * 0.006, base + A * length * 0.5, base + A * length * 0.93], [width * 0.07, width * 0.1, width * 0.03], core_mi, 8)

def ribbon(mb, path, wdirs, widths, th, mi, notch=False):
    """Ribbon strip with real thickness; UV u across width, v along length (metres*8)."""
    n = len(path); verts = []; uvs = []; s = 0.0; faces = []
    for i in range(n):
        if i: s += (path[i] - path[i - 1]).length
        t = (path[min(i + 1, n - 1)] - path[max(i - 1, 0)]).normalized()
        w = wdirs[i].normalized(); nn = t.cross(w).normalized()
        hw = widths[i] / 2
        tip = (0.0 if not (notch and i == n - 1) else hw * 0.9)
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            off = t * (-tip if (notch and i == n - 1 and abs(a) == 1) else 0)
            verts.append(path[i] + w * (a * hw) + nn * (b * th / 2) + off)
            uvs.append(((a * hw + 0.04) * 8, s * 8))
        if notch and i == n - 1:
            verts.append(path[i] + nn * (-th / 2)); verts.append(path[i] + nn * (th / 2)); uvs += [(0.32, s * 8)] * 2
    for i in range(n - 1):
        for k in range(4):
            faces.append((i * 4 + k, i * 4 + (k + 1) % 4, (i + 1) * 4 + (k + 1) % 4, (i + 1) * 4 + k))
    faces.append((3, 2, 1, 0))
    e = (n - 1) * 4
    if notch:
        c0, c1 = e + 4, e + 5
        faces += [(e + 0, e + 1, c0), (e + 3, c1, e + 2), (e + 0, c0, c1, e + 3), (e + 1, e + 2, c1, c0)]
    else:
        faces.append((e, e + 1, e + 2, e + 3))
    mb.add(verts, faces, mi, uvs)

def rbox(mb, x0, x1, y0, y1, z0, z1, mi=0):
    c = [V((x, y, z)) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
    mb.add(c, [(0, 4, 5, 1), (2, 3, 7, 6), (0, 1, 3, 2), (4, 6, 7, 5), (0, 2, 6, 4), (1, 5, 7, 3)], mi)

def rect_rings(mb, x0, x1, z0, z1, yc, rings, mi):
    """rings: list of (inset, y_offset) -> closed solid; first & last ring capped."""
    idx = []
    for ins, dy in rings:
        o = len(mb.v)
        mb.add([V((x0 + ins, yc + dy, z0 + ins)), V((x1 - ins, yc + dy, z0 + ins)), V((x1 - ins, yc + dy, z1 - ins)), V((x0 + ins, yc + dy, z1 - ins))], [], mi)
        idx.append(o)
    for a, b in zip(idx, idx[1:]):
        for k in range(4):
            mb.f.append((a + k, a + (k + 1) % 4, b + (k + 1) % 4, b + k)); mb.m.append(mi)
    mb.f.append((idx[0], idx[0] + 1, idx[0] + 2, idx[0] + 3)); mb.m.append(mi)
    mb.f.append((idx[-1] + 3, idx[-1] + 2, idx[-1] + 1, idx[-1])); mb.m.append(mi)

def lathe_y(mb, cx, cz, y0, prof, mi, segs=32):
    """Revolve (r, depth) profile around an axis pointing -Y (out of the door) at (cx, cz), starting at y0."""
    rings = []
    for r, d in prof:
        o = len(mb.v)
        if r < 1e-7:
            mb.add([V((cx, y0 - d, cz))], [], mi); rings.append([o])
        else:
            mb.add([V((cx + r * math.cos(2 * math.pi * k / segs), y0 - d, cz + r * math.sin(2 * math.pi * k / segs))) for k in range(segs)], [], mi)
            rings.append(list(range(o, o + segs)))
    for r0, r1 in zip(rings, rings[1:]):
        if len(r0) == 1:
            for k in range(segs): mb.f.append((r0[0], r1[(k + 1) % segs], r1[k])); mb.m.append(mi)
        elif len(r1) == 1:
            for k in range(segs): mb.f.append((r0[k], r0[(k + 1) % segs], r1[0])); mb.m.append(mi)
        else:
            for k in range(segs): mb.f.append((r0[k], r0[(k + 1) % segs], r1[(k + 1) % segs], r1[k])); mb.m.append(mi)
    if len(rings[0]) > 1: mb.f.append(tuple(rings[0])); mb.m.append(mi)

def build():
    rng = random.Random(21)
    red = xk.mat("Door paint red gloss", (0.24, 0.012, 0.016), rough=0.22, coat=0.4)
    trim = xk.mat("Trim paint white", (0.86, 0.86, 0.83), rough=0.35)
    oak = xk.mat("Oak sill varnished", (0.45, 0.28, 0.14), rough=0.35, coat=0.3)
    brass = xk.mat("Polished brass", (0.88, 0.68, 0.33), rough=0.2, metal=1.0)
    dark = xk.mat("Keyway dark", (0.05, 0.04, 0.03), rough=0.5, metal=0.5)
    steel = xk.mat("Hanger steel black", (0.04, 0.04, 0.04), rough=0.4, metal=0.8)
    velvet = xk.mat("Red velvet ribbon", (0.32, 0.008, 0.012), rough=0.85, sheen=0.25)
    twig = xk.mat("Fir twig bark", (0.18, 0.11, 0.06), rough=0.85)
    n1 = xk.mat("Fir needle dark", (0.03, 0.11, 0.04), rough=0.55)
    n2 = xk.mat("Fir needle mid", (0.05, 0.16, 0.06), rough=0.55)
    n3 = xk.mat("Fir needle light", (0.08, 0.2, 0.08), rough=0.55)
    cone = xk.mat("Pine cone scale", (0.24, 0.13, 0.06), rough=0.8)
    berry = xk.mat("Red berry gloss", (0.55, 0.02, 0.03), rough=0.18, coat=0.6)
    wire = xk.mat("Wreath frame wire", (0.12, 0.2, 0.1), rough=0.5, metal=0.6)

    DW, DH, DT = 0.9144, 2.032, 0.0445
    Z0 = 0.028                       # door bottom above floor (sill + sweep gap)
    YF = -0.055; YB = YF + DT; YC = (YF + YB) / 2
    hx = DW / 2
    # ---------------- door: stiles, rails, muntins (stile & rail construction)
    SW = 0.1206; MW = 0.11
    rails = [(0.0, 0.24), (0.78, 1.06), (1.42, 1.54), (1.912, DH)]
    dm = MB()
    for s in (-1, 1):
        x0, x1 = sorted((s * hx, s * (hx - SW)))
        rbox(dm, x0, x1, YF, YB, Z0, Z0 + DH)
    for a, b in rails:
        rbox(dm, -hx + SW, hx - SW, YF, YB, Z0 + a, Z0 + b)
    zones = [(rails[i][1], rails[i + 1][0]) for i in range(3)]
    for a, b in zones:
        rbox(dm, -MW / 2, MW / 2, YF, YB, Z0 + a, Z0 + b)
    d = dm.build("Door stiles and rails", [red], smooth=False); xk.bevel(d, 0.003, 2, 50)
    pm = MB()
    for a, b in zones:
        for s in (-1, 1):
            x0, x1 = sorted((s * (MW / 2), s * (hx - SW)))
            rect_rings(pm, x0, x1, Z0 + a, Z0 + b, YC,
                       [(0.05, -0.0125), (0.046, -0.0122), (0.043, -0.0095), (0.004, -0.0052), (-0.008, -0.004),
                        (-0.008, 0.004), (0.004, 0.0052), (0.043, 0.0095), (0.046, 0.0122), (0.05, 0.0125)], 0)
    pm.build("Raised panels", [red], smooth=False)

    # ---------------- frame: jambs, brickmould, stop, sill
    JT = 0.0254; JY0, JY1 = -0.058, 0.057; G = 0.003
    fm = MB()
    jx = hx + G
    for s in (-1, 1):
        x0, x1 = sorted((s * jx, s * (jx + JT)))
        rbox(fm, x0, x1, JY0, JY1, 0.0, Z0 + DH + G + JT)
        # stop (interior side, door closes against it)
        x0, x1 = sorted((s * jx, s * (jx - 0.0127)))
        rbox(fm, x0, x1, YB + 0.0005, YB + 0.0355, 0.025, Z0 + DH + G)
        # brickmould legs
        x0, x1 = sorted((s * (jx + 0.005), s * (jx + 0.005 + 0.051)))
        rbox(fm, x0, x1, JY0 - 0.032, JY0, 0.0, Z0 + DH + G + 0.005)
    zt = Z0 + DH + G
    rbox(fm, -jx, jx, JY0, JY1, zt, zt + JT)
    rbox(fm, -jx, jx, YB + 0.0005, YB + 0.0355, zt - 0.0127, zt)
    rbox(fm, -(jx + 0.062), jx + 0.062, JY0 - 0.032, JY0, zt + 0.005, zt + 0.056)
    f = fm.build("Jamb, stop and brickmould", [trim], smooth=False); xk.bevel(f, 0.002, 2, 50)
    # oak sill with sloped nose
    sm = MB()
    sx = jx + JT + 0.004
    prof = [(JY1, 0.0), (JY1, 0.025), (YC, 0.025), (YF - 0.01, 0.022), (JY0 - 0.045, 0.012), (JY0 - 0.05, 0.004), (JY0 - 0.05, 0.0)]
    vs = [V((x, y, z)) for x in (-sx, sx) for (y, z) in prof]
    n = len(prof)
    fs = [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)] + [(n - 1, 0, n, 2 * n - 1)]
    fs += [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
    sm.add(vs, fs, 0)
    s_ = sm.build("Oak sill", [oak], smooth=False); xk.bevel(s_, 0.002, 2, 30)

    # ---------------- brass hardware
    hm = MB()
    # kick plate with countersunk screws
    rbox(hm, -hx + 0.025, hx - 0.025, YF - 0.0012, YF, Z0 + 0.012, Z0 + 0.012 + 0.254)
    for x in (-hx + 0.04, 0.0, hx - 0.04):
        for z in (Z0 + 0.025, Z0 + 0.254):
            lathe_y(hm, x, z, YF - 0.0012, [(0.0035, 0.0), (0.003, 0.0008), (0.0, 0.0009)], 0, segs=10)
    # knob + rose, deadbolt
    kx = hx - 0.0603
    kz = Z0 + 0.86 + 0.028
    lathe_y(hm, kx, kz, YF, [(0.031, 0.0), (0.031, 0.004), (0.028, 0.008), (0.012, 0.011), (0.0095, 0.022), (0.016, 0.03),
                             (0.026, 0.042), (0.029, 0.052), (0.027, 0.06), (0.018, 0.067), (0.0, 0.069)], 0, segs=40)
    dz = kz + 0.14
    lathe_y(hm, kx, dz, YF, [(0.032, 0.0), (0.032, 0.004), (0.029, 0.009), (0.0185, 0.011), (0.0175, 0.019), (0.0155, 0.022), (0.0, 0.0225)], 0, segs=40)
    rbox(hm, kx - 0.0011, kx + 0.0011, YF - 0.0228, YF - 0.0215, dz - 0.008, dz + 0.004, 1)
    lathe_y(hm, kx, dz + 0.004, YF - 0.0215, [(0.0022, 0.0), (0.0022, 0.0013), (0.0, 0.0013)], 1, segs=10)
    # ring knocker on the centre muntin
    qz = Z0 + 1.22
    rbox(hm, -0.026, 0.026, YF - 0.006, YF, qz - 0.085, qz + 0.07)
    # pivot barrel and lugs
    lathe_y(hm, 0, qz + 0.045, YF - 0.006, [(0.009, 0.0), (0.009, 0.014), (0.0, 0.014)], 0, segs=16)
    piv = V((0, YF - 0.016, qz + 0.045))
    ring_pts = []
    for j in range(41):
        a = -math.pi / 2 + 2 * math.pi * j / 40
        r = 0.048
        ring_pts.append(piv + V((r * math.cos(a), -0.008 * (1 - math.sin(a)) * 0.5, -r + r * math.sin(a))))
    tube(hm, ring_pts, [0.0065] * 41, 0, sides=12)
    # strike pad (stud) where the ring lands
    lathe_y(hm, 0, qz - 0.055, YF - 0.006, [(0.011, 0.0), (0.011, 0.004), (0.009, 0.008), (0.0, 0.0095)], 0, segs=20)
    h = hm.build("Brass hardware", [brass, dark]); xk.bevel(h, 0.0008, 2, 50)

    # ---------------- over-the-door wreath hanger (flat steel strap over the top edge)
    WC = V((0.0, YF - 0.006, Z0 + 1.68))
    gm = MB()
    t, wdt = 0.0016, 0.022
    ztop = Z0 + DH
    rbox(gm, -wdt / 2, wdt / 2, YF - t - 0.0002, YF - 0.0002, WC.z + 0.24, ztop + t)        # front leg
    rbox(gm, -wdt / 2, wdt / 2, YF - t - 0.0002, YB + 0.03, ztop + 0.0002, ztop + t + 0.0002)  # over the top
    rbox(gm, -wdt / 2, wdt / 2, YB + 0.0002, YB + t + 0.0002, ztop - 0.05, ztop + t)           # back tab
    # J hook at the bottom of the front leg
    hk = [V((0, YF - t - 0.0002, WC.z + 0.245)), V((0, YF - 0.012, WC.z + 0.232)), V((0, YF - 0.022, WC.z + 0.238)), V((0, YF - 0.026, WC.z + 0.252))]
    tube(gm, hk, [0.003] * 4, 0, sides=8)
    gm.build("Wreath hanger", [steel])

    # ---------------- wreath: double-ring wire frame + sprigs tied one direction
    wm = MB()
    RY = WC.y - 0.012
    for rr in (0.14, 0.19):
        pts = [V((rr * math.cos(a), RY, WC.z + rr * math.sin(a))) for a in [2 * math.pi * j / 48 for j in range(49)]]
        tube(wm, pts, [0.0022] * 49, 4, sides=6)
    for j in range(8):          # cross struts
        a = 2 * math.pi * j / 8 + 0.2
        tube(wm, [V((0.14 * math.cos(a), RY, WC.z + 0.14 * math.sin(a))), V((0.19 * math.cos(a), RY, WC.z + 0.19 * math.sin(a)))], [0.0018] * 2, 4, sides=6)
    N0 = V((0, -1, 0))
    for row, (rad, cnt, L, out) in enumerate(((0.12, 24, 0.15, -0.35), (0.165, 32, 0.19, 0.0), (0.205, 36, 0.19, 0.45))):
        for j in range(cnt):
            a = 2 * math.pi * (j + rng.uniform(-0.3, 0.3) + row * 0.33) / cnt
            radial = V((math.cos(a), 0, math.sin(a))); tang = V((-math.sin(a), 0, math.cos(a))) * -1   # clockwise
            base = V((WC.x, RY - 0.006 - 0.004 * row, WC.z)) + radial * rad
            D = (tang + radial * (out + rng.uniform(-0.2, 0.2)) + N0 * rng.uniform(0.15, 0.4)).normalized()
            N = (N0 + radial * out * 0.6).normalized()
            sprig(wm, rng, base, D, N, L * rng.uniform(0.9, 1.08), 0, [1, 2, 3], nl=0.026)
    for k in range(5):
        a = math.radians(30 + 72 * k + rng.uniform(-8, 8))
        p = V((WC.x + 0.17 * math.cos(a), RY - 0.045, WC.z + 0.17 * math.sin(a)))
        pine_cone(wm, rng, p, V((math.cos(a) * 0.6, -0.7, math.sin(a) * 0.6)), 0.065, 0.042, 5, 0)
    wm.build("Wreath greens, cones and frame", [twig, n1, n2, n3, cone, wire])
    bm = MB()
    for k in range(6):
        a = math.radians(66 + 60 * k + rng.uniform(-6, 6))
        cx, cz = WC.x + 0.19 * math.cos(a), WC.z + 0.19 * math.sin(a)
        for j in range(6):
            aa = j * 2.4; r = 0.013 * math.sqrt(j / 6 + 0.1)
            c = V((cx + r * math.cos(aa), RY - 0.07 - rng.uniform(0, 0.012), cz + r * math.sin(aa)))
            rad = 0.0055 * rng.uniform(0.9, 1.1)
            segs, rings = 10, 6
            vs = [c + V((math.sin(math.pi * ri / rings) * math.cos(2 * math.pi * q / segs), math.sin(math.pi * ri / rings) * math.sin(2 * math.pi * q / segs), math.cos(math.pi * ri / rings))) * rad
                  for ri in range(1, rings) for q in range(segs)]
            vs += [c + V((0, 0, rad)), c + V((0, 0, -rad))]
            top, bot = len(vs) - 2, len(vs) - 1
            fs = [(ri * segs + q, ri * segs + (q + 1) % segs, (ri + 1) * segs + (q + 1) % segs, (ri + 1) * segs + q) for ri in range(rings - 2) for q in range(segs)]
            fs += [(top, (q + 1) % segs, q) for q in range(segs)] + [(bot, (rings - 2) * segs + q, (rings - 2) * segs + (q + 1) % segs) for q in range(segs)]
            bm.add(vs, fs, 0)
            tube(bm, [c + V((0, 0.003, 0)), c + V((0, 0.03, 0))], [0.0008, 0.0008], 1, sides=4)
    bm.build("Wreath berries", [berry, twig])
    # red velvet bow at the bottom of the wreath
    rb = MB(); bc = V((WC.x, RY - 0.085, WC.z - 0.19)); RW = 0.0635; th = 0.001
    for s in (-1, 1):
        for tilt in (0.35, -0.25):
            path = []; wd = []; wid = []
            for j in range(25):
                tt = j / 24; a = 2 * math.pi * tt
                x = s * (0.065 * (1 - math.cos(a)) + 0.004)
                path.append(bc + V((x, -0.022 * math.sin(a) * s + 0.012 * (1 - math.cos(a)), tilt * x * 0.6 + 0.012 * math.sin(a))))
                wd.append(V((0, -0.35, 1))); wid.append(RW * (0.55 + 0.45 * math.sin(math.pi * tt)))
            ribbon(rb, path, wd, wid, th, 0)
            if tilt < 0: break
        path = []; wd = []; wid = []
        for j in range(18):
            tt = j / 17
            path.append(bc + V((s * (0.012 + 0.085 * tt + 0.01 * math.sin(tt * 6)), 0.03 * tt + 0.006 * math.sin(tt * 7), -0.015 - 0.13 * tt)))
            wd.append(V((math.cos(0.25 + 0.35 * tt * s), -0.2 * s * math.sin(tt * 4), 0.12 * s))); wid.append(RW * (0.55 + 0.45 * min(1, tt * 3)))
        ribbon(rb, path, wd, wid, th, 0, notch=True)
    kp = [bc + V((0.0, -0.013 * math.cos(a), 0.017 * math.sin(a))) for a in [2 * math.pi * j / 16 for j in range(17)]]
    ribbon(rb, kp, [V((1, 0, 0))] * 17, [0.036] * 17, 0.0014, 0)
    rb.build("Velvet bow", [velvet])
