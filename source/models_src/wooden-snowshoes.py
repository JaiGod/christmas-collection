"""Pair of traditional Huron / Michigan-pattern snowshoes, 10 x 36 in.
Frame: one steam-bent white-ash stick (approx. 18 x 24 mm, varnished) forming a round toe with a ~55 mm upturn,
sides that taper into a long tail where the two ends lie together and are bolted + rawhide-wrapped.
Two mortised ash crossbars split the shoe into toe, centre and heel sections.
Webbing: tri-axial hexagonal weave (crosswise + two 60-degree diagonals) -- heavy 3 mm rawhide in the
centre section, fine 1.6 mm babiche in toe and heel, which hang from a lanyard running inside the frame.
Toe cord (3 wraps) with the toe hole in front of it; leather toe cup, instep strap and buckled heel strap."""
import math, bmesh
import numpy as np
from mathutils import Vector
import xk

META = dict(name="Wooden Snowshoes", category="Winter Wear",
            real_size="each shoe 0.254 m x 0.914 m (10 x 36 in); pair laid side by side 0.56 m x 0.91 m, 0.09 m tall at the bindings",
            description="Pair of Huron-pattern bent-ash snowshoes with hexagonal rawhide webbing (heavy in the centre, "
                        "fine at toe and heel), mortised crossbars, toe cord and toe hole, bolted & wrapped tail, "
                        "and leather toe-cup / heel-strap bindings with brass buckles.",
            reference="Traditional Huron / Michigan wooden snowshoes (e.g. GV / Northern Toboggan 10x36): "
                      "steam-bent white ash, rawhide 'babiche' webbing, 2 crossbars, ~2 in toe upturn")

RNG = np.random.default_rng(11)
L, W = 0.914, 0.254          # outer length / width
FW, FH = 0.018, 0.024        # frame stick width (horizontal) x height
R = W / 2 - FW / 2           # toe radius of frame centre line
Y0 = L / 2 - FW / 2          # toe tip (centre line)
RY = R * 1.25                # toe is a slightly elongated ellipse
YC = Y0 - RY                 # toe arc centre
YJ = -L / 2 + 0.17           # where the two tail ends meet
YT = -L / 2                  # tail end
YU, UP = 0.20, 0.055         # upturn start / height
YB1, YB2 = 0.177, -0.205     # crossbars
YTC = 0.075                  # toe cord
BARW = 0.022

# ---------------------------------------------------------------- geometry helpers
def hw(y):
    """half width of the frame centre line at y"""
    if y >= YC:
        return R * math.sqrt(max(1 - ((y - YC) / RY) ** 2, 0.0))
    if y >= YJ:
        s = (YC - y) / (YC - YJ)
        return FW / 2 + (R - FW / 2) * (1 - s ** 2.3) ** 1.5
    return FW / 2

def lift(y):
    t = min(max((y - YU) / (Y0 - YU), 0.0), 1.0)
    return UP * t * t

def zc(y):
    return FH / 2 + lift(y)

def sweep(name, pts, prof, m, ups=None, closed=False, uscale=1.0, smooth=True):
    """Sweep 2D profile [(side, up)] along pts. ups: per-point up hint (default +Z)."""
    pts = [Vector(p) for p in pts]
    n = len(pts)
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("UVMap")
    rings, us = [], []
    acc = 0.0
    for i, p in enumerate(pts):
        if closed:
            t = pts[(i + 1) % n] - pts[i - 1]
        else:
            t = pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]
        t.normalize()
        u = Vector(ups[i]) if ups is not None else Vector((0, 0, 1))
        u = (u - t * u.dot(t)).normalized()
        s = t.cross(u).normalized()
        rings.append([bm.verts.new(p + s * a + u * b) for (a, b) in prof])
        if i: acc += (p - pts[i - 1]).length
        us.append(acc * uscale)
    k = len(prof)
    segs = n if closed else n - 1
    for i in range(segs):
        a, b = rings[i], rings[(i + 1) % n]
        for j in range(k):
            f = bm.faces.new((a[j], a[(j + 1) % k], b[(j + 1) % k], b[j]))
            u0, u1 = us[i], us[i] + (pts[(i + 1) % n] - pts[i]).length * uscale
            for lp, (uu, vv) in zip(f.loops, ((u0, j / k), (u0, (j + 1) / k), (u1, (j + 1) / k), (u1, j / k))):
                lp[uvl].uv = (uu, vv)
    if not closed:
        bm.faces.new(list(reversed(rings[0]))); bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m, smooth)

def rrect(w, h, r, nc=3):
    pts = []
    for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        for i in range(nc + 1):
            a = math.radians(a0 + 90 * i / nc)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts

def ellipse(w, h, n=6):
    return [(w / 2 * math.cos(2 * math.pi * i / n), h / 2 * math.sin(2 * math.pi * i / n)) for i in range(n)]

def box(name, size, loc, m, bev=0.0015):
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * size[0], v.co.y * size[1], v.co.z * size[2])) + Vector(loc)
    o = xk.from_bmesh(name, bm, m, smooth=False)
    uv = o.data.uv_layers.new(name="UVMap")
    for p in o.data.polygons:
        for li in p.loop_indices:
            co = o.data.vertices[o.data.loops[li].vertex_index].co
            uv.data[li].uv = (co.x * 2.0, (co.z + co.y) * 2.0)
    if bev: xk.bevel(o, bev, 2, 30)
    return o

# ---------------------------------------------------------------- textures
def ash_texture(nu=1024, nv=128):
    """u = along the stick (lengthwise grain), v = around the section."""
    u = np.linspace(0, 1, nu)[None, :]; v = np.linspace(0, 1, nv)[:, None]
    def sn(k, length):
        p = RNG.random(k + 1); return np.interp(np.linspace(0, k, length), np.arange(k + 1), p)
    wob = sn(14, nu)[None, :] * 0.12 + sn(60, nu)[None, :] * 0.02
    rings = np.sin((v * 7.0 + wob) * 2 * np.pi + sn(6, nv)[:, None] * 2)
    late = np.clip(rings, 0, 1) ** 4
    pores = (RNG.random((nv, nu)) < 0.02) * 0.5
    pores = np.maximum(pores, np.roll(pores, 1, axis=1))
    streak = RNG.random((nv, 1)) * 0.25
    base = np.array([0.62, 0.45, 0.25]); dark = np.array([0.40, 0.25, 0.11])
    t = np.clip(late * 0.65 + streak * 0.35 + pores * 0.4, 0, 1)[..., None]
    img = np.ones((nv, nu, 4), np.float32); img[..., :3] = base * (1 - t) + dark * t
    return img

def rawhide_texture(n=256):
    u = np.linspace(0, 1, n)[None, :]; v = np.linspace(0, 1, 32)[:, None]
    blot = np.interp(np.linspace(0, 20, n), np.arange(21), RNG.random(21))[None, :]
    base = np.array([0.56, 0.38, 0.17]); dark = np.array([0.36, 0.22, 0.09])
    t = np.clip(blot * 0.55 + RNG.random((32, n)) * 0.12 + np.abs(v - 0.5) * 0.25, 0, 1)[..., None]
    img = np.ones((32, n, 4), np.float32); img[..., :3] = base * (1 - t) + dark * t
    return img

# ---------------------------------------------------------------- one snowshoe
def frame_centerline():
    pts = []
    ys = list(np.linspace(YT, YC, 70))
    left = [(-hw(y), y) for y in ys]
    arc = [(-R * math.cos(a), YC + RY * math.sin(a)) for a in np.linspace(0, math.pi, 49)[1:-1]]
    right = [(hw(y), y) for y in reversed(ys)]
    for (x, y) in left + arc + right:
        pts.append((x, y, zc(y)))
    return pts

def inside(x, y, sec):
    hwi = hw(y) - FW / 2 - 0.0012
    if abs(x) >= hwi: return False
    if sec == "toe": return YB1 + BARW / 2 < y < Y0
    if sec == "heel": return YT < y < YB2 - BARW / 2
    if YB2 + BARW / 2 < y < YB1 - BARW / 2:
        # toe hole: open window in front of the toe cord
        if abs(x) < 0.047 and YTC + 0.006 < y < YB1 - BARW / 2: return False
        return True
    return False

def lace_section(sec, d, prof, mat, phase):
    """Tri-axial (hexagonal) weave: 3 strand families at 60 deg, kagome offsets."""
    ylo, yhi = {"toe": (YB1, Y0), "centre": (YB2, YB1), "heel": (YT, YB2)}[sec]
    yc = (ylo + yhi) / 2
    objs = []
    step = 0.0025
    for k, ang in enumerate((0.0, 60.0, 120.0)):
        a = math.radians(ang)
        dvec = np.array([math.cos(a), math.sin(a)]); nvec = np.array([-math.sin(a), math.cos(a)])
        off = (d / 2 if k == 2 else 0.0) + phase
        pts_all = []
        for i in range(-40, 41):
            c = np.array([0.0, yc]) + nvec * (i * d + off)
            run = []
            for s in np.arange(-0.6, 0.6, step):
                p = c + dvec * s
                if inside(p[0], p[1], sec):
                    run.append((s, p))
                else:
                    if len(run) > 2: pts_all.append(run)
                    run = []
            if len(run) > 2: pts_all.append(run)
        for run in pts_all:
            # resample every ~d/2 with an over/under undulation
            s0, s1 = run[0][0] - step * 0.6, run[-1][0] + step * 0.6
            nseg = max(2, int((s1 - s0) / (d / 3)))
            P, U = [], []
            for j in range(nseg + 1):
                s = s0 + (s1 - s0) * j / nseg
                p = c_of(run, s, dvec)
                z = zc(p[1]) + 0.0007 * math.sin(2 * math.pi * s / d * 1.5 + k * 2.1)
                P.append((p[0], p[1], z)); U.append((0, 0, 1))
            objs.append(sweep(f"Lace_{sec}", P, prof, mat, U, uscale=3.0))
    return objs

def c_of(run, s, dvec):
    s_a, p_a = run[0]
    return p_a + dvec * (s - s_a)

def join(objs, name):
    objs = [o for o in objs if o is not None]
    if not objs: return None
    import bpy
    for o in bpy.context.selected_objects: o.select_set(False)
    for o in objs: o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    o = bpy.context.active_object; o.name = name
    return o

def snowshoe(tag, M):
    parts = []
    # ---- frame (one bent stick)
    cl = frame_centerline()
    fr = sweep("Frame", cl, rrect(FW, FH, 0.005, 3), M["ash"], uscale=2.0)
    parts.append(fr)
    # ---- crossbars (mortised: run 6 mm into the frame)
    for yb, hgt in ((YB1, 0.013), (YB2, 0.013)):
        xin = hw(yb) - FW / 2 + 0.006
        parts.append(box("Crossbar", (2 * xin, BARW, hgt), (0, yb, zc(yb) + 0.002), M["ash"], 0.002))
    # ---- tail: bolts + rawhide wrap where the frame ends lie together
    for yb in (YT + 0.035, YJ - 0.04):
        parts.append(xk.prim("cylinder", "TailBolt", M["brass"], loc=(0, yb, FH / 2), radius=0.0042, depth=FH + 0.003, vertices=16))
    for i in range(6):
        yw = YJ - 0.085 - i * 0.0045
        pts = [(0.0215 * math.cos(a), yw, FH / 2 + 0.0155 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 25)[:-1]]
        parts.append(sweep("TailWrap", pts, ellipse(0.0035, 0.0012, 6), M["hide"], closed=True, uscale=3.0))
    # ---- lanyard (fine cord inside the frame carrying toe & heel lacing)
    for sec, y_a, y_b in (("toe", YB1 + BARW / 2, Y0), ("heel", YJ - 0.06, YB2 - BARW / 2)):
        P = []
        for x, y, z in cl:
            if y_a + 0.002 < y < y_b:
                h = hw(y); sgn = 1 if x >= 0 else -1
                if sec == "toe" and y > YC:
                    # pull radially inward on the toe arc
                    a = math.atan2((y - YC) / RY, x / R)
                    P.append(((R - FW / 2 - 0.0035) * math.cos(a), YC + (RY - FW / 2 - 0.0035) * math.sin(a), z))
                else:
                    P.append((sgn * (h - FW / 2 - 0.0035), y, z))
        if len(P) > 3:
            if sec == "heel":
                # split into the two sides (left / right of the tail)
                Lft = [p for p in P if p[0] < 0]; Rgt = [p for p in P if p[0] > 0]
                for side in (Lft, Rgt):
                    side.sort(key=lambda p: p[1])
                    if len(side) > 3: parts.append(sweep("Lanyard", side, ellipse(0.0024, 0.0024, 6), M["hide"], uscale=3.0))
            else:
                parts.append(sweep("Lanyard", P, ellipse(0.0024, 0.0024, 6), M["hide"], uscale=3.0))
    # ---- webbing
    fine = ellipse(0.0017, 0.0009, 6)
    heavy = ellipse(0.0032, 0.0012, 6)
    lace = []
    lace += lace_section("toe", 0.016, fine, M["hide"], 0.003)
    lace += lace_section("centre", 0.026, heavy, M["hide"], 0.0)
    lace += lace_section("heel", 0.016, fine, M["hide"], 0.005)
    # toe-hole side reinforcements (doubled lengthwise strands) and toe cord (3 wraps)
    for sx in (-0.048, 0.048):
        for dx in (-0.0022, 0.0022):
            P = [(sx + dx, y, zc(y) + 0.0004) for y in np.linspace(YTC, YB1 - BARW / 2 + 0.002, 8)]
            lace.append(sweep("ToeHoleEdge", P, heavy, M["hide"], uscale=3.0))
    xin = hw(YTC) - FW / 2
    for i, dy in enumerate((-0.0042, 0.0, 0.0042)):
        P = [(x, YTC + dy, zc(YTC) + 0.0012 + 0.0006 * math.sin(x * 120 + i)) for x in np.linspace(-xin - 0.004, xin + 0.004, 24)]
        lace.append(sweep("ToeCord", P, ellipse(0.0042, 0.0042, 8), M["hide"], uscale=3.0))
    parts.append(join(lace, "Webbing"))
    # ---- binding: leather toe cup over the toe cord
    zb = zc(YTC) + 0.003
    arc = []
    for a in np.linspace(0, math.pi, 21):
        x = 0.056 * math.cos(a); z = zb + 0.046 * math.sin(a) ** 0.85
        arc.append((x, YTC + 0.03, z))
    ups = [(p[0], 0, (p[2] - zb) * 1.2 + 0.001) for p in arc]
    parts.append(sweep("ToeCup", arc, rrect(0.075, 0.004, 0.0015, 2), M["leather"], ups, uscale=3.0))
    # instep strap (crosses the foot behind the cup)
    arc2 = []
    for a in np.linspace(0.05, math.pi - 0.05, 21):
        x = 0.058 * math.cos(a); z = zb + 0.072 * math.sin(a) ** 0.8
        arc2.append((x, YTC - 0.035 + 0.015 * math.sin(a), z))
    ups2 = [(p[0], 0, (p[2] - zb) * 1.2) for p in arc2]
    parts.append(sweep("InstepStrap", arc2, rrect(0.024, 0.0035, 0.0012, 2), M["leather"], ups2, uscale=3.0))
    # heel strap: loop from the cup sides back round the heel, band standing on edge
    heel = []
    for t in np.linspace(-1, 1, 41):
        ang = t * math.pi / 2                          # -90..90 deg
        x = 0.056 * math.sin(ang)
        y = (YTC + 0.02) - 0.19 * math.cos(ang)        # back of heel at y = YTC - 0.17
        z = zb + 0.032 + 0.012 * math.cos(ang)
        heel.append((x, y, z))
    # sides run forward along the foot to the cup: add straight approach
    front_r = [(0.058, YTC + 0.03, zb + 0.015)]
    front_l = [(-0.058, YTC + 0.03, zb + 0.015)]
    heel = front_l + [heel[0]] + heel[1:-1] + [heel[-1]] + front_r
    parts.append(sweep("HeelStrap", heel, rrect(0.0035, 0.022, 0.0012, 2), M["leather"], uscale=3.0))
    # brass roller buckle on the right side of the heel strap
    bi = len(heel) // 2 + 12
    bx, by, bz = heel[bi]
    buck = []
    for (a, b) in ((0, 0), (0, 1), (1, 1), (1, 0)):
        buck.append((bx + 0.004, by - 0.012 + a * 0.024, bz - 0.014 + b * 0.028))
    parts.append(sweep("Buckle", buck, ellipse(0.0028, 0.0028, 8), M["brass"], ups=[(1, 0, 0)] * 4, closed=True))
    parts.append(sweep("BuckleTongue", [(bx + 0.0055, by, bz), (bx + 0.0055, by + 0.016, bz)], ellipse(0.0018, 0.0018, 6), M["brass"]))
    return parts

def build():
    import bpy
    M = dict(
        ash=xk.image_mat("Varnished bent ash", ash_texture(), rough=0.32, coat=0.5),
        hide=xk.image_mat("Rawhide babiche", rawhide_texture(), rough=0.42, coat=0.25),
        leather=xk.mat("Oiled harness leather", (0.16, 0.07, 0.03), rough=0.55, coat=0.15),
        brass=xk.mat("Brass hardware", (0.80, 0.62, 0.32), rough=0.3, metal=1.0),
    )
    for sx in (-0.152, 0.152):
        parts = snowshoe("L" if sx < 0 else "R", M)
        for o in parts:
            if o is None: continue
            o.location.x += sx
