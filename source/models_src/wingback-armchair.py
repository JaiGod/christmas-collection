"""Red velvet wingback armchair: diamond button-tufted inner back, rolled (scroll) arms with welted
front panels, curved wings, loose seat cushion with piping, turned walnut front legs with brass cups,
splayed square back legs, and a folded tartan throw draped over the right arm.
Reference: classic English / Queen Anne-style wingback armchairs (e.g. Dunelm Oswald, Wayfair Beaumont
81 cm tufted wingback): approx. 80 cm wide, 85-88 cm deep, 105-110 cm high, seat height ~47 cm,
arm height ~63-65 cm, leg height ~16 cm."""
import math
import numpy as np
import bpy, bmesh
import xk

META = dict(name="Red Velvet Wingback Armchair", category="Cosy Home",
            real_size="approx. 81 cm wide (85 cm incl. draped throw) x 92 cm deep x 107 cm high; seat height 48 cm, arm height 64 cm",
            description="Traditional wingback armchair in deep red velvet with a diamond button-tufted back, rolled scroll arms with piped front panels, sweeping wings and a piped loose seat cushion. Turned walnut front legs on brass cups and splayed square back legs. A red/green tartan wool throw is folded over the right arm with its fringe hanging down.",
            reference="Classic English/Queen Anne wingback chairs such as Dunelm Oswald and Wayfair Beaumont 81 cm tufted wingback (~80 W x 86 D x 106 H cm, seat ~47 cm)")

# ---------------------------------------------------------------- tartan (for the throw)
COL = dict(R=(0.42, 0.018, 0.022), G=(0.018, 0.105, 0.045), K=(0.012, 0.012, 0.014), Y=(0.70, 0.52, 0.12))
SETT = [("R", 56), ("G", 22), ("K", 4), ("G", 22), ("R", 8), ("Y", 2), ("R", 8), ("K", 10)]
SETT_M = 0.16

def sett_threads():
    half = []
    for c, n in SETT: half += [c] * n
    return half + half[::-1]

def tartan_image(px=2):
    th = sett_threads(); n = len(th)
    cols = np.array([COL[c] for c in th], np.float32)
    i, j = np.mgrid[0:n, 0:n]
    img = np.where((((i + j) // 2) % 2 == 0)[..., None], cols[j], cols[i])
    img = np.repeat(np.repeat(img, px, 0), px, 1)
    k = img.copy()
    for sh in ((1, 0), (-1, 0), (0, 1), (0, -1)): k += np.roll(img, sh, (0, 1))
    img = k / 5 * (0.9 + 0.2 * np.random.default_rng(4).random(img.shape[:2]))[..., None]
    out = np.ones(img.shape[:2] + (4,), np.float32); out[..., :3] = img
    return out

# ---------------------------------------------------------------- helpers
def grid_mesh(name, P, UV=None, m=None):
    nr, nc = P.shape[:2]
    idx = np.arange(nr * nc).reshape(nr, nc)
    f = np.stack([idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()], 1)
    me = bpy.data.meshes.new(name)
    me.from_pydata(P.reshape(-1, 3).tolist(), [], f.tolist())
    if UV is not None:
        uvl = me.uv_layers.new(name="UVMap")
        vi = np.zeros(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", vi)
        uvl.data.foreach_set("uv", UV.reshape(-1, 2)[vi].ravel().astype(np.float32))
    me.update()
    o = xk.link(bpy.data.objects.new(name, me)); xk.shade_smooth(o)
    if m: xk.assign(o, m)
    return o

def rbox(name, ctr, size, m, bw=0.02, seg=4, rot=(0, 0, 0)):
    o = xk.prim("cube", name, m, loc=ctr, rot=rot, scale=(size[0] / 2, size[1] / 2, size[2] / 2))
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    xk.bevel(o, bw, seg, 30); xk.shade_smooth(o)
    return o

def prism(name, pts, axis_lo, axis_hi, m, axis='X', bw=0.015, seg=4):
    """2D outline pts (a,b) extruded along an axis. axis 'X': pts=(y,z); axis 'Y': pts=(x,z)."""
    bm = bmesh.new()
    def P(a, b, w):
        return (w, a, b) if axis == 'X' else (a, w, b)
    lo = [bm.verts.new(P(a, b, axis_lo)) for a, b in pts]
    hi = [bm.verts.new(P(a, b, axis_hi)) for a, b in pts]
    bm.faces.new(lo); bm.faces.new(hi[::-1])
    n = len(pts)
    for i in range(n):
        bm.faces.new((lo[i], lo[(i + 1) % n], hi[(i + 1) % n], hi[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, m, smooth=True)
    md = xk.bevel(o, bw, seg, 40)
    return o

def catmull(pts, n=6, closed=False):
    P = [np.array(p, float) for p in pts]
    out = []
    N = len(P)
    rng_ = range(N) if closed else range(N - 1)
    for i in rng_:
        p0 = P[(i - 1) % N] if (closed or i > 0) else P[i]
        p1 = P[i]; p2 = P[(i + 1) % N]
        p3 = P[(i + 2) % N] if (closed or i + 2 < N) else P[(i + 1) % N]
        for k in range(n):
            t = k / n
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    if not closed: out.append(P[-1])
    return [tuple(p) for p in out]

# ---------------------------------------------------------------- build
RECL = 0.18                       # back recline (dy/dz) ~10 deg

def build():
    velvet = xk.mat("Red velvet", (0.22, 0.006, 0.012), rough=0.85, sheen=0.0)
    vb = velvet.node_tree.nodes["Principled BSDF"]
    vb.inputs["Sheen Weight"].default_value = 0.8
    vb.inputs["Sheen Tint"].default_value = (0.85, 0.12, 0.14, 1)
    vb.inputs["Sheen Roughness"].default_value = 0.35
    welt = xk.mat("Velvet welt", (0.20, 0.006, 0.011), rough=0.8)
    wood = xk.mat("Walnut", (0.11, 0.05, 0.022), rough=0.32, coat=0.4)
    brass = xk.mat("Brass", (0.80, 0.60, 0.30), rough=0.28, metal=1.0)

    # ---- legs: turned front legs on brass cups, splayed square back legs
    lp = [(0, 0.022), (0.016, 0.022), (0.0175, 0.03), (0.0145, 0.045), (0.016, 0.06), (0.0205, 0.072), (0.0215, 0.082),
          (0.016, 0.095), (0.0145, 0.104), (0.019, 0.112), (0.024, 0.122), (0.021, 0.132), (0.025, 0.140),
          (0.027, 0.145), (0.027, 0.162), (0, 0.162)]
    cup = [(0, 0.0), (0.0165, 0.0), (0.0175, 0.004), (0.0175, 0.020), (0.0163, 0.024), (0, 0.024)]
    for sx in (-1, 1):
        leg = xk.lathe(f"Leg_front_{sx}", lp, wood, segments=32); leg.location = (sx * 0.31, -0.34, 0)
        c = xk.lathe(f"Leg_cup_{sx}", cup, brass, segments=32); c.location = (sx * 0.31, -0.34, 0)
        bm = bmesh.new()
        top = [(-0.02, -0.02), (0.02, -0.02), (0.02, 0.02), (-0.02, 0.02)]
        bot = [(-0.013, -0.013), (0.013, -0.013), (0.013, 0.013), (-0.013, 0.013)]
        vb = [bm.verts.new((sx * 0.31 + a, 0.375 + b, 0.0)) for a, b in bot]
        vt = [bm.verts.new((sx * 0.31 + a, 0.33 + b, 0.165)) for a, b in top]
        bm.faces.new(vb[::-1]); bm.faces.new(vt)
        for i in range(4): bm.faces.new((vb[i], vb[(i + 1) % 4], vt[(i + 1) % 4], vt[i]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bl = xk.from_bmesh(f"Leg_back_{sx}", bm, wood, smooth=False); xk.bevel(bl, 0.003, 2, 30)

    # ---- seat deck / frame, loose cushion with piping
    rbox("Seat_frame", (0, -0.02, 0.265), (0.74, 0.78, 0.21), velvet, 0.025, 4)
    cz0, cz1 = 0.37, 0.48
    cy0, cy1 = -0.425, 0.215
    rbox("Seat_cushion", (0, (cy0 + cy1) / 2, (cz0 + cz1) / 2), (0.508, cy1 - cy0, cz1 - cz0), velvet, 0.03, 5)
    for zz in (cz0 + 0.006, cz1 - 0.006):
        hw, hy0, hy1, rr = 0.254, cy0, cy1, 0.028
        pts = []
        for (cx, cy, a0) in ((hw - rr, hy0 + rr, -90), (hw - rr, hy1 - rr, 0), (-hw + rr, hy1 - rr, 90), (-hw + rr, hy0 + rr, 180)):
            for k in range(4):
                a = math.radians(a0 + k * 30)
                pts.append((cx + (rr + 0.001) * math.cos(a), cy + (rr + 0.001) * math.sin(a), zz))
        xk.tube(f"Cushion_welt_{zz:.2f}", pts, 0.0045, welt, res=4, bevel_res=2, closed=True)

    # ---- arms: upholstered arm body + outward scroll roll + piped scroll front panel
    RC = (0.336, 0.575); RR = 0.068
    for sx in (-1, 1):
        rbox(f"Arm_body_{sx}", (sx * 0.315, -0.045, 0.36), (0.12, 0.75, 0.40), velvet, 0.015, 3)
        roll = xk.prim("cylinder", f"Arm_roll_{sx}", velvet, loc=(sx * RC[0], -0.065, RC[1]), rot=(math.pi / 2, 0, 0),
                       radius=RR, depth=0.73, vertices=48)
        xk.bevel(roll, 0.01, 3, 30)
        # scroll panel outline (x, z)
        out = [(0.257, 0.17), (0.374, 0.17), (0.374, 0.52)]
        R2 = RR + 0.007
        a0 = -math.degrees(math.acos((0.374 - RC[0]) / R2))
        for k in range(25):
            a = math.radians(a0 + (180 - a0) * k / 24)
            out.append((RC[0] + R2 * math.cos(a), RC[1] + R2 * math.sin(a)))
        out.append((0.257, 0.53))
        pts = [(sx * x, z) for x, z in out]
        if sx < 0: pts = pts[::-1]
        prism(f"Arm_panel_{sx}", pts, -0.447, -0.427, velvet, axis='Y', bw=0.006, seg=3)
        # welt runs up the outer side, round the scroll and down the inner side (open at the floor rail)
        wo = [(0.374, 0.19), (0.374, 0.30), (0.374, 0.41)] + out[2:-1] + [(0.257, 0.45), (0.257, 0.36)]
        loop = [(sx * x, -0.449, z) for x, z in wo]
        xk.tube(f"Arm_panel_welt_{sx}", loop, 0.0045, welt, res=3, bevel_res=2)

    # ---- back: reclined outer back panel
    zc = 0.705
    yc = 0.21 + (zc - 0.46) * RECL + 0.088
    ang = -math.atan(RECL)
    rbox("Back_outer", (0, yc, zc), (0.76, 0.095, 0.73), velvet, 0.03, 5, rot=(ang, 0, 0))

    # ---- tufted inner back (diamond tufting, buttons, pleats)
    nu, nv = 100, 120
    U = np.linspace(-1, 1, nu); Vv = np.linspace(0, 1, nv)
    UU, VV = np.meshgrid(U, Vv)
    X = UU * 0.262
    Z = 0.46 + VV * 0.56
    Y = 0.21 + (Z - 0.46) * RECL
    puff = 0.045 * np.sqrt(np.clip(1 - UU ** 2, 0, 1)) * np.sqrt(np.clip(np.sin(np.pi * np.clip(VV * 0.92 + 0.08, 0, 1)), 0, 1))
    Y = Y - puff
    rows = [0.60, 0.72, 0.84, 0.96]
    btn = []
    for i, z in enumerate(rows):
        xs = (-0.18, -0.06, 0.06, 0.18) if i % 2 == 0 else (-0.12, 0.0, 0.12)
        for x in xs: btn.append((x, z, i))
    D = np.zeros_like(X)
    for (bx, bz, _) in btn:
        D += 0.032 * np.exp(-(((X - bx) ** 2 + (Z - bz) ** 2) / 0.022 ** 2))
    def crease(ax, az, bx, bz, depth=0.013, w=0.007):
        vx, vz = bx - ax, bz - az
        t = np.clip(((X - ax) * vx + (Z - az) * vz) / (vx * vx + vz * vz), 0, 1)
        d = np.hypot(X - (ax + t * vx), Z - (az + t * vz))
        return depth * np.exp(-(d / w) ** 2)
    C = np.zeros_like(X)
    for (ax, az, ai) in btn:
        for (bx, bz, bi) in btn:
            if bi == ai + 1 and abs(bx - ax) < 0.07:
                C = np.maximum(C, crease(ax, az, bx, bz))
        if ai == len(rows) - 1:
            C = np.maximum(C, crease(ax, az, ax, 1.03, 0.009))
        if ai == 0:
            C = np.maximum(C, crease(ax, az, ax, 0.45, 0.009))
    D = np.maximum(D, C)
    # fade tufting depth toward the edges where the fabric wraps the frame
    edge = np.clip((1 - np.abs(UU)) / 0.12, 0, 1) * np.clip((1 - VV) / 0.05, 0, 1)
    Y = Y + D * edge
    P = np.stack([X, Y, Z], -1)
    ib = grid_mesh("Back_inner_tufted", P, None, velvet)
    sd = ib.modifiers.new("Solid", 'SOLIDIFY'); sd.thickness = 0.05; sd.offset = 1.0
    for (bx, bz, _) in btn:
        yb = 0.21 + (bz - 0.46) * RECL - 0.045 * math.sqrt(max(0, 1 - (bx / 0.262) ** 2)) * math.sqrt(max(0, math.sin(math.pi * ((bz - 0.46) / 0.56 * 0.92 + 0.08)))) + 0.032 - 0.004
        xk.prim("uv_sphere", f"Button_{bx:.2f}_{bz:.2f}", velvet, loc=(bx, yb, bz), rot=(ang, 0, 0),
                scale=(1, 0.5, 1), radius=0.0105, segments=16, ring_count=8)

    # ---- wings (YZ outline extruded in X) with welt along the outer front edge
    wing_pts = [(0.40, 0.60), (0.12, 0.615), (-0.05, 0.66), (-0.125, 0.74), (-0.145, 0.835), (-0.115, 0.925),
                (-0.03, 0.99), (0.10, 1.03), (0.25, 1.05), (0.40, 1.05)]
    curve = catmull(wing_pts, 6)
    poly = curve[:]
    for sx in (-1, 1):
        lo, hi = (0.300, 0.378) if sx > 0 else (-0.378, -0.300)
        prism(f"Wing_{sx}", poly, lo, hi, velvet, axis='X', bw=0.022, seg=4)
        edge_pts = [(sx * 0.379, y, z) for (y, z) in curve[4:-3]]
        xk.tube(f"Wing_welt_{sx}", edge_pts, 0.0045, welt, res=3, bevel_res=2)

    # ---- tartan throw folded over the right arm
    wool = xk.image_mat("Throw tartan", tartan_image(), rough=0.95)
    wool.node_tree.nodes["Principled BSDF"].inputs["Sheen Weight"].default_value = 0.12
    ro = RR + 0.010
    sec = [(0.175, 0.4865), (0.215, 0.4875), (0.239, 0.497), (0.246, 0.53), (0.250, 0.565)]
    for k in range(1, 26):
        a = math.radians(180 - 180 * k / 25)
        sec.append((RC[0] + ro * math.cos(a), RC[1] + ro * math.sin(a)))
    sec += [(RC[0] + ro + 0.003, 0.52), (RC[0] + ro + 0.004, 0.44), (RC[0] + ro + 0.002, 0.36), (RC[0] + ro - 0.001, 0.29)]
    sec = np.array(catmull(sec, 3))
    seglen = np.r_[0, np.cumsum(np.hypot(*np.diff(sec, axis=0).T))]
    S = seglen[-1]
    nc = 60
    W = 0.40
    ys = np.linspace(-W / 2, W / 2, nc) - 0.08
    nr = len(sec)
    Pt = np.zeros((nr, nc, 3)); UVt = np.zeros((nr, nc, 2))
    for i in range(nr):
        x, z = sec[i]
        j0, j1 = max(i - 1, 0), min(i + 1, nr - 1)
        tx, tz = sec[j1] - sec[j0]; L = math.hypot(tx, tz); nx, nz = tz / L, -tx / L   # outward-ish normal
        if nx * (x - RC[0]) + nz * (z - RC[1]) < 0: nx, nz = -nx, -nz
        s = seglen[i]
        hang = np.clip((s - (S - 0.26)) / 0.26, 0, 1)            # outer hanging drop
        tuck = np.clip((0.09 - s) / 0.09, 0, 1)                   # inner end on the cushion
        amp = 0.0025 + 0.014 * hang ** 1.3 + 0.004 * tuck
        rip = amp * (0.5 + 0.5 * np.sin((ys + 0.08) / W * 2 * np.pi * 2.6 + 0.6 + 2.0 * hang))
        if hang <= 0 and tuck <= 0:
            rip = rip * 0.5
        Pt[i, :, 0] = x + nx * rip * (1 if tuck <= 0 else 0.3)
        Pt[i, :, 1] = ys + 0.012 * hang * np.sin(ys * 9)
        Pt[i, :, 2] = z + nz * rip * (1 if tuck <= 0 else 0.3)
        UVt[i, :, 0] = s / SETT_M; UVt[i, :, 1] = (ys + 0.3) / SETT_M
    th = grid_mesh("Throw", Pt, UVt, wool)
    sd = th.modifiers.new("Solid", 'SOLIDIFY'); sd.thickness = 0.006; sd.offset = 0.0
    xk.bevel(th, 0.002, 2, 50)
    # fringe on both ends
    fm = {c: xk.mat("Fringe " + c, COL[c], rough=0.95, sheen=0.12) for c in COL}
    thr = sett_threads()
    rng = np.random.default_rng(3)
    for j in range(32):
        jj = int(j / 31 * (nc - 1))
        y = ys[jj]
        c = thr[int(((y + 0.3) / SETT_M) * len(thr)) % len(thr)]
        bx, bz = Pt[-1, jj, 0], Pt[-1, jj, 2]
        by = Pt[-1, jj, 1]
        jt = rng.uniform(-0.004, 0.004, 4)
        xk.tube(f"ThrowFringe_out_{j}", [(bx, by, bz + 0.004), (bx + 0.002 + jt[0], by + jt[1], bz - 0.03),
                                          (bx + 0.006 + jt[2], by + jt[3], bz - 0.07)], 0.0015, fm[c], res=4, bevel_res=1)
        ix, iz = Pt[0, jj, 0], Pt[0, jj, 2]
        iy = Pt[0, jj, 1]
        xk.tube(f"ThrowFringe_in_{j}", [(ix + 0.004, iy, iz), (ix - 0.03, iy + jt[0], 0.4828),
                                         (ix - 0.07 + jt[1], iy + jt[2] * 1.5, 0.4826)], 0.0015, fm[c], res=4, bevel_res=1)
