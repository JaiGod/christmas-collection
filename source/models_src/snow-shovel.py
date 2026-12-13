"""Classic 18 in snow shovel: spun-aluminium scoop blade with a riveted steel wear strip, 37 in ash handle
and a steel D-grip with a wooden cross-grip, posed as in use (blade flat on the ground).
Blade: 457 mm wide x 340 mm deep, 1.6 mm sheet, pressed lengthwise stiffening ribs, low side walls that
rise into the curved back wall, rolled top edge. Socket: tapered steel ferrule riveted to the back wall
with a brace tongue riveted to the blade floor. Handle meets the blade at ~28 deg (push angle)."""
import math, bmesh
import numpy as np
from mathutils import Vector
import xk

META = dict(name="Snow Shovel", category="Winter Tools",
            real_size="blade 0.457 m (18 in) wide x 0.34 m deep; 37 in (0.94 m) wood handle; ~1.3 m measured along the handle, 1.16 m long x 0.55 m tall as posed",
            description="Classic 18-inch scoop snow shovel: aluminium blade with pressed ribs, side walls and rolled back edge, "
                        "riveted steel wear strip, steel socket and brace, varnished ash handle and steel D-grip with wooden cross-grip.",
            reference="True Temper / Garant-style 18 in aluminium snow shovel with steel wear strip and 37 in wood D-grip handle")

RNG = np.random.default_rng(5)
W = 0.457
T = 0.0016            # blade sheet thickness
ANG = math.radians(28)
WS = 0.0025           # wear strip thickness (blade sits on it)

# ---------------------------------------------------------------- helpers
def sweep(name, pts, prof, m, ups=None, closed=False, uscale=1.0, smooth=True):
    pts = [Vector(p) for p in pts]; n = len(pts)
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    rings, us, acc = [], [], 0.0
    for i, p in enumerate(pts):
        t = (pts[(i + 1) % n] - pts[i - 1]) if closed else (pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)])
        t.normalize()
        u = Vector(ups[i]) if ups is not None else Vector((0, 0, 1))
        u = (u - t * u.dot(t)).normalized(); s = t.cross(u).normalized()
        rings.append([bm.verts.new(p + s * a + u * b) for (a, b) in prof])
        if i: acc += (p - pts[i - 1]).length
        us.append(acc * uscale)
    k = len(prof)
    for i in range(n if closed else n - 1):
        a, b = rings[i], rings[(i + 1) % n]
        u0 = us[i]; u1 = u0 + (pts[(i + 1) % n] - pts[i]).length * uscale
        for j in range(k):
            f = bm.faces.new((a[j], a[(j + 1) % k], b[(j + 1) % k], b[j]))
            for lp, uv in zip(f.loops, ((u0, j / k), (u0, (j + 1) / k), (u1, (j + 1) / k), (u1, j / k))):
                lp[uvl].uv = uv
    if not closed:
        bm.faces.new(list(reversed(rings[0]))); bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m, smooth)

def circle(r, n=24):
    return [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n)) for i in range(n)]

def rrect(w, h, r, nc=3):
    pts = []
    for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        for i in range(nc + 1):
            a = math.radians(a0 + 90 * i / nc); pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts

def rivet(loc, normal, m, r=0.0032):
    o = xk.prim("uv_sphere", "Rivet", m, loc=loc, radius=r, segments=14, ring_count=7)
    o.scale = (1, 1, 0.45)
    o.rotation_euler = Vector(normal).to_track_quat('Z', 'Y').to_euler()
    return o

def ash_texture(nu=1024, nv=128):
    u = np.linspace(0, 1, nu)[None, :]; v = np.linspace(0, 1, nv)[:, None]
    def sn(k, length):
        p = RNG.random(k + 1); return np.interp(np.linspace(0, k, length), np.arange(k + 1), p)
    wob = sn(10, nu)[None, :] * 0.15 + sn(50, nu)[None, :] * 0.02
    rings = np.sin((v * 5.0 + wob) * 2 * np.pi + sn(6, nv)[:, None] * 2)
    late = np.clip(rings, 0, 1) ** 4
    pores = (RNG.random((nv, nu)) < 0.02) * 0.5
    pores = np.maximum(pores, np.roll(pores, 1, axis=1))
    streak = RNG.random((nv, 1)) * 0.25
    base = np.array([0.66, 0.48, 0.27]); dark = np.array([0.42, 0.26, 0.11])
    t = np.clip(late * 0.6 + streak * 0.35 + pores * 0.4, 0, 1)[..., None]
    img = np.ones((nv, nu, 4), np.float32); img[..., :3] = base * (1 - t) + dark * t
    return img

# ---------------------------------------------------------------- blade
def profile(s):
    """centre-line profile of the scoop: s=0 at the front lip, s=1 top of back wall. returns (y, z, ny, nz)"""
    L_floor = 0.235
    Rb = 0.085
    L_arc = Rb * math.radians(80)
    L_wall = 0.04
    tot = L_floor + L_arc + L_wall
    d = s * tot
    if d <= L_floor:
        y = -d; z = WS + 0.006 * (d / L_floor) ** 2          # slight rocker
        ny, nz = 0.0, 1.0
    elif d <= L_floor + L_arc:
        a = (d - L_floor) / Rb                                 # 0..80 deg
        cy, cz = -L_floor, WS + 0.006 + Rb
        y = cy - Rb * math.sin(a); z = cz - Rb * math.cos(a)
        ny, nz = math.sin(a), math.cos(a)
    else:
        a = math.radians(80); e = d - L_floor - L_arc
        cy, cz = -L_floor, WS + 0.006 + Rb
        y0 = cy - Rb * math.sin(a); z0 = cz - Rb * math.cos(a)
        y = y0 - e * math.cos(a); z = z0 + e * math.sin(a)
        ny, nz = math.sin(a), math.cos(a)
    return y, z, ny, nz

def rib_bump(x, s):
    fade = min(1.0, s / 0.10) * max(0.0, min(1.0, (0.62 - s) / 0.12))
    b = 0.0
    for xr in (-0.17, -0.105, -0.045, 0.045, 0.105, 0.17):
        b += math.exp(-((x - xr) / 0.009) ** 2)
    return 0.0035 * b * fade

def blade(M):
    NS, NX = 60, 120
    r_c, h_side = 0.012, 0.028
    cols = []                                    # (kind, param)
    for i in range(6): cols.append(("fl", -(1 - i / 6)))   # left flange: 1 -> 0 (outer to corner)
    for i in range(7): cols.append(("cl", i / 6))          # left corner arc
    for i in range(1, NX): cols.append(("in", -1 + 2 * i / NX))
    for i in range(7): cols.append(("cr", 1 - i / 6))
    for i in range(1, 7): cols.append(("fr", i / 6))
    xin = W / 2 - r_c
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    grid = []
    for j in range(NS + 1):
        s = j / NS
        y, z, ny, nz = profile(s)
        hs = h_side * (0.55 + 0.45 * min(1, s / 0.25))
        row = []
        for kind, p in cols:
            if kind == "in":
                x = p * xin; zz = z + rib_bump(x, s) * nz; yy = y + rib_bump(x, s) * ny
                row.append(bm.verts.new((x, yy, zz)))
            else:
                sg = -1 if kind[1] == "l" else 1
                if kind[0] == "c":
                    phi = (1 - abs(p)) * math.pi / 2
                    off_x = r_c * math.sin(phi); off_n = r_c * (1 - math.cos(phi))
                else:
                    off_x = r_c; off_n = r_c + (hs - r_c) * abs(p)
                row.append(bm.verts.new((sg * (xin + off_x), y + ny * off_n, z + nz * off_n)))
        grid.append(row)
    # fix column order: left corner should go from flange to inside
    nc = len(cols)
    for j in range(NS):
        for i in range(nc - 1):
            f = bm.faces.new((grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]))
            for lp, (a, b) in zip(f.loops, ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))):
                lp[uvl].uv = (a / nc, b / NS)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh("Blade", bm, M["alu"], smooth=True)
    sd = o.modifiers.new("Solid", 'SOLIDIFY'); sd.thickness = T; sd.offset = -1.0
    xk.apply_mods(o)
    # ensure underside sits on the wear strip (lip bottom at z = WS)
    return o

def build():
    M = dict(
        alu=xk.mat("Satin spun aluminium", (0.80, 0.81, 0.82), rough=0.33, metal=1.0),
        steel=xk.mat("Galvanised steel", (0.62, 0.63, 0.64), rough=0.42, metal=1.0),
        black=xk.mat("Black enamelled steel", (0.03, 0.03, 0.032), rough=0.35, metal=0.6, coat=0.3),
        ash=xk.image_mat("Varnished ash handle", ash_texture(), rough=0.3, coat=0.5),
    )
    bl = blade(M)
    # rolled top edge of the back wall
    y_t, z_t, ny, nz = profile(1.0)
    xr = W / 2 - 0.004
    roll = [(x, y_t - 0.0025, z_t + 0.001) for x in np.linspace(-xr, xr, 40)]
    sweep("RolledEdge", roll, circle(0.0042, 12), M["alu"], ups=[(0, 0, 1)] * 40)
    # steel wear strip under the front lip, riveted
    ws_d = 0.036
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * (W - 0.006), v.co.y * ws_d, v.co.z * WS)) + Vector((0, -ws_d / 2 + 0.005, WS / 2))
    wsob = xk.from_bmesh("WearStrip", bm, M["steel"], smooth=False); xk.bevel(wsob, 0.0008, 2, 30)
    for x in np.linspace(-0.19, 0.19, 7):
        rivet((x, -0.016, WS + T + 0.0003), (0, 0, 1), M["steel"], 0.0034)
    # --- handle axis: passes just over the top of the back wall at 28 deg
    d = Vector((0, -math.cos(ANG), math.sin(ANG)))
    P_top = Vector((0, y_t - 0.006, z_t - 0.010))
    A = P_top + d * (-0.155)                       # handle butt, inside socket above the blade floor
    L_h = 0.94
    E = A + d * L_h                                # handle top (into D-grip ferrule)
    hp = [A + d * (L_h * i / 40) for i in range(41)]
    rads = []
    sweep_pts = hp
    handle = sweep("Handle", sweep_pts, circle(0.0155, 24), M["ash"], ups=[(1, 0, 0)] * 41, uscale=1.0)
    # taper the last 9 cm toward the ferrule
    for v in handle.data.vertices:
        tpos = (v.co - A).dot(d)
        if tpos > L_h - 0.09:
            k = 1 - 0.12 * (tpos - (L_h - 0.09)) / 0.09
            c = A + d * tpos
            v.co = c + (v.co - c) * k
    # socket: tapered steel tube over the handle butt
    sp = [A + d * (-0.01 + 0.21 * i / 12) for i in range(13)]
    sock = sweep("Socket", sp, circle(0.0185, 24), M["black"], ups=[(1, 0, 0)] * 13)
    for v in sock.data.vertices:
        tpos = (v.co - A).dot(d); c = A + d * tpos
        k = 1.12 - 0.10 * (tpos + 0.01) / 0.21
        v.co = c + (v.co - c) * k
    rivet(A + d * 0.17 + Vector((0.0205, 0, 0)), (1, 0, 0), M["steel"], 0.003)
    rivet(A + d * 0.17 - Vector((0.0205, 0, 0)), (-1, 0, 0), M["steel"], 0.003)
    # brace: flat steel strap from the socket mouth bent down onto the blade floor (riveted foot)
    def floor_z(y):
        return WS + 0.006 * (min(-y, 0.235) / 0.235) ** 2 + T
    nrm0 = Vector((1, 0, 0)).cross(d).normalized()
    p0 = A + d * 0.03 - nrm0 * 0.0195
    yb = A.y + 0.03
    p1 = Vector((0, yb, floor_z(yb) + 0.0012))
    br = [p0 + (p1 - p0) * (i / 6) for i in range(6)]
    br += [Vector((0, yb + 0.11 * i / 8, floor_z(yb + 0.11 * i / 8) + 0.0012)) for i in range(9)]
    sweep("Brace", br, rrect(0.030, 0.0024, 0.0009, 2), M["black"], ups=[(0, 0, 1)] * len(br), smooth=False)
    for yy in (yb + 0.045, yb + 0.095):
        rivet((0, yy, floor_z(yy) + 0.0026), (0, 0, 1), M["steel"], 0.0036)
    # plate where the socket meets the back wall
    y, z, ny, nz = profile(0.93)
    plate = sweep("SocketPlate", [(-0.04, y + ny * (T + 0.001), z + nz * (T + 0.001)), (0.04, y + ny * (T + 0.001), z + nz * (T + 0.001))],
                  rrect(0.05, 0.0025, 0.001, 2), M["black"], ups=[(0, ny, nz)] * 2, smooth=False)
    for x in (-0.03, 0.03):
        rivet((x, y + ny * (T + 0.0028), z + nz * (T + 0.0028)), (0, ny, nz), M["steel"], 0.0034)
    # --- D-grip: steel ferrule + two flat straps forming the D + wooden cross-grip
    fer = [E + d * (-0.075 + 0.085 * i / 6) for i in range(7)]
    sweep("Ferrule", fer, circle(0.0158, 24), M["black"], ups=[(1, 0, 0)] * 7)
    rivet(E + d * (-0.035) + Vector((0, 0, 0)) + Vector((0.0162, 0, 0)), (1, 0, 0), M["steel"], 0.0028)
    nrm = Vector((1, 0, 0)).cross(d).normalized()  # normal of the D plane
    X = Vector((1, 0, 0))
    gw = 0.062                                     # half inner width of the D
    for sg in (-1, 1):
        pts = []
        for i in range(19):
            t = i / 18
            if t < 0.45:
                q = t / 0.45
                lat = sg * (0.008 + (gw + 0.006 - 0.008) * (math.sin(q * math.pi / 2)) ** 1.3)
                ax = 0.005 + 0.06 * q
            else:
                q = (t - 0.45) / 0.55
                lat = sg * (gw + 0.006)
                ax = 0.065 + 0.075 * q
            pts.append(E + d * ax + X * lat)
        sweep("DStrap", pts, rrect(0.0045, 0.020, 0.0015, 2), M["black"], ups=[nrm] * 19, smooth=True)
    gc = E + d * 0.128
    grip = [gc + X * (-gw - 0.011 + (2 * gw + 0.022) * i / 16) for i in range(17)]
    g = sweep("CrossGrip", grip, circle(0.0155, 24), M["ash"], ups=[nrm] * 17, uscale=1.0)
    for v in g.data.vertices:                      # slightly barrel-shaped for the hand
        xx = v.co.x; c = gc + X * xx
        k = 1 + 0.08 * max(0, 1 - (xx / gw) ** 2)
        v.co = c + (v.co - c) * k
    for sg in (-1, 1):
        rivet(gc + X * sg * (gw + 0.0095), X * sg, M["steel"], 0.0045)
