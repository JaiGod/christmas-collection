"""Brass French horn (single horn in F layout) standing on its bell, tied with a red satin Christmas bow.
Construction: thin spun-brass bell (~305 mm rim) with rolled, wired rim; bell branch that tapers from the
throat into the large outer wrap; three rotary valves (cylindrical casings with end caps, linkage arms and
spoon finger keys); U-shaped valve slides; an inner wrap of main tubing; conical leadpipe with mouthpiece
receiver and a lathed mouthpiece (cup, rim, shank). Coil plane is XZ; tubing layers are offset in Y so
nothing intersects."""
import math, bmesh, bpy
from mathutils import Vector
import xk

META = dict(name="Brass French Horn with Bow", category="Music & Carols",
            real_size="approx. 440 mm wide x 310 mm deep x 445 mm tall standing on its 305 mm bell",
            description="Lacquered brass French horn with coiled tubing, three rotary valves with finger keys, valve "
                        "slides, mouthpiece and a 305 mm flared bell, tied with a red satin Christmas bow.",
            reference="Standard single/double French horn: 12 mm bore, ~305 mm (12 in) bell, ~3.7 m of F tubing "
                      "in a ~280 mm coil, rotary valves; bow from satin ribbon 22 mm wide")


def catmull(pts, n=8):
    """pts: list of 4-tuples (x,y,z,r). Returns densified list via Catmull-Rom."""
    P = [Vector(p) for p in pts]
    P = [P[0] * 2 - P[1]] + P + [P[-1] * 2 - P[-2]]
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for k in range(n):
            t = k / n
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(P[-2])
    return out


def pipe(name, pts, m, n=8, bres=4):
    """Tube through (x,y,z,r) control points with per-point radius."""
    dense = catmull(pts, n)
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
    cu.bevel_depth = 1.0; cu.bevel_resolution = bres; cu.use_fill_caps = True
    sp = cu.splines.new('POLY'); sp.points.add(len(dense) - 1)
    for p, d in zip(sp.points, dense):
        p.co = (d.x, d.y, d.z, 1.0); p.radius = d.w
    o = xk.link(bpy.data.objects.new(name, cu)); o.data.materials.append(m)
    o = xk.to_mesh(o)
    xk.shade_smooth(o)
    return o


def ribbon(name, pts, wdirs, w, t, m):
    """Flat ribbon strip with real thickness. pts: Vectors along centreline, wdirs: width direction per point."""
    bm = bmesh.new()
    rings = []
    N = len(pts)
    for i, p in enumerate(pts):
        tg = (pts[min(i + 1, N - 1)] - pts[max(i - 1, 0)]).normalized()
        wd = tg.cross(Vector((0, 1, 0))) if wdirs is None else Vector(wdirs[i])
        wd = (wd - tg * wd.dot(tg)).normalized()
        nd = tg.cross(wd).normalized()
        ring = [bm.verts.new(p + wd * sw * w / 2 + nd * sn * t / 2) for sw, sn in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        rings.append(ring)
    for a, b in zip(rings, rings[1:]):
        for k in range(4):
            bm.faces.new((a[k], a[(k + 1) % 4], b[(k + 1) % 4], b[k]))
    bm.faces.new(list(reversed(rings[0]))); bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m)


def build():
    brass = xk.mat("Lacquered brass", (0.88, 0.66, 0.33), rough=0.16, metal=1.0, coat=0.4)
    brass2 = xk.mat("Brass caps", (0.80, 0.60, 0.32), rough=0.26, metal=1.0)
    silver = xk.mat("Nickel silver", (0.78, 0.78, 0.76), rough=0.2, metal=1.0)
    satin = xk.mat("Red satin ribbon", (0.40, 0.004, 0.010), rough=0.38, sheen=0.15)
    bellin = xk.mat("Brass bell inside", (0.86, 0.64, 0.33), rough=0.22, metal=1.0)

    # ---------------- bell (thin flared shell, rim at floor) ----------------
    ZT = 0.215
    def rb(z):
        return 0.0205 + 0.1325 * math.exp(-z / 0.031)
    zs = [ZT * (k / 60) ** 1.6 for k in range(61)]
    outer = [(rb(z), z) for z in zs]
    th = 0.0009
    prof = [(rb(0) - th, 0.0012)] + [(r - th, z + 0.0012) for r, z in outer[1:]][::-1]
    prof = list(reversed(prof))  # inner from throat down
    shell = [(r, z) for r, z in outer]   # outer bottom->top
    inner = [(r - th, z + 0.0012) for r, z in reversed(outer)]  # inner top->bottom
    bell = xk.lathe("Bell", shell + inner, brass, segments=96, cap=False)
    # rolled wired rim
    xk.prim("torus", "Bell rim wire", brass, loc=(0, 0, 0.0028), major_radius=rb(0) - 0.0004, minor_radius=0.0027,
            major_segments=96, minor_segments=12)

    # ---------------- bell branch + outer wrap -> bottom valve ----------------
    C = (-0.125, 0.30)
    R = 0.125
    pts = [(0, 0, ZT - 0.004, 0.0205), (0, 0, 0.25, 0.0185), (0, 0, 0.285, 0.0165)]
    angs = list(range(15, 301, 15))
    for i, a in enumerate(angs):
        f = i / (len(angs) - 1)
        x = C[0] + R * math.cos(math.radians(a)); z = C[1] + R * math.sin(math.radians(a))
        r = 0.0072 + 0.0088 * (1 - f) ** 2.2
        pts.append((x, 0.032 * f, z, r))
    pts += [(-0.045, 0.033, 0.21, 0.0071), (-0.052, 0.034, 0.236, 0.007), (-0.055, 0.026, 0.255, 0.0068)]
    pipe("Bell branch", pts, brass, n=6, bres=5)
    # brace between bell branch and outer wrap
    pipe("Brace", [(-0.003, -0.002, 0.27, 0.0022), (-0.05, -0.004, 0.24, 0.0022), (-0.085, 0.01, 0.185, 0.0022)], brass2, n=4, bres=2)

    # ---------------- rotary valves ----------------
    VX = -0.055
    VZ = [0.255, 0.300, 0.345]
    for z in VZ:
        xk.prim("cylinder", "Valve casing", brass, loc=(VX, 0, z), rot=(math.pi / 2, 0, 0), radius=0.0155, depth=0.050, vertices=32)
        for sy in (-1, 1):
            xk.prim("cylinder", "Valve cap", silver, loc=(VX, sy * 0.0265, z), rot=(math.pi / 2, 0, 0), radius=0.0168, depth=0.004, vertices=32)
        xk.prim("cylinder", "Bumper hub", brass2, loc=(VX, -0.0305, z), rot=(math.pi / 2, 0, 0), radius=0.006, depth=0.005, vertices=16)
        # linkage arm + spoon finger key
        pipe("Linkage", [(VX, -0.033, z, 0.0016), (VX + 0.03, -0.042, z + 0.004, 0.0016), (VX + 0.07, -0.052, z + 0.006, 0.0016),
                         (VX + 0.095, -0.056, z + 0.004, 0.0018)], silver, n=4, bres=2)
        xk.prim("uv_sphere", "Finger key", silver, loc=(VX + 0.104, -0.057, z + 0.003), scale=(0.011, 0.0035, 0.008),
                segments=20, ring_count=10, radius=1.0)
        # U-shaped valve slide pointing into the coil
        pipe("Valve slide", [(VX - 0.012, 0, z + 0.0085, 0.0048), (VX - 0.05, 0, z + 0.0095, 0.0048), (VX - 0.064, 0, z + 0.0055, 0.0048),
                             (VX - 0.067, 0, z, 0.0048), (VX - 0.064, 0, z - 0.0055, 0.0048), (VX - 0.05, 0, z - 0.0095, 0.0048),
                             (VX - 0.012, 0, z - 0.0085, 0.0048)], brass, n=5, bres=3)
        for zz in (z + 0.0085, z - 0.0085):
            xk.prim("cylinder", "Slide ferrule", silver, loc=(VX - 0.024, 0, zz), rot=(0, math.pi / 2, 0), radius=0.0057, depth=0.008, vertices=16)

    # ---------------- inner wrap (main tuning slide loop) on the +Y side ----------------
    Ri = 0.100
    pts = [(VX, 0.028, 0.345, 0.0064), (VX - 0.004, 0.04, 0.37, 0.0065)]
    angs = list(range(70, 400, 18))
    for i, a in enumerate(angs):
        f = i / (len(angs) - 1)
        pts.append((C[0] + Ri * math.cos(math.radians(a)), 0.046 + 0.004 * f, C[1] + Ri * math.sin(math.radians(a)), 0.0066))
    pts += [(-0.035, 0.045, 0.33, 0.0066), (-0.047, 0.036, 0.305, 0.0066), (VX, 0.028, 0.300, 0.0065)]
    pipe("Inner wrap", pts, brass, n=6, bres=4)
    # main tuning slide crook (U) sticking out at the bottom-left of the inner wrap, with ferrules
    pipe("Tuning slide", [(-0.170, 0.046, 0.215, 0.0066), (-0.200, 0.046, 0.188, 0.0066), (-0.214, 0.046, 0.176, 0.0066),
                          (-0.222, 0.046, 0.186, 0.0066), (-0.206, 0.046, 0.208, 0.0066), (-0.186, 0.046, 0.232, 0.0066)], brass, n=6, bres=4)

    # ---------------- leadpipe + mouthpiece on the -Y side ----------------
    lp = [(0.092, -0.046, 0.432, 0.0058), (0.055, -0.046, 0.437, 0.0056), (0.02, -0.046, 0.426, 0.0055),
          (-0.012, -0.044, 0.400, 0.0057), (-0.035, -0.040, 0.372, 0.006), (-0.050, -0.034, 0.352, 0.0062), (VX, -0.026, 0.345, 0.0062)]
    pipe("Leadpipe", lp, brass, n=8, bres=4)
    rec = xk.prim("cylinder", "Mouthpiece receiver", silver, loc=(0.100, -0.046, 0.4318), rot=(0, math.pi / 2, 0),
                  radius=0.0072, depth=0.022, vertices=24)
    mp_prof = [(0.0042, 0.0), (0.0052, 0.012), (0.0058, 0.040), (0.0068, 0.055), (0.0088, 0.066), (0.0108, 0.074),
               (0.0115, 0.078), (0.0108, 0.0805), (0.0085, 0.079), (0.0055, 0.072), (0.0025, 0.066), (0.0025, 0.0)]
    mp = xk.lathe("Mouthpiece", mp_prof, silver, segments=32, cap=False)
    mp.rotation_euler = (0, math.pi / 2, 0); mp.location = (0.100, -0.046, 0.4318)

    # ---------------- red satin bow tied on the bell branch ----------------
    BZ = 0.262
    tr = 0.0186 + 0.0022
    ring = [Vector((tr * math.cos(2 * math.pi * k / 40), tr * math.sin(2 * math.pi * k / 40), BZ)) for k in range(41)]
    ribbon("Bow band", ring, [(0, 0, 1)] * 41, 0.022, 0.0012, satin)
    ky = -tr - 0.006
    for sx in (-1, 1):
        lp_pts = []
        for k in range(41):
            u = 2 * math.pi * k / 40
            # teardrop loop: starts and ends at the knot, reaches 62 mm out
            x = sx * 0.031 * (1 - math.cos(u)) * (1 + 0.15 * math.sin(u))
            z = BZ + 0.023 * math.sin(u) * (0.6 + 0.4 * (1 - math.cos(u)) / 2) + 0.012 * (1 - math.cos(u)) / 2
            y = ky - 0.004 * (1 - math.cos(u)) / 2
            lp_pts.append(Vector((x, y, z)))
        ribbon("Bow loop", lp_pts, [(0, 1, 0)] * 41, 0.026, 0.0012, satin)
        tail = []
        for k in range(16):
            f = k / 15
            tail.append(Vector((sx * (0.004 + 0.032 * f + 0.008 * f * f), ky - 0.003 - 0.006 * math.sin(f * math.pi),
                                BZ - 0.004 - 0.085 * f)))
        ribbon("Bow tail", tail, None, 0.020, 0.0012, satin)
    knot = xk.prim("uv_sphere", "Bow knot", satin, loc=(0, ky - 0.002, BZ), scale=(0.010, 0.0075, 0.0125),
                   segments=24, ring_count=12, radius=1.0)
