"""Vintage cast-iron Christmas tree stand: one-piece cast bowl with a centre spike, three splayed
cast legs with pad feet and wall gussets, three rim bosses carrying wing-head clamp screws, enamel paint.
Reference: 1920s-1950s painted cast-iron tree stands (~16 in across the feet, ~7 in tall, ~6.5 in bowl)."""
import math, bmesh
from mathutils import Vector, Matrix
import xk

META = dict(name="Cast-Iron Tree Stand", category="Tree Decor",
            real_size="43 cm foot circle (38 cm wide), 16.5 cm tall, 17.4 cm bowl rim diameter",
            description="Vintage painted cast-iron Christmas tree stand: red enamel water bowl with a trunk spike, "
                        "gold-lined rim, three splayed green cast legs on pad feet, and three wing-head clamp screws "
                        "threaded through cast rim bosses to grip the trunk.",
            reference="Antique/vintage American & German painted cast-iron tree stands (1920s-1950s), "
                      "typically 14-18 in leg spread, 6-8 in tall, three thumb-screw clamps")

def catmull(pts, n):
    """Catmull-Rom interpolate list of tuples into n samples."""
    P = [Vector(p) for p in pts]
    P = [P[0] * 2 - P[1]] + P + [P[-1] * 2 - P[-2]]
    out = []
    segs = len(P) - 3
    for k in range(n):
        t = k / (n - 1) * segs
        i = min(int(t), segs - 1); u = t - i
        p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3))
    return out

def interp(vals, k):
    """piecewise-linear value at fraction k along a list of control values."""
    f = k * (len(vals) - 1); i = min(int(f), len(vals) - 2); u = f - i
    return vals[i] + (vals[i + 1] - vals[i]) * u

def sweep_rect(name, path_rz, hw, hh, theta, m, n=28):
    """Rectangular-section sweep in the vertical plane at azimuth theta.
    path_rz: (r,z) control points; hw/hh: control-value lists of half width (tangential) / half height."""
    pts = catmull(path_rz, n)
    c, s = math.cos(theta), math.sin(theta)
    side = Vector((-s, c, 0))
    bm = bmesh.new(); rings = []
    for i, p in enumerate(pts):
        k = i / (n - 1)
        q = Vector((p.x * c, p.x * s, p.y))
        if i == 0: t = pts[1] - pts[0]
        elif i == n - 1: t = pts[-1] - pts[-2]
        else: t = pts[i + 1] - pts[i - 1]
        t3 = Vector((t.x * c, t.x * s, t.y)).normalized()
        nrm = side.cross(t3).normalized()
        w = interp(hw, k); h = interp(hh, k)
        rings.append([bm.verts.new(q + side * sx * w + nrm * sy * h)
                      for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    for a, b in zip(rings, rings[1:]):
        for j in range(4):
            bm.faces.new((a[j], a[(j + 1) % 4], b[(j + 1) % 4], b[j]))
    bm.faces.new(list(reversed(rings[0]))); bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, m, smooth=False)
    xk.bevel(o, 0.0022, 2, 35)
    return o

def axial(o, theta, r0, z):
    """lathe built along +Z  ->  lay along radial direction at azimuth theta, starting at radius r0, height z."""
    o.data.transform(Matrix.Rotation(math.pi / 2, 4, 'Y'))       # +Z -> +X
    o.data.transform(Matrix.Translation((r0, 0, 0)))
    o.data.transform(Matrix.Rotation(theta, 4, 'Z'))
    o.data.transform(Matrix.Translation((0, 0, z)))
    return o

def build():
    red = xk.mat("Enamel red", (0.24, 0.013, 0.011), rough=0.42, coat=0.2)
    green = xk.mat("Enamel green", (0.018, 0.11, 0.04), rough=0.45, coat=0.25)
    gold = xk.mat("Gold paint", (0.78, 0.56, 0.2), rough=0.35, metal=0.85)
    iron = xk.mat("Blackened iron", (0.05, 0.048, 0.045), rough=0.45, metal=0.8)
    water = xk.mat("Water", (0.75, 0.85, 0.9), rough=0.03, trans=1.0, ior=1.33)

    # ---------------- bowl (one closed lathe: outer wall up, rolled lip, inner wall down) ----
    prof = [(0, 0.034), (0.045, 0.034), (0.058, 0.038), (0.066, 0.05), (0.072, 0.085), (0.077, 0.125),
            (0.081, 0.146), (0.0855, 0.153), (0.087, 0.158), (0.085, 0.1635), (0.080, 0.165),
            (0.0755, 0.161), (0.073, 0.15), (0.069, 0.12), (0.0645, 0.085), (0.059, 0.055),
            (0.050, 0.0445), (0.035, 0.042), (0, 0.042)]
    bowl = xk.lathe("Bowl", prof, red, segments=96, cap=False)
    bowl.data.materials.append(gold)
    for p in bowl.data.polygons:           # gold-lined rolled lip
        if p.center.z > 0.1505 and math.hypot(p.center.x, p.center.y) > 0.0785:
            p.material_index = 1
    # cast stiffening bead around the bowl, picked out in gold
    xk.prim("torus", "Bead", gold, loc=(0, 0, 0.062), major_radius=0.0675, minor_radius=0.0028,
            major_segments=96, minor_segments=12)
    # trunk spike in the bowl bottom
    xk.lathe("Spike", [(0.011, 0.0415), (0.008, 0.05), (0.0045, 0.066), (0.0008, 0.079), (0, 0.0795)], red, segments=32)
    # water, held 1 mm off the wall
    xk.lathe("Water", [(0, 0.128), (0.0675, 0.128), (0.0675, 0.129), (0, 0.129)], water, segments=96, cap=False)

    for k in range(3):
        th = math.radians(90 + 120 * k)            # legs: one straight back, two forward
        # splayed cast leg: cast onto the bowl side, hugging the wall, then sweeping out to a pad foot
        sweep_rect(f"Leg{k}", [(0.0825, 0.143), (0.079, 0.122), (0.0758, 0.095), (0.0719, 0.07), (0.070, 0.052), (0.082, 0.034),
                               (0.12, 0.022), (0.16, 0.0135), (0.198, 0.0075)],
                   [0.013, 0.012, 0.010, 0.008, 0.007, 0.0065, 0.0058, 0.005, 0.0045],
                   [0.0042, 0.004, 0.004, 0.0042, 0.0048, 0.008, 0.0085, 0.0072, 0.0058], th, green, n=44)
        # pad foot
        c, s = math.cos(th), math.sin(th)
        xk.lathe(f"Foot{k}", [(0, 0), (0.0145, 0), (0.016, 0.0015), (0.0155, 0.0045), (0.0125, 0.0075), (0, 0.0078)],
                 green, segments=40).location = (0.20 * c, 0.20 * s, 0)
        # ---------------- clamp screw assembly (between the legs) ----
        ts = th + math.radians(60)
        zc = 0.142
        # cast boss through the bowl wall
        boss = xk.lathe(f"Boss{k}", [(0, 0), (0.0095, 0), (0.0115, 0.004), (0.0115, 0.022), (0.0105, 0.0255),
                                     (0.0072, 0.0262), (0.0072, 0.0272), (0, 0.0272)], red, segments=32, cap=False)
        axial(boss, ts, 0.069, zc)
        # threaded shank with cupped tip (thread crests as rings, 1.6 mm pitch)
        sh = [(0, 0), (0.0025, 0.0006), (0.0042, 0.0035)]
        x = 0.006
        while x < 0.074:
            sh += [(0.0052, x), (0.0045, x + 0.0008)]
            x += 0.0016
        sh += [(0.0052, 0.075), (0, 0.075)]
        axial(xk.lathe(f"Screw{k}", sh, iron, segments=20, cap=False), ts, 0.034, zc)
        # wing head: hub + two flat cast wings in the vertical plane
        hub = xk.lathe(f"Hub{k}", [(0, 0), (0.0068, 0), (0.0082, 0.003), (0.0082, 0.011), (0.0065, 0.0145),
                                   (0.003, 0.016), (0, 0.016)], iron, segments=28, cap=False)
        axial(hub, ts, 0.1045, zc)
        for sgn in (1, -1):
            bm = bmesh.new()
            outline = [(0.106, 0.0045), (0.1068, 0.011), (0.1085, 0.0175), (0.112, 0.0228), (0.1165, 0.0238),
                       (0.1195, 0.0205), (0.1192, 0.0145), (0.1175, 0.0085), (0.1172, 0.0045)]
            vs = [bm.verts.new((a, -0.0019, sgn * v)) for a, v in outline]
            f = bm.faces.new(vs if sgn < 0 else list(reversed(vs)))
            ext = bmesh.ops.extrude_face_region(bm, geom=[f])
            bmesh.ops.translate(bm, verts=[e for e in ext["geom"] if isinstance(e, bmesh.types.BMVert)], vec=(0, 0.0038, 0))
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            w = xk.from_bmesh(f"Wing{k}{sgn}", bm, iron, smooth=False)
            w.data.transform(Matrix.Rotation(ts, 4, 'Z')); w.data.transform(Matrix.Translation((0, 0, zc)))
            xk.bevel(w, 0.0012, 2, 35)
