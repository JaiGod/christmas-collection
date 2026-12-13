"""Open pine cone, lightly snow-tipped.
Reference: open Ponderosa-type pine cone (~10-11 cm tall, ~8 cm across open). Woody seed scales emerge on
the golden-angle (137.5 deg) phyllotaxis, which produces the visible 8 / 13 parastichy spirals. Each scale is a thin
woody blade that widens and thickens at its outer end into the diamond-shaped apophysis with a small central
umbo prickle; base scales are small and reflexed, the middle scales largest and spread wide, tip scales small and
still pointing upward."""
import math, random, bmesh
import xk

META = dict(name="Snow-Tipped Pine Cone", category="Natural Decor", real_size="approx. 115 mm tall x 95 mm wide (open)",
            description="Open woody pine cone; ~120 seed scales on a golden-angle spiral (8/13 parastichies), each with a "
                        "thickened diamond apophysis and umbo, with light snow resting on the upward-facing scale tips.",
            reference="Open Ponderosa / Scots-type pine cone; Fibonacci phyllotaxis of conifer cone scales")

GOLD = math.radians(137.50776)

def smooth(a, b, x):
    t = min(1, max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t)

def halfwidth(u, W):
    base = 0.30 + 0.70 * (u ** 0.55)
    if u > 0.72:
        base *= math.sqrt(max(0.0, 1 - ((u - 0.72) / 0.28) ** 2))
    return W * max(base, 0.07)

def add_scale(bm, bm_snow, frame, origin, L, W, curl, snow_amt, rnd):
    """Build one scale into bm (mat 0 = inner wood, mat 1 = apophysis); optional snow into bm_snow."""
    X, Y, Z = frame
    NU, NV = 12, 8
    def P(u, v, side):
        x = u * L
        hw = halfwidth(u, W)
        y = v * hw
        # centreline curl (scales of an open cone flex upward toward the tip)
        zc = curl * L * u * u
        vv = v * v
        top = 0.00045 + 0.0008 * smooth(0.55, 0.85, u) * (1 - vv) - 0.0004 * (1 - vv) * u  # slightly dished upper face
        apo = 0.0042 * smooth(0.50, 0.86, u) * (1 - abs(v) ** 1.6) * (1 - 0.6 * smooth(0.9, 1.0, u))
        umbo = 0.0014 * math.exp(-(((u - 0.9) / 0.05) ** 2 + (v / 0.18) ** 2))
        if side > 0:
            z = zc + top
        else:
            z = zc - 0.00045 - apo - umbo
        return origin + X * x + Y * y + Z * z
    vt = [[bm.verts.new(P(i / NU, -1 + 2 * j / NV, 1)) for j in range(NV + 1)] for i in range(NU + 1)]
    vb = [[bm.verts.new(P(i / NU, -1 + 2 * j / NV, -1)) for j in range(NV + 1)] for i in range(NU + 1)]
    for i in range(NU):
        for j in range(NV):
            f = bm.faces.new((vt[i][j], vt[i + 1][j], vt[i + 1][j + 1], vt[i][j + 1])); f.material_index = 0
            f = bm.faces.new((vb[i][j], vb[i][j + 1], vb[i + 1][j + 1], vb[i + 1][j]))
            f.material_index = 1 if i >= NU * 0.55 else 0
    # rim
    edge = [(i, 0) for i in range(NU)] + [(NU, j) for j in range(NV)] + \
           [(i, NV) for i in range(NU, 0, -1)] + [(0, j) for j in range(NV, 0, -1)]
    for k in range(len(edge)):
        a = edge[k]; b = edge[(k + 1) % len(edge)]
        f = bm.faces.new((vt[a[0]][a[1]], vb[a[0]][a[1]], vb[b[0]][b[1]], vt[b[0]][b[1]]))
        f.material_index = 1 if a[0] >= NU * 0.6 else 0
    if snow_amt <= 0:
        return
    # snow: a lumpy cap sitting on the upper face of the outer end
    i0 = int(NU * 0.6)
    S = 0.0028 * snow_amt
    st = [[None] * (NV + 1) for _ in range(NU + 1)]; sb = [[None] * (NV + 1) for _ in range(NU + 1)]
    for i in range(i0, NU + 1):
        u = i / NU
        for j in range(NV + 1):
            v = -1 + 2 * j / NV
            p = P(u, v * 0.92, 1)
            h = S * smooth(0.6, 0.82, u) * max(0, 1 - v * v) ** 0.6 * (1 - 0.5 * smooth(0.92, 1.0, u))
            h *= 0.75 + 0.5 * rnd.random()
            sb[i][j] = bm_snow.verts.new(p + Z * 0.00005)
            st[i][j] = bm_snow.verts.new(p + Z * (0.00012 + h) + X * h * 0.25)
    for i in range(i0, NU):
        for j in range(NV):
            bm_snow.faces.new((st[i][j], st[i + 1][j], st[i + 1][j + 1], st[i][j + 1]))
            bm_snow.faces.new((sb[i][j], sb[i][j + 1], sb[i + 1][j + 1], sb[i + 1][j]))
    edge = [(i, 0) for i in range(i0, NU)] + [(NU, j) for j in range(NV)] + \
           [(i, NV) for i in range(NU, i0, -1)] + [(i0, j) for j in range(NV, 0, -1)]
    for k in range(len(edge)):
        a = edge[k]; b = edge[(k + 1) % len(edge)]
        bm_snow.faces.new((st[a[0]][a[1]], sb[a[0]][a[1]], sb[b[0]][b[1]], st[b[0]][b[1]]))

def build():
    from mathutils import Vector
    rnd = random.Random(7)
    wood = xk.mat("Cone scale wood", (0.15, 0.072, 0.03), rough=0.72)
    apo = xk.mat("Cone apophysis", (0.085, 0.055, 0.035), rough=0.85)
    core_m = xk.mat("Cone axis wood", (0.10, 0.05, 0.022), rough=0.8)
    snow = xk.mat("Snow", (0.92, 0.94, 0.97), rough=0.55, sss=0.3)

    N = 124
    AX = 0.092            # length of the woody cone axis
    bm = bmesh.new(); bm_s = bmesh.new()
    for i in range(N):
        t = (i + 0.5) / N
        phi = i * GOLD + rnd.uniform(-0.04, 0.04)
        zc = 0.010 + AX * t
        rcore = 0.0105 * (1 - t) ** 0.6 + 0.0025
        # scale size profile: small at base, largest in lower-middle, small at tip
        size = math.sin(math.pi * (0.10 + 0.88 * t)) ** 0.75 * (1 - 0.35 * t)
        L = 0.012 + 0.030 * size
        W = 0.0045 + 0.0055 * size
        # elevation from +Z: reflexed at base (~115 deg), spread (~65 deg) mid, ~25 deg at tip
        theta = math.radians(118 - 95 * t ** 1.15 + rnd.uniform(-4, 4))
        X = Vector((math.cos(phi) * math.sin(theta), math.sin(phi) * math.sin(theta), math.cos(theta)))
        Y = Vector((-math.sin(phi), math.cos(phi), 0))
        Z = X.cross(Y).normalized()
        origin = Vector((math.cos(phi) * rcore, math.sin(phi) * rcore, zc))
        curl = 0.18 if theta > math.radians(90) else 0.10
        snow_amt = 0.0
        if theta < math.radians(95) and t > 0.25 and rnd.random() < 0.5:
            snow_amt = rnd.uniform(0.35, 0.8) * (0.5 + 0.6 * t)
        add_scale(bm, bm_s, (X, Y, Z), origin, L, W, curl, snow_amt, rnd)
    cone = xk.from_bmesh("PineCone_Scales", bm)
    cone.data.materials.append(wood); cone.data.materials.append(apo)
    xk.from_bmesh("PineCone_Snow", bm_s, snow)
    # woody central axis + short broken peduncle stub
    xk.lathe("PineCone_Axis", [(0.0, 0.004), (0.0055, 0.0045), (0.012, 0.012), (0.011, 0.04), (0.007, 0.075),
                                (0.0035, 0.098), (0.0, 0.104)], core_m, segments=24)
    xk.lathe("PineCone_Peduncle", [(0.0, 0.0), (0.0032, 0.0002), (0.0035, 0.004), (0.0, 0.0045)], core_m, segments=16)
    # rest on the table: shift so lowest point is Z=0
    mn = min((o.matrix_world @ v.co).z for o in [cone] for v in o.data.vertices)
    import bpy
    for o in bpy.context.scene.objects:
        if o.type == 'MESH': o.location.z -= mn
