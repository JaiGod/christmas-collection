"""Carved wooden rocking-horse tree ornament (~9 cm long).
Construction like the real Erzgebirge-style ornaments: carved horse body with neck and head, four
splayed legs in the flying-gallop pose with black hooves pinned onto two bow-shaped rockers, two
turned stretchers joining the rockers, a painted blanket and saddle wrapped over the back with
gold edge line and stirrups, red bridle, yarn mane and tail, brass screw eye and red cord loop."""
import math, bmesh
from mathutils import Vector, Matrix
import xk

META = dict(name="Rocking Horse Ornament", category="Tree Ornaments", real_size="10.7 cm long x 6.5 cm tall (9.5 cm with cord loop)",
            description="Painted carved-wood rocking horse ornament with bow rockers, stretchers, saddle, stirrups, yarn mane/tail and cord hanger.",
            reference="Traditional 3-4 in wooden rocking-horse Christmas tree ornaments (Erzgebirge/Kaethe Wohlfahrt style)")

RX, RY, RZ, CZ = 0.025, 0.0095, 0.0115, 0.044   # body ellipsoid


def body_pt(x, phi, off=0.0):
    """Point on the body ellipsoid at length x and angle phi around X (0 = top), pushed out by off."""
    f = math.sqrt(max(1e-6, 1 - (x / RX) ** 2))
    return Vector((x, (RY * f + off) * math.sin(phi), CZ + (RZ * f + off) * math.cos(phi)))


def wrap_patch(name, m, x0, x1, phimax, off0, t, nu=16, nv=16, lift=None):
    """Thick wrapped pad (blanket/saddle) following the body surface."""
    bm = bmesh.new()
    grid = [[None] * (nv + 1) for _ in range(nu + 1)]
    grid2 = [[None] * (nv + 1) for _ in range(nu + 1)]
    for i in range(nu + 1):
        x = x0 + (x1 - x0) * i / nu
        for j in range(nv + 1):
            phi = -phimax + 2 * phimax * j / nv
            extra = lift(i / nu, j / nv) if lift else 0.0
            grid[i][j] = bm.verts.new(body_pt(x, phi, off0))
            grid2[i][j] = bm.verts.new(body_pt(x, phi, off0 + t + extra))
    for i in range(nu):
        for j in range(nv):
            bm.faces.new((grid[i][j], grid[i][j + 1], grid[i + 1][j + 1], grid[i + 1][j]))
            bm.faces.new((grid2[i][j], grid2[i + 1][j], grid2[i + 1][j + 1], grid2[i][j + 1]))
    for i in range(nu):
        for j in (0, nv):
            bm.faces.new((grid[i][j], grid[i + 1][j], grid2[i + 1][j], grid2[i][j]))
    for j in range(nv):
        for i in (0, nu):
            bm.faces.new((grid[i][j], grid2[i][j], grid2[i][j + 1], grid[i][j + 1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m)


def sweep_rect(name, m, pts, w, h):
    """Sweep a w (y) x h (normal in XZ) rectangle along a polyline in the XZ plane, capped."""
    bm = bmesh.new(); rings = []
    for k, p in enumerate(pts):
        a = pts[max(k - 1, 0)]; b = pts[min(k + 1, len(pts) - 1)]
        tng = (Vector(b) - Vector(a)).normalized()
        nrm = Vector((-tng.z, 0, tng.x))
        P = Vector(p)
        rings.append([bm.verts.new(P + nrm * dz + Vector((0, dy, 0))) for dy, dz in
                      ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))])
    for r0, r1 in zip(rings, rings[1:]):
        for i in range(4):
            bm.faces.new((r0[i], r0[(i + 1) % 4], r1[(i + 1) % 4], r1[i]))
    bm.faces.new(list(reversed(rings[0]))); bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, m, smooth=False)
    xk.bevel(o, min(w, h) * 0.22, 2)
    return o


def ellipsoid(name, m, loc, rad, rot=(0, 0, 0), seg=32):
    return xk.prim("uv_sphere", name, m, loc=loc, rot=rot, scale=rad, segments=seg, ring_count=seg // 2)


def build():
    paint = lambda n, c, r=0.35: xk.mat(n, c, rough=r, coat=0.3)
    white = paint("Horse white", (0.86, 0.84, 0.79))
    grey = paint("Dapple grey", (0.5, 0.5, 0.52))
    red = paint("Lacquer red", (0.42, 0.012, 0.015))
    green = paint("Blanket green", (0.02, 0.17, 0.07))
    black = paint("Lacquer black", (0.015, 0.015, 0.017), 0.25)
    gold = xk.mat("Gold paint", (0.86, 0.64, 0.26), rough=0.3, metal=0.9)
    brass = xk.mat("Brass", (0.82, 0.66, 0.36), rough=0.25, metal=1.0)
    yarn = xk.mat("Wool yarn", (0.2, 0.11, 0.05), rough=0.95, sheen=1.0)
    cord = xk.mat("Red cord", (0.45, 0.02, 0.03), rough=0.7, sheen=0.6)

    # ---- rockers: two bow runners (arc radius 12 cm), with upturned scroll ends
    R, h, w, yo = 0.12, 0.0055, 0.004, 0.0115
    amax = 0.43
    arc = []
    for k in range(41):
        a = -amax + 2 * amax * k / 40
        arc.append((R * math.sin(a), 0, R - R * math.cos(a) + h / 2))
    for s in (-1, 1):
        o = sweep_rect("Rocker", red, arc, w, h); o.location.y = s * yo
        for e in (-1, 1):   # gold end caps (painted scroll tips)
            ax = e * amax
            ellipsoid("Rocker tip", gold, (R * math.sin(ax) * 1.005, s * yo, R - R * math.cos(ax) + h / 2), (0.0032, 0.0024, 0.0032))
    rocker_top = lambda x: R - math.sqrt(R * R - x * x) + h

    # stretchers: turned dowels joining the rockers near the ends
    for xs in (-0.036, 0.036):
        z = rocker_top(xs) - h / 2
        xk.prim("cylinder", "Stretcher", red, loc=(xs, 0, z), rot=(math.pi / 2, 0, 0), radius=0.0017, depth=2 * yo + w * 0.9, vertices=16)

    # ---- legs: flying-gallop splay, hooves pinned on the rockers
    legs = [(0.017, 0.032, 0.0055), (0.014, 0.026, -0.0055),     # front legs (hip x, foot x, y)
            (-0.017, -0.033, 0.0055), (-0.014, -0.027, -0.0055)]
    for hx, fx, ly in legs:
        top = Vector((hx, ly * 0.9, CZ - RZ * 0.55))
        foot = Vector((fx, math.copysign(yo, ly), rocker_top(fx) + 0.0025))
        knee = top.lerp(foot, 0.5) + Vector((0.0025 if hx > 0 else -0.0015, 0, 0))
        xk.tube("Leg", [tuple(top), tuple(knee), tuple(foot + Vector((0, 0, 0.0016)))], 0.0026, white, res=8)
        # hoof (black, flat bottom sits on the rocker)
        hf = xk.lathe("Hoof", [(0, 0), (0.0031, 0), (0.0029, 0.0035), (0, 0.0036)], black, 20)
        hf.location = (foot.x, foot.y, rocker_top(fx) - 0.0002)
        # thigh muscle blend
        ellipsoid("Thigh", white, (hx * 1.05, ly * 0.95, CZ - RZ * 0.25), (0.0085, 0.0042, 0.0085))

    # ---- body
    ellipsoid("Body", white, (0, 0, CZ), (RX, RY, RZ), seg=48)
    # dapples: small flat painted spots on the flank (grey), placed on the surface
    import random
    rnd = random.Random(7)
    for _ in range(14):
        x = rnd.uniform(-0.02, 0.02); phi = rnd.choice((-1, 1)) * rnd.uniform(1.25, 2.0)
        p = body_pt(x, phi, -0.0004)
        n = (p - Vector((x, 0, CZ))).normalized()
        d = ellipsoid("Dapple", grey, tuple(p), (0.0022, 0.0022, 0.0007), seg=12)
        d.rotation_mode = 'QUATERNION'; d.rotation_quaternion = n.to_track_quat('Z', 'Y')
        d.scale = (rnd.uniform(0.0015, 0.0026), rnd.uniform(0.0015, 0.0026), 0.0006)

    # ---- neck and head
    neck_pts = [(0.016, 0, CZ + 0.002), (0.025, 0, CZ + 0.014), (0.031, 0, CZ + 0.025)]
    xk.tube("Neck", neck_pts, 0.0072, white, res=10)
    ellipsoid("Neck crest", white, (0.024, 0, CZ + 0.017), (0.0085, 0.0058, 0.012), rot=(0, -0.55, 0))
    hc = Vector((0.0375, 0, CZ + 0.026))
    head_rot = (0, 0.75, 0)
    ellipsoid("Head", white, tuple(hc), (0.0115, 0.0056, 0.0062), rot=head_rot, seg=36)
    mz = hc + Vector((0.0085, 0, -0.0072))
    ellipsoid("Muzzle", white, tuple(mz), (0.0055, 0.0052, 0.0052), seg=24)
    for s in (-1, 1):
        ellipsoid("Nostril", black, (mz.x + 0.0042, s * 0.0024, mz.z - 0.0008), (0.0009, 0.0006, 0.0011), seg=10)
        ellipsoid("Eye", black, (hc.x - 0.0035, s * 0.0052, hc.z + 0.0035), (0.0015, 0.0007, 0.0013), seg=12)
        ear = xk.prim("cone", "Ear", white, loc=(hc.x - 0.0075, s * 0.0028, hc.z + 0.0085), rot=(s * -0.25, -0.35, 0),
                      radius1=0.0022, radius2=0.0003, depth=0.0065, vertices=12)
        ear.scale = (1, 0.6, 1)
    # bridle: noseband + cheek straps + reins to the saddle front
    nb = xk.prim("torus", "Noseband", red, loc=(mz.x - 0.0005, 0, mz.z + 0.0005), rot=(0, math.pi / 2 - 0.65, 0),
                 major_radius=0.0058, minor_radius=0.0007, major_segments=28, minor_segments=6)
    nb.scale = (1, 0.98, 1)
    hb = xk.prim("torus", "Headstall", red, loc=(hc.x - 0.0055, 0, hc.z + 0.002), rot=(0, 0.35, 0),
                 major_radius=0.0062, minor_radius=0.0007, major_segments=28, minor_segments=6)
    hb.scale = (0.75, 1, 1.15)
    for s in (-1, 1):
        xk.tube("Rein", [(mz.x - 0.004, s * 0.0058, mz.z - 0.001), (0.024, s * 0.0085, CZ + 0.006), (0.008, s * 0.0102, CZ + 0.0085)],
                0.0006, red, res=10)
        xk.prim("torus", "Bit ring", gold, loc=(mz.x - 0.003, s * 0.0058, mz.z - 0.0015), rot=(math.pi / 2, 0, 0),
                major_radius=0.0013, minor_radius=0.00035, major_segments=16, minor_segments=6)

    # ---- yarn mane (strands along the neck crest) and tail
    rnd = random.Random(3)
    for k in range(11):
        t = k / 10
        base = Vector((0.019 + 0.017 * t, 0, CZ + 0.009 + 0.019 * t))
        base += Vector((-0.0055, 0, 0.0095))
        for s in (-1, 1):
            tip = base + Vector((-0.004, s * 0.0065, -0.009 - rnd.uniform(0, 0.002)))
            mid = base.lerp(tip, 0.5) + Vector((0, s * 0.002, 0.001))
            xk.tube("Mane", [tuple(base), tuple(mid), tuple(tip)], 0.0009, yarn, res=4, bevel_res=2)
    # forelock
    xk.tube("Forelock", [(hc.x - 0.008, 0, hc.z + 0.008), (hc.x - 0.003, 0, hc.z + 0.007), (hc.x, 0, hc.z + 0.003)], 0.0012, yarn, res=6)
    tb = Vector((-RX + 0.001, 0, CZ + 0.004))
    for k in range(9):
        ang = -0.5 + k * 0.12
        yv = (k - 4) * 0.0007
        pts = [tuple(tb), (tb.x - 0.006, yv, tb.z - 0.001), (tb.x - 0.0095 + ang * 0.004, yv * 1.6, tb.z - 0.012),
               (tb.x - 0.0095 + ang * 0.008, yv * 2.0, tb.z - 0.022 - rnd.uniform(0, 0.003))]
        xk.tube("Tail", pts, 0.001, yarn, res=6, bevel_res=2)
    ellipsoid("Tail root", white, tuple(tb + Vector((0.0005, 0, 0))), (0.0028, 0.0025, 0.0028), seg=12)

    # ---- blanket (green, gold edging) and red saddle with raised pommel/cantle, girth, stirrups
    wrap_patch("Blanket", green, -0.012, 0.012, 1.25, -0.0002, 0.0011, nu=16, nv=20)
    for xe in (-0.012, 0.012):
        pts = [tuple(body_pt(xe, -1.25 + 2.5 * j / 20, 0.0008)) for j in range(21)]
        xk.tube("Blanket edge", pts, 0.0005, gold, res=4, bevel_res=2)
    lift = lambda u, v: 0.0022 * (max(0, 1 - u / 0.2) ** 2 + max(0, (u - 0.8) / 0.2) ** 2) * math.cos((v - 0.5) * math.pi)
    wrap_patch("Saddle", red, -0.0085, 0.0085, 0.95, 0.0007, 0.0016, nu=16, nv=16, lift=lift)
    for s in (-1, 1):
        girth = [tuple(body_pt(0.001, s * (0.9 + 1.4 * j / 10), 0.0009)) for j in range(11)]
        xk.tube("Girth", girth, 0.0007, black, res=4, bevel_res=2)
        top = body_pt(0.0, s * 1.05, 0.0024)
        bot = Vector((0.0, s * (RY + 0.0028), CZ - 0.009))
        xk.tube("Stirrup leather", [tuple(top), tuple(top.lerp(bot, 0.5) + Vector((0, s * 0.0006, 0))), tuple(bot)], 0.0005, black, res=4, bevel_res=2)
        st = xk.prim("torus", "Stirrup", gold, loc=(0, s * (RY + 0.0028), CZ - 0.0115), rot=(0, 0, 0),
                     major_radius=0.0022, minor_radius=0.00045, major_segments=16, minor_segments=6)
        st.rotation_euler = (math.pi / 2, 0, math.pi / 2); st.scale = (1, 1.25, 1)

    # ---- hanger: brass screw eye in the saddle seat (balance point) + red cord loop
    sz = CZ + RZ + 0.0007 + 0.0016
    xk.prim("cylinder", "Screw eye shank", brass, loc=(0, 0, sz + 0.0006), radius=0.0006, depth=0.002, vertices=12)
    xk.prim("torus", "Screw eye", brass, loc=(0, 0, sz + 0.0036), rot=(math.pi / 2, 0, 0),
            major_radius=0.0019, minor_radius=0.0005, major_segments=20, minor_segments=6)
    side = [(0.0006 + 0.0105 * math.sin(math.pi * t / 10) * (1 - t / 14), 0.0004, sz + 0.0055 + 0.03 * t / 10) for t in range(11)]
    other = [(-x, -0.0004, z) for x, _, z in side]
    loop = [(0, 0, sz + 0.0026)] + side[1:] + [(0, 0, sz + 0.0365)] + list(reversed(other[1:])) + [(0, 0, sz + 0.0026)]
    xk.tube("Hanging cord", loop, 0.00055, cord, res=6)
    ellipsoid("Cord knot", cord, (0, 0, sz + 0.0062), (0.0014, 0.0014, 0.0018), seg=12)
