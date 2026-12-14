"""Three-tier porcelain cupcake stand on a silver centre rod with 15 frosted Christmas cupcakes.
Stand: 300 / 230 / 160 mm plates, ~42 cm to the top of the carry ring (typical 3-tier cupcake stand).
Cupcakes: standard US cupcake liner (50 mm base, ~62 mm top, 35 mm wall) with a domed crown,
a two-and-a-half-turn swirl piped with an open-star tip, sprinkles and small fondant toppers."""
import math, bmesh, bpy
import numpy as np
from mathutils import Vector
import xk

META = dict(name="Christmas Cupcake Stand", category="Food & Treats",
            real_size="300 mm wide x 440 mm tall stand (incl. carry ring); cupcakes 62 mm wide x ~95 mm tall",
            description="Three-tier gilt-rimmed porcelain cake stand on a silver rod with a carry ring, holding 15 cupcakes in foil liners: "
                        "star-tip piped swirls with sprinkles and fondant holly, gold stars and peppermint toppers.",
            reference="Standard 3-tier cupcake/afternoon-tea stand (centre rod, 12/9/6.5 in plates) and standard-size cupcakes "
                      "in 2 in base pleated liners piped with a 1M open-star tip")

def plate(name, R, m, gilt):
    p = [(0, 0.0), (R - 0.012, 0.0), (R - 0.003, 0.0055), (R, 0.0095), (R - 0.0012, 0.0106), (R - 0.0045, 0.0098),
         (R - 0.015, 0.0054), (0, 0.0054)]
    o = xk.lathe(name, p, m, segments=128)
    g = xk.prim("torus", name + " gilt", gilt, major_radius=R - 0.0006, minor_radius=0.0009, major_segments=128,
                minor_segments=6, loc=(0, 0, 0.0101))
    return [o, g]

def swirl_frosting(bm, z0, turns=2.5, R0=0.0215, H=0.036, w0=0.0088, nstar=8):
    """Sweep an open-star-tip cross-section along a tightening conical spiral (piped swirl)."""
    N, P = int(turns * 40), 24
    pts = []
    for j in range(N + 1):
        t = j / N
        a = 2 * math.pi * turns * t
        R = R0 * (1 - t) ** 0.85 + 0.0008
        z = z0 + w0 * 0.75 + H * (t ** 1.15)
        pts.append(Vector((R * math.cos(a), R * math.sin(a), z)))
    rings = []
    for j, c in enumerate(pts):
        t = j / N
        T = (pts[min(j + 1, N)] - pts[max(j - 1, 0)]).normalized()
        Nn = (Vector((0, 0, 1)) - T * T.z).normalized()
        B = T.cross(Nn)
        w = w0 * (1 - 0.5 * t) * (min(1.0, (1 - t) / 0.12) ** 0.7 if t > 0.88 else 1.0) + 0.0002
        w0s = min(1.0, t / 0.03 + 0.25) if t < 0.03 else 1.0
        ring = []
        for i in range(P):
            ph = 2 * math.pi * i / P + t * 2.0  # slight twist of the star ridges
            s = 1 + 0.2 * math.cos(nstar * ph)
            off = (Nn * math.cos(ph) + B * math.sin(ph)) * w * s * w0s
            q = c + off
            ring.append(bm.verts.new(q))
        rings.append(ring)
    for r0, r1 in zip(rings, rings[1:]):
        for i in range(P):
            bm.faces.new((r0[i], r0[(i + 1) % P], r1[(i + 1) % P], r1[i]))
    for ring, c in ((rings[0], pts[0]), (rings[-1], pts[-1])):
        cv = bm.verts.new(c)
        for i in range(P): bm.faces.new((ring[i], ring[(i + 1) % P], cv))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return pts

def add_sprinkles(bm, rng, surf_pts, n, length=0.0038, r=0.0006):
    for k in range(n):
        p, nrm = surf_pts[rng.integers(len(surf_pts))]
        tdir = nrm.cross(Vector(rng.normal(size=3))).normalized()
        b = nrm.cross(tdir)
        c = p + nrm * r * 0.6
        segs = 6
        ends = []
        for e in (-0.5, 0.5):
            ring = []
            for i in range(segs):
                ph = 2 * math.pi * i / segs
                ring.append(bm.verts.new(c + tdir * e * length + (nrm * math.cos(ph) + b * math.sin(ph)) * r))
            ends.append(ring)
        for i in range(segs):
            bm.faces.new((ends[0][i], ends[0][(i + 1) % segs], ends[1][(i + 1) % segs], ends[1][i]))
        bm.faces.new(list(reversed(ends[0]))); bm.faces.new(ends[1])

def peppermint_tex(N=128):
    y, x = np.mgrid[0:N, 0:N] / (N - 1) * 2 - 1
    a = np.arctan2(y, x); r = np.hypot(x, y)
    s = np.sin(a * 6 + r * 4) > 0
    img = np.ones((N, N, 4), np.float32)
    img[..., :3] = np.where(s[..., None], [0.75, 0.02, 0.04], [0.95, 0.94, 0.92])
    img[r < 0.15, :3] = [0.95, 0.94, 0.92]
    return img

def star_outline(ro, ri, n=5):
    return [((ro if i % 2 == 0 else ri) * math.sin(math.pi * i / n), (ro if i % 2 == 0 else ri) * math.cos(math.pi * i / n)) for i in range(2 * n)]

def build():
    rng = np.random.default_rng(11)
    porcelain = xk.mat("Porcelain", (0.93, 0.92, 0.88), rough=0.12, coat=0.6)
    gilt = xk.mat("Gilt rim", (0.86, 0.66, 0.30), rough=0.22, metal=1.0)
    silver = xk.mat("Nickel-plated rod", (0.9, 0.9, 0.9), rough=0.18, metal=1.0)
    liners = [xk.mat("Red foil liner", (0.55, 0.02, 0.03), rough=0.3, metal=0.7),
              xk.mat("Gold foil liner", (0.8, 0.6, 0.25), rough=0.28, metal=0.9),
              xk.mat("Green foil liner", (0.04, 0.25, 0.08), rough=0.3, metal=0.7)]
    cakes = [xk.mat("Vanilla sponge", (0.78, 0.55, 0.26), rough=0.85),
             xk.mat("Red velvet sponge", (0.22, 0.025, 0.02), rough=0.85),
             xk.mat("Chocolate sponge", (0.17, 0.07, 0.03), rough=0.85)]
    frostings = [xk.mat("Vanilla buttercream", (0.95, 0.93, 0.86), rough=0.5, sss=0.15),
                 xk.mat("Cream cheese frosting", (0.96, 0.92, 0.82), rough=0.45, sss=0.15),
                 xk.mat("Peppermint buttercream", (0.95, 0.72, 0.74), rough=0.5, sss=0.15)]
    spr_cols = {"red": xk.mat("Sprinkle red", (0.7, 0.02, 0.03), rough=0.3, coat=0.5),
                "green": xk.mat("Sprinkle green", (0.03, 0.35, 0.08), rough=0.3, coat=0.5),
                "white": xk.mat("Sprinkle white", (0.92, 0.92, 0.9), rough=0.3, coat=0.5),
                "gold": xk.mat("Sprinkle gold", (0.85, 0.65, 0.3), rough=0.25, metal=1.0)}
    fondant_green = xk.mat("Fondant green", (0.04, 0.26, 0.07), rough=0.5)
    fondant_red = xk.mat("Fondant red berry", (0.6, 0.01, 0.03), rough=0.35, coat=0.4)
    gold_star = xk.mat("Gold fondant star", (0.85, 0.65, 0.28), rough=0.3, metal=1.0)
    pepper = xk.image_mat("Peppermint candy", peppermint_tex(), rough=0.15, coat=1.0)

    # ---------------- cupcake variants (built at origin, then instanced)
    variants = []
    for vi in range(3):
        parts = []
        lp = [(0, 0.0), (0.0252, 0.0), (0.0312, 0.035), (0.0307, 0.0352), (0.0247, 0.0006), (0, 0.0006)]
        lo = xk.lathe(f"Liner {vi}", lp, liners[vi], segments=120)
        for v in lo.data.vertices:
            r = math.hypot(v.co.x, v.co.y)
            if r > 0.02:
                a = math.atan2(v.co.y, v.co.x)
                k = 1 + 0.035 * math.cos(40 * a) * min(1, v.co.z / 0.004 + 0.3)
                v.co.x *= k; v.co.y *= k
        parts.append(lo)
        cp = [(0, 0.0012), (0.0228, 0.0012), (0.0288, 0.0345), (0.0305, 0.038), (0.0285, 0.0425), (0.02, 0.0465), (0, 0.048)]
        parts.append(xk.lathe(f"Cake {vi}", cp, cakes[vi], segments=64))
        bm = bmesh.new()
        swirl_frosting(bm, 0.041 + 0.0, turns=2.5, H=0.034 if vi != 1 else 0.03)
        bm.normal_update()
        surf = [(v.co.copy(), v.normal.copy()) for v in bm.verts if v.normal.z > 0.15]
        fo = xk.from_bmesh(f"Frosting {vi}", bm, frostings[vi])
        parts.append(fo)
        mix = [("red", "green", "white"), ("gold",), ("red", "white")][vi]
        for cname in mix:
            sb = bmesh.new()
            add_sprinkles(sb, rng, surf, {0: 22, 1: 18, 2: 26}[vi] if cname != "gold" else 30,
                          length=0.0036 if cname != "gold" else 0.0, r=0.0006 if cname != "gold" else 0.0011)
            parts.append(xk.from_bmesh(f"Sprinkles {cname} {vi}", sb, spr_cols[cname]))
        top = max(v.co.z for v in fo.data.vertices)
        if vi == 0:  # fondant holly: two leaves + three berries
            for s in (-1, 1):
                lf = xk.prim("uv_sphere", f"Holly leaf {vi}{s}", fondant_green, segments=16, ring_count=8, radius=1,
                             loc=(s * 0.0065, 0, top - 0.004), scale=(0.0085, 0.0038, 0.0012), rot=(0, s * -0.35, 0.2))
                parts.append(lf)
            for k, (bx, by) in enumerate(((0, 0.0028), (0.0026, -0.0012), (-0.0024, -0.0016))):
                parts.append(xk.prim("uv_sphere", f"Holly berry {vi}{k}", fondant_red, segments=12, ring_count=8,
                                     radius=0.0026, loc=(bx, by, top - 0.0005)))
        elif vi == 1:  # upright gold star
            cu = bpy.data.curves.new("Star", 'CURVE'); cu.dimensions = '2D'; cu.fill_mode = 'BOTH'; cu.extrude = 0.001
            cu.bevel_depth = 0.0004; cu.bevel_resolution = 1
            spl = cu.splines.new('POLY'); ol = star_outline(0.011, 0.0047); spl.points.add(len(ol) - 1)
            for pnt, (x, y) in zip(spl.points, ol): pnt.co = (x, y, 0, 1)
            spl.use_cyclic_u = True
            so = xk.to_mesh(xk.link(bpy.data.objects.new(f"Gold star {vi}", cu)))
            xk.assign(so, gold_star)
            so.rotation_euler = (math.pi / 2, 0, 0.4); so.location = (0, 0, top + 0.006)
            parts.append(so)
        else:  # peppermint candy disc tucked into the swirl
            pc = xk.prim("cylinder", f"Peppermint {vi}", pepper, vertices=32, radius=0.0085, depth=0.0035)
            me = pc.data; uv = me.uv_layers[0] if me.uv_layers else me.uv_layers.new()
            for poly in me.polygons:
                for li in poly.loop_indices:
                    co = me.vertices[me.loops[li].vertex_index].co
                    uv.data[li].uv = (co.x / 0.017 + 0.5, co.y / 0.017 + 0.5)
            pc.rotation_euler = (math.radians(70), 0, 0); pc.location = (0, 0.003, top - 0.001)
            parts.append(pc)
        variants.append(parts)

    def place(vi, loc, rot):
        for p in variants[vi]:
            n = p.copy(); xk.link(n)
            M = (Vector(loc), rot)
            c, s = math.cos(rot), math.sin(rot)
            x, y, z = p.location
            n.location = (loc[0] + c * x - s * y, loc[1] + s * x + c * y, loc[2] + z)
            n.rotation_euler = (p.rotation_euler.x, p.rotation_euler.y, p.rotation_euler.z + rot)
            if p.rotation_euler.x or p.rotation_euler.y:
                from mathutils import Euler, Matrix
                m = Matrix.Rotation(rot, 3, 'Z') @ p.rotation_euler.to_matrix()
                n.rotation_euler = m.to_euler()

    # ---------------- stand
    tiers = [(0.150, 0.008, 7, 0.100), (0.115, 0.142, 5, 0.071), (0.080, 0.272, 3, 0.044)]
    xk.lathe("Foot ring", [(0, 0.0), (0.072, 0.0), (0.074, 0.002), (0.072, 0.0075), (0.06, 0.0085), (0, 0.0085)], porcelain, segments=96)
    rod_top = 0.395
    xk.prim("cylinder", "Centre rod", silver, vertices=24, radius=0.0045, depth=rod_top - 0.012, loc=(0, 0, (rod_top + 0.012) / 2))
    k = 0
    for ti, (R, z, n, rr) in enumerate(tiers):
        for o in plate(f"Plate {ti}", R, porcelain, gilt):
            o.location.z += z
        # turned collar nuts above and (for upper tiers) below each plate
        nut = [(0, 0), (0.009, 0), (0.0105, 0.0025), (0.0095, 0.006), (0.006, 0.0085), (0, 0.0085)]
        c = xk.lathe(f"Collar {ti}", nut, silver, segments=32); c.location.z = z + 0.0054
        if ti > 0:
            c2 = xk.lathe(f"Collar under {ti}", nut, silver, segments=32); c2.location.z = z; c2.rotation_euler.x = math.pi
        for i in range(n):
            a = 2 * math.pi * i / n + ti * 0.4
            place(k % 3, (rr * math.cos(a), rr * math.sin(a), z + 0.0055), rng.uniform(0, 2 * math.pi))
            k += 1
    # finial + carry ring
    xk.prim("uv_sphere", "Finial ball", silver, segments=24, ring_count=12, radius=0.0075, loc=(0, 0, rod_top))
    xk.prim("torus", "Carry ring", silver, major_radius=0.017, minor_radius=0.0028, major_segments=48, minor_segments=10,
            loc=(0, 0, rod_top + 0.0075 + 0.017), rot=(math.pi / 2, 0, 0))
    for parts in variants:
        for p in parts: bpy.data.objects.remove(p)
