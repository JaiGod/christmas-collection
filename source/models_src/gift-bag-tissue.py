"""Paper gift bag (Euro-tote style) with twisted rope handles, gussets and tissue paper.
Medium bag 8 x 10 x 4 in (20.3 x 25.4 x 10.2 cm): front/back panels, side gussets with the centre fold
pushed in, flat block bottom, fold-over top cuff (inside), punched handle holes with twisted two-ply
cord knotted inside, and three crumpled tissue sheets stuffed in with their corners poking out."""
import math, os, importlib.util, bmesh, bpy
import numpy as np
from mathutils import Vector, Matrix
import xk

META = dict(name="Gift Bag with Tissue Paper", category="Gifts & Wrapping",
            real_size="20.3 x 10.2 x 25.4 cm bag (8 x 4 x 10 in medium), ~11 cm rope handles, 50 x 66 cm tissue sheets",
            description="Kraft paper gift bag printed with snowflakes, side gussets with centre fold, fold-over top cuff, "
                        "punched holes with knotted red/white twisted cord handles, and crumpled tissue paper poking out.",
            reference="Standard medium Euro-tote paper gift bag with rope handles (8 x 10 x 4 in, e.g. JAM Paper medium size); "
                      "20 x 26 in gift tissue sheets")

def _wg():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wrapped-gift-box.py")
    spec = importlib.util.spec_from_file_location("wrapped_gift_box_helpers", p)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

W, D, H = 0.203, 0.102, 0.254
T_PAPER = 0.0004

def kraft_print(n=512, seed=7):
    wg = _wg()
    rng = np.random.default_rng(seed)
    img = np.zeros((n, n, 4), np.float32); img[..., 3] = 1; img[..., :3] = (0.62, 0.45, 0.29)
    # kraft fibres: streaky noise along one direction
    f = rng.normal(0, 1, (n, n // 8)).astype(np.float32)
    f = np.repeat(f, 8, axis=1); f = (f + np.roll(f, 3, 1) + np.roll(f, -5, 1)) / 3
    img[..., :3] *= (1 + 0.05 * f)[..., None]
    wg._snowflake(img, n * 0.25, n * 0.30, n * 0.13, (0.95, 0.94, 0.90))
    wg._snowflake(img, n * 0.75, n * 0.80, n * 0.13, (0.95, 0.94, 0.90))
    wg._snowflake(img, n * 0.78, n * 0.28, n * 0.07, (0.70, 0.08, 0.09))
    wg._snowflake(img, n * 0.22, n * 0.78, n * 0.07, (0.70, 0.08, 0.09))
    for (u, v) in ((0.5, 0.05), (0.5, 0.55), (0.02, 0.55), (0.98, 0.05)):
        wg._dots(img, n * u, n * v, n * 0.014, (0.95, 0.94, 0.90))
    wg._grain(img, 0.03, seed)
    return img

# ------------------------------------------------------------------ bag body
def gusset_depth(z):
    t = min(1.0, max(0.0, (z - 0.03) / 0.12)); t = t * t * (3 - 2 * t)
    return 0.014 * t

def bulge(z):
    return 0.0035 * math.sin(math.pi * min(1.0, z / H)) ** 0.6

def panel_grid(bm, fn, nu, nv, z0, z1):
    rows = []
    for j in range(nv + 1):
        z = z0 + (z1 - z0) * j / nv
        rows.append([bm.verts.new(fn(i / nu, z)) for i in range(nu + 1)])
    for j in range(nv):
        for i in range(nu):
            bm.faces.new((rows[j][i], rows[j][i + 1], rows[j + 1][i + 1], rows[j + 1][i]))

def body_surface(name, inset, z0, z1, m, nv=40):
    """Four panels + four gusset halves as separate grids (hard creases between them)."""
    bm = bmesh.new()
    hw, hd = W / 2 - inset, D / 2 - inset
    def front(sgn):
        def f(u, z):
            x = -hw + 2 * hw * u
            y = sgn * (hd + bulge(z) * math.sin(math.pi * u))
            return (x if sgn < 0 else -x, y, z)
        return f
    def gus(sx, half):
        def f(u, z):
            g = gusset_depth(z)
            # half = -1: front corner -> fold ; +1: fold -> back corner
            if half < 0: y = -hd + hd * u
            else: y = hd * u
            k = (u if half < 0 else 1 - u)
            x = sx * (hw - g * k)
            return (x, y, z) if (sx > 0) == (half < 0) else (x, y, z)
        return f
    panel_grid(bm, front(-1), 24, nv, z0, z1)
    panel_grid(bm, front(1), 24, nv, z0, z1)
    for sx in (1, -1):
        for half in (-1, 1):
            panel_grid(bm, gus(sx, half), 6, nv, z0, z1)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    # orient faces outward
    for f in bm.faces:
        f.normal_update()
        c = f.calc_center_median()
        if f.normal.x * c.x / W + f.normal.y * c.y / D < 0: f.normal_flip()
    o = xk.from_bmesh(name, bm, m)
    o.data.set_sharp_from_angle(angle=math.radians(8))   # hard folds at corners and gusset crease
    return o

def build():
    wg = _wg()
    paper = xk.image_mat("Kraft bag paper - snowflake print", kraft_print(), rough=0.7)
    inner = xk.mat("Kraft paper inside", (0.42, 0.27, 0.15), rough=0.85)
    # outer skin
    body = body_surface("BagBody", 0.0, 0.0, H, paper)
    wg.planar_uv(body, 0.11)
    md = body.modifiers.new("Solid", 'SOLIDIFY'); md.thickness = T_PAPER; md.offset = -1
    md.use_rim = True
    body.data.materials.append(inner); md.material_offset = 1
    # fold-over cuff inside the top (paper turned in 38 mm, card stiffener)
    cuff = body_surface("TopCuff", T_PAPER + 0.00005, H - 0.038, H - 0.0002, inner, nv=4)
    md = cuff.modifiers.new("Solid", 'SOLIDIFY'); md.thickness = 0.0007; md.offset = -1
    # block bottom (inside floor + outer base)
    bm = bmesh.new()
    for z, flip in ((0.0, True), (0.0012, False)):
        vs = [bm.verts.new((x, y, z)) for x, y in ((-W / 2 + 0.0004, -D / 2 + 0.0004), (W / 2 - 0.0004, -D / 2 + 0.0004),
                                                     (W / 2 - 0.0004, D / 2 - 0.0004), (-W / 2 + 0.0004, D / 2 - 0.0004))]
        f = bm.faces.new(vs); f.normal_update()
        if (f.normal.z > 0) == flip: f.normal_flip()
    base = xk.from_bmesh("BagBottom", bm, inner, smooth=False)
    # punch handle holes through body + cuff
    hx, hz, hr = 0.040, H - 0.024, 0.0034
    for o in (body, cuff):
        xk.apply_mods(o)
        for sy in (-1, 1):
            for sx in (-1, 1):
                bpy.ops.mesh.primitive_cylinder_add(radius=hr, depth=0.03, vertices=16,
                                                    location=(sx * hx, sy * D / 2, hz), rotation=(math.pi / 2, 0, 0))
                c = bpy.context.active_object
                b = o.modifiers.new("Hole", 'BOOLEAN'); b.object = c; b.operation = 'DIFFERENCE'; b.solver = 'EXACT'
                xk.apply_mods(o)
                bpy.data.objects.remove(c)
    # ---------------------------------------------------------- twisted cord handles
    red = xk.mat("Cotton cord red", (0.50, 0.03, 0.04), rough=0.85, sheen=0.4)
    white = xk.mat("Cotton cord white", (0.86, 0.84, 0.80), rough=0.85, sheen=0.4)
    for sy, lean in ((-1, 0.012), (1, 0.004)):
        yo = sy * (D / 2)
        ctrl = [(-hx, yo - sy * 0.016, hz - 0.004), (-hx, yo - sy * 0.006, hz), (-hx, yo + sy * 0.004, hz + 0.001),
                (-hx - 0.006, yo + sy * (0.009 + lean * 0.3), hz + 0.025), (-hx + 0.002, yo + sy * (0.011 + lean * 0.7), hz + 0.085),
                (0, yo + sy * (0.012 + lean), hz + 0.118),
                (hx - 0.002, yo + sy * (0.011 + lean * 0.7), hz + 0.085), (hx + 0.006, yo + sy * (0.009 + lean * 0.3), hz + 0.025),
                (hx, yo + sy * 0.004, hz + 0.001), (hx, yo - sy * 0.006, hz), (hx, yo - sy * 0.016, hz - 0.004)]
        C = catmull(ctrl, 30)
        rope(f"Handle{sy}", C, red, white)
        for sx in (-1, 1):   # stopper knots inside the bag
            k = xk.prim("uv_sphere", f"Knot{sy}{sx}", red, loc=(sx * hx, yo - sy * 0.012, hz - 0.002),
                        radius=0.0052, segments=16, ring_count=10, scale=(1.0, 0.8, 1.1))
            for v in k.data.vertices:   # lumpy overhand-knot surface
                a = math.atan2(v.co.y, v.co.x)
                v.co *= 1 + 0.12 * math.sin(3 * a + v.co.z * 600)
    # ---------------------------------------------------------- tissue paper
    tis = [xk.mat("Tissue paper white", (0.88, 0.88, 0.86), rough=0.8),
           xk.mat("Tissue paper red", (0.55, 0.03, 0.05), rough=0.8),
           xk.mat("Tissue paper gold", (0.75, 0.55, 0.20), rough=0.55, metal=0.3)]
    tissue("TissueA", tis[0], rot=0.35, top=0.11, seed=1, depth=0.55, cx=-0.042, cy=-0.008, size=0.10)
    tissue("TissueB", tis[1], rot=1.05, top=0.09, seed=2, depth=0.6, cx=0.048, cy=0.01, size=0.095)
    tissue("TissueC", tis[0], rot=-0.45, top=0.07, seed=3, depth=0.5, shrink=0.85, cx=0.012, cy=0.02, size=0.07)

def catmull(pts, n):
    P = [Vector(p) for p in pts]; P = [P[0] * 2 - P[1]] + P + [P[-1] * 2 - P[-2]]
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for k in range(n):
            t = k / n
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2])
    return out

def rope(name, C, m1, m2, rc=0.0013, rs=0.0017, pitch=0.011):
    """Two-ply twisted cord: two helical strands around the centreline (parallel-transport frame)."""
    # resample by arc length
    L = [0.0]
    for a, b in zip(C, C[1:]): L.append(L[-1] + (b - a).length)
    total = L[-1]; n = int(total / pitch * 10)
    S = []
    j = 0
    for i in range(n + 1):
        s = total * i / n
        while j < len(L) - 2 and L[j + 1] < s: j += 1
        t = (s - L[j]) / max(1e-9, L[j + 1] - L[j]); S.append(C[j].lerp(C[j + 1], t))
    T = [(S[min(i + 1, n)] - S[max(i - 1, 0)]).normalized() for i in range(n + 1)]
    Nf = T[0].orthogonal().normalized(); frames = []
    for i in range(n + 1):
        if i:
            Nf = Nf - T[i] * Nf.dot(T[i]); Nf.normalize()
        frames.append((Nf.copy(), T[i].cross(Nf).normalized()))
    for k, m in enumerate((m1, m2)):
        pts = []
        for i in range(n + 1):
            ph = 2 * math.pi * (total * i / n) / pitch + k * math.pi
            Nn, B = frames[i]
            pts.append(S[i] + (Nn * math.cos(ph) + B * math.sin(ph)) * rc)
        xk.tube(f"{name}_ply{k}", pts, rs, m, res=1, bevel_res=2)

def tissue(name, m, rot, top, seed, depth=0.55, shrink=1.0, n=46, cx=0.0, cy=0.0, size=0.13):
    """Square tissue sheet grabbed at its centre and stuffed into the bag: centre deep inside, pleated
    sides squeezed by the bag walls, corners rising above the rim. Crinkle noise on top."""
    rng = np.random.default_rng(seed)
    waves = [(rng.uniform(5, 14), rng.uniform(5, 14), rng.uniform(0, 6.3), rng.uniform(0.6, 1.0)) for _ in range(5)]
    fine = [(rng.uniform(30, 60), rng.uniform(30, 60), rng.uniform(0, 6.3)) for _ in range(3)]
    npl = 4 + seed
    bm = bmesh.new(); grid = []
    for j in range(n + 1):
        row = []
        for i in range(n + 1):
            u = -1 + 2 * i / n; v = -1 + 2 * j / n
            r = math.hypot(u, v) / math.sqrt(2)
            th = math.atan2(v, u) + rot
            corner = abs(math.cos(2 * (math.atan2(v, u)))) ** 2       # 1 at corners and edge mids
            zc = H * (1 - depth)
            z = zc + (H + top - zc) * (r ** 1.15) * (0.82 + 0.18 * corner)
            rad = size * r * (1 + 0.14 * math.sin(npl * th + 2 * r))
            x = cx + rad * math.cos(th); y = cy + rad * math.sin(th)
            limx = (W / 2 - 0.004) * shrink + max(0.0, z - H) * 0.55
            limy = (D / 2 - 0.004) * shrink + max(0.0, z - H) * 0.55
            x = limx * math.tanh(x / limx); y = limy * math.tanh(y / limy)
            amp = 0.008 * (0.3 + r)
            for (a, b, p, w) in waves:
                x += amp * 0.5 * w * math.sin(a * u + b * v + p)
                y += amp * 0.4 * w * math.sin(b * u - a * v + p * 1.7)
                z += amp * 0.6 * w * math.sin(a * v - b * u + p * 0.6)
            for (a, b, p) in fine:
                z += 0.0007 * math.sin(a * u + b * v + p); x += 0.0005 * math.sin(b * u + a * v + p)
            if z < H - 0.002:   # keep inside the walls
                x = max(-W / 2 + 0.003, min(W / 2 - 0.003, x)); y = max(-D / 2 + 0.003, min(D / 2 - 0.003, y))
            row.append(bm.verts.new((x, y, z)))
        grid.append(row)
    for j in range(n):
        for i in range(n):
            bm.faces.new((grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]))
    o = xk.from_bmesh(name, bm, m)
    md = o.modifiers.new("Solid", 'SOLIDIFY'); md.thickness = 0.00025; md.offset = 0
    return o
