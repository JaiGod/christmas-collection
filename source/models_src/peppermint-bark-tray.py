"""Broken peppermint bark on a sheet of parchment.
Reference: classic layered peppermint bark (Williams-Sonoma style / home recipes such as Sally's Baking Addiction):
a slab set in a parchment-lined quarter-sheet pan (about 23 x 33 cm, here a 22 x 16 cm slab), a bottom layer of
dark/semisweet chocolate ~6 mm thick and a top layer of white chocolate ~4-5 mm thick, sprinkled with crushed
candy canes (red, white and pink fragments 2-6 mm) pressed into the top, then broken by hand into irregular
shards. Pan-cast outer edges stay straight with rounded corners; broken edges are jagged."""
import math, random
import bpy, bmesh
from mathutils import Vector, Matrix
import xk

META = dict(name="Peppermint Bark", category="Christmas Food",
            real_size="Bark slab approx. 22 x 16 cm, 10.5 mm thick (6 mm dark + 4.5 mm white); parchment 34 x 26 cm",
            description="Hand-broken shards of layered peppermint bark - dark chocolate base, white chocolate top and "
                        "crushed red, white and pink candy cane pressed in - spread on a sheet of baking parchment. "
                        "Pan-cast outer edges are straight; broken edges are jagged and show both layers.",
            reference="Layered dark/white chocolate peppermint bark set in a parchment-lined sheet pan and broken by hand")

rnd = random.Random(42)
LX, LY = 0.110, 0.080      # half extents of the cast slab
ZD, ZW = 0.0060, 0.0105    # top of dark layer, top of white layer
PAPER = 0.00022


def clip(poly, a, b):
    """Keep part of polygon where (p-a).dot(b-a) <= |b-a|^2/2 (closer to a than b)."""
    n = (b[0] - a[0], b[1] - a[1]); mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    f = lambda p: (p[0] - mid[0]) * n[0] + (p[1] - mid[1]) * n[1]
    out = []
    for i in range(len(poly)):
        p, q = poly[i], poly[(i + 1) % len(poly)]
        fp, fq = f(p), f(q)
        if fp <= 0: out.append(p)
        if (fp <= 0) != (fq <= 0):
            t = fp / (fp - fq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def on_border(p):
    return abs(abs(p[0]) - LX) < 1e-6 or abs(abs(p[1]) - LY) < 1e-6


def roughen(poly):
    """Subdivide broken edges with jitter; keep cast (pan) edges straight."""
    out = []
    for i in range(len(poly)):
        p, q = poly[i], poly[(i + 1) % len(poly)]
        out.append(p)
        if on_border(p) and on_border(q) and (abs(p[0] - q[0]) < 1e-6 or abs(p[1] - q[1]) < 1e-6):
            continue  # cast edge
        L = math.hypot(q[0] - p[0], q[1] - p[1])
        n = max(2, int(L / 0.004))
        nx, ny = -(q[1] - p[1]) / L, (q[0] - p[0]) / L
        er = random.Random(int(abs(p[0] * 1e5) + abs(q[0] * 1e5) + abs(p[1] * 3e5) + abs(q[1] * 3e5)))
        for k in range(1, n):
            t = k / n
            j = er.uniform(-0.0012, 0.0012) * math.sin(math.pi * t)
            out.append((p[0] + t * (q[0] - p[0]) + nx * j, p[1] + t * (q[1] - p[1]) + ny * j))
    return out


def prism(bm, poly, z0, z1, top_jit=0.0):
    b = [bm.verts.new((x, y, z0)) for x, y in poly]
    t = [bm.verts.new((x, y, z1 + rnd.uniform(-top_jit, top_jit))) for x, y in poly]
    bm.faces.new(list(reversed(b))); bm.faces.new(t)
    n = len(poly)
    for i in range(n):
        bm.faces.new((b[i], b[(i + 1) % n], t[(i + 1) % n], t[i]))


def shard_mesh(name, poly, z0, z1, m):
    bm = bmesh.new()
    prism(bm, poly, z0, z1)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, m, smooth=False)
    xk.bevel(o, 0.0007, 2, angle=50)
    return o


def build():
    dark = xk.mat("Dark chocolate", (0.035, 0.016, 0.009), rough=0.32, coat=0.2)
    white = xk.mat("White chocolate", (0.70, 0.64, 0.52), rough=0.4, coat=0.1, sss=0.1)
    red = xk.mat("Candy cane red", (0.62, 0.02, 0.035), rough=0.12, coat=0.8)
    pink = xk.mat("Candy cane pink", (0.85, 0.35, 0.38), rough=0.15, coat=0.7)
    cw = xk.mat("Candy cane white", (0.93, 0.92, 0.9), rough=0.15, coat=0.7, sss=0.25)
    paper = xk.mat("Parchment", (0.55, 0.43, 0.28), rough=0.6)

    # parchment sheet with slightly lifted corners (thin solid, real thickness)
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=34, y_segments=26, size=0.5)
    for v in bm.verts:
        x, y = v.co.x * 0.34, v.co.y * 0.26
        lift = max(0.0, (abs(x) - 0.13)) * 0.12 + max(0.0, (abs(y) - 0.095)) * 0.12
        v.co = Vector((x, y, PAPER + lift * lift * 40))
    sheet = xk.from_bmesh("Parchment", bm, paper)
    md = sheet.modifiers.new("Thick", 'SOLIDIFY'); md.thickness = PAPER; md.offset = -1

    # voronoi break pattern of the cast slab
    seeds = []
    while len(seeds) < 11:
        p = (rnd.uniform(-LX * 0.95, LX * 0.95), rnd.uniform(-LY * 0.95, LY * 0.95))
        if all(math.hypot(p[0] - q[0], p[1] - q[1]) > 0.045 for q in seeds): seeds.append(p)
    rect = [(-LX, -LY), (LX, -LY), (LX, LY), (-LX, LY)]
    cells = []
    for s in seeds:
        poly = list(rect)
        for o in seeds:
            if o is not s: poly = clip(poly, s, o)
        cells.append((s, poly))
    # biggest-first; smallest piece gets stacked on another one
    cells.sort(key=lambda c: -abs(sum(c[1][i][0] * c[1][(i + 1) % len(c[1])][1] - c[1][(i + 1) % len(c[1])][0] * c[1][i][1]
                                       for i in range(len(c[1])))))
    candy_bm = {red: bmesh.new(), pink: bmesh.new(), cw: bmesh.new()}
    for idx, (s, poly) in enumerate(cells):
        rp = roughen(poly)
        cx = sum(p[0] for p in rp) / len(rp); cy = sum(p[1] for p in rp) / len(rp)
        # shards pulled apart after breaking: spread from centre + small random twist
        ang = rnd.uniform(-0.12, 0.12)
        off = Vector((cx * 0.16 + rnd.uniform(-0.004, 0.004), cy * 0.16 + rnd.uniform(-0.004, 0.004), PAPER * 2 + 0.00005))
        local = [(p[0] - cx, p[1] - cy) for p in rp]
        stacked = idx == len(cells) - 1
        # white top is poured slightly short of the broken edge in places: tiny inset
        dk = shard_mesh(f"Shard_{idx}_dark", local, 0.0, ZD, dark)
        wt = shard_mesh(f"Shard_{idx}_white", [(x * 0.995, y * 0.995) for x, y in local], ZD - 0.0002, ZW, white)
        mw = Matrix.Translation(Vector((cx, cy, 0)) + off) @ Matrix.Rotation(ang, 4, 'Z')
        if stacked:   # resting on top of the largest shard, tilted on its edge
            c0 = cells[0][1]
            bx = sum(p[0] for p in c0) / len(c0) * 1.16; by = sum(p[1] for p in c0) / len(c0) * 1.16
            mw = Matrix.Translation((bx + 0.012, by - 0.006, ZW + PAPER * 2 + 0.0035)) @ Matrix.Rotation(0.9, 4, 'Z') @ Matrix.Rotation(0.10, 4, 'X')
        dk.matrix_world = mw; wt.matrix_world = mw
        # crushed candy cane pressed into the white top
        area = abs(sum(local[i][0] * local[(i + 1) % len(local)][1] - local[(i + 1) % len(local)][0] * local[i][1]
                       for i in range(len(local)))) / 2
        n = int(area * 1e4 * 2.6)
        xs = [p[0] for p in local]; ys = [p[1] for p in local]
        placed = 0; tries = 0
        while placed < n and tries < n * 20:
            tries += 1
            x = rnd.uniform(min(xs), max(xs)); y = rnd.uniform(min(ys), max(ys))
            # inside polygon test, with margin
            inside = False
            for i in range(len(local)):
                (x1, y1), (x2, y2) = local[i], local[(i + 1) % len(local)]
                if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1: inside = not inside
            if not inside: continue
            if min(math.hypot(x - px, y - py) for px, py in local) < 0.003: continue
            placed += 1
            sz = rnd.uniform(0.0016, 0.0036) if rnd.random() < 0.75 else rnd.uniform(0.0038, 0.0065)
            col = rnd.choices([red, cw, pink], [0.55, 0.3, 0.15])[0]
            bmc = candy_bm[col]
            ret = bmesh.ops.create_icosphere(bmc, subdivisions=1, radius=1.0)
            sc = Matrix.Diagonal((sz * rnd.uniform(0.6, 1.0), sz * rnd.uniform(0.5, 0.9), sz * rnd.uniform(0.35, 0.6), 1))
            rot = Matrix.Rotation(rnd.uniform(0, 6.3), 4, 'Z') @ Matrix.Rotation(rnd.uniform(-0.4, 0.4), 4, 'X')
            loc = Matrix.Translation((x, y, ZW - sz * 0.08))
            M = mw @ loc @ rot @ sc
            for v in ret['verts']:
                # faceted, fractured candy: jitter the icosphere a little
                v.co = Vector((v.co.x * rnd.uniform(0.8, 1.15), v.co.y * rnd.uniform(0.8, 1.15), v.co.z))
                v.co = M @ v.co
    for col, bmc in candy_bm.items():
        xk.from_bmesh("Crushed candy cane " + col.name.split()[-1], bmc, col, smooth=False)
