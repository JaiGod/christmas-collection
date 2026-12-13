"""Decorative tabletop Santa sleigh: painted red wooden body on scrolled gold-finish iron runners.
Reference: common tabletop decor sleighs (~15 in long x 8 in high x 7 in deep, e.g. scrolled metal / painted wood
holiday sleighs). Body: two shaped side panels (tall rounded back, dip at the seat, swan-neck curl at the dash),
floor board, back board, curved dash board, tufted padded seat + back cushion, gold edge trim and painted gold
scrolls on the sides. Runners: round iron rod that runs flat, sweeps up in front into a spiral curl, with a small
curl at the back, carried on four stanchions per side and tied by two cross bars."""
import math, bmesh
from mathutils import Vector
import xk

META = dict(name="Santa Sleigh (Decor)", category="Tabletop Decor",
            real_size="approx. 38 cm long x 18 cm wide x 22 cm high (15 x 7 x 8.5 in)",
            description="Painted red wooden sleigh with gold-leaf edge trim and painted scrolls, tufted green velvet seat, "
                        "on gold-finish wrought-iron runners with spiral front curls.",
            reference="Typical tabletop holiday decor sleighs, ~15 in W x 8 in H x 7 in D (painted wood / scrolled metal)")

W = 0.17          # outside width of body
T = 0.010         # side panel thickness (10 mm board)
Z0 = 0.060        # underside of body above table (runner height)


def catmull(pts, n=8, closed=True):
    out = []
    P = [Vector(p) for p in pts]
    m = len(P)
    rng = range(m) if closed else range(m - 1)
    for i in rng:
        p0 = P[(i - 1) % m] if closed or i > 0 else P[0]
        p1 = P[i]; p2 = P[(i + 1) % m]
        p3 = P[(i + 2) % m] if closed or i + 2 < m else P[-1]
        for k in range(n):
            t = k / n; t2 = t * t; t3 = t2 * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    if not closed: out.append(P[-1])
    return out


def slab(name, outline_xz, y0, thick, m):
    """Extrude a closed X-Z outline along +Y by thick (starting at y0)."""
    bm = bmesh.new()
    vs = [bm.verts.new((p.x, y0, p.y)) for p in outline_xz]
    f = bm.faces.new(vs)
    r = bmesh.ops.extrude_face_region(bm, geom=[f])
    nv = [e for e in r["geom"] if isinstance(e, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, verts=nv, vec=(0, thick, 0))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, m, smooth=False)
    xk.bevel(o, 0.0025, 3, 35)
    return o


def build():
    red = xk.mat("Sleigh red paint", (0.26, 0.006, 0.010), rough=0.32, coat=0.6)
    gold = xk.mat("Gold leaf trim", (0.86, 0.62, 0.26), rough=0.28, metal=1.0)
    iron = xk.mat("Gold-finish iron", (0.70, 0.52, 0.24), rough=0.4, metal=1.0)
    velvet = xk.mat("Green velvet", (0.010, 0.060, 0.022), rough=0.8, sheen=0.25)
    button = xk.mat("Cushion button", (0.80, 0.60, 0.25), rough=0.3, metal=1.0)

    # ---------------- side panel outline (x forward, z up) ----------------
    ctrl = [(-0.150, Z0), (0.110, Z0),                       # bottom edge
            (0.150, Z0 + 0.025), (0.172, Z0 + 0.075),          # front sweeps up
            (0.168, Z0 + 0.118), (0.148, Z0 + 0.136),          # swan-neck head
            (0.126, Z0 + 0.124), (0.128, Z0 + 0.100),          # head curls back under
            (0.110, Z0 + 0.072), (0.060, Z0 + 0.062),          # dash dips to seat
            (-0.040, Z0 + 0.070), (-0.105, Z0 + 0.095),        # seat rises to back
            (-0.135, Z0 + 0.150), (-0.150, Z0 + 0.158),        # tall rounded back
            (-0.162, Z0 + 0.140), (-0.160, Z0 + 0.060)]
    outline = catmull([Vector(p) for p in ctrl], n=10)
    outline = [Vector((p.x, p.y)) for p in outline]
    for s in (-1, 1):
        y0 = W / 2 - T if s > 0 else -W / 2
        slab("SidePanel_%s" % ("L" if s > 0 else "R"), outline, y0, T, red)

    inner = W - 2 * T
    # floor board
    fl = xk.prim("cube", "Floor", red, loc=(-0.015, 0, Z0 + 0.006), scale=(0.135, inner / 2, 0.006)); xk.bevel(fl, 0.0015, 2)
    # back board (follows back curve, slightly raked)
    bk = xk.prim("cube", "BackBoard", red, loc=(-0.148, 0, Z0 + 0.075), rot=(0, math.radians(-8), 0),
                 scale=(0.006, inner / 2, 0.072)); xk.bevel(bk, 0.0015, 2)
    # curved dash board: bent plate following front of panels
    dash_pts = catmull([Vector(p) for p in [(0.100, Z0 + 0.010), (0.140, Z0 + 0.030), (0.158, Z0 + 0.070), (0.150, Z0 + 0.100)]], n=8, closed=False)
    bm = bmesh.new()
    rows = []
    for p in dash_pts:
        rows.append([bm.verts.new((p.x, -inner / 2, p.y)), bm.verts.new((p.x, inner / 2, p.y))])
    for a, b in zip(rows, rows[1:]):
        bm.faces.new((a[0], a[1], b[1], b[0]))
    dash = xk.from_bmesh("DashBoard", bm, red, smooth=True)
    md = dash.modifiers.new("Solid", 'SOLIDIFY'); md.thickness = 0.006; md.offset = 1.0

    # ---------------- padded seat + back cushion (tufted) ----------------
    seat = xk.prim("cube", "SeatCushion", velvet, loc=(-0.080, 0, Z0 + 0.028), scale=(0.060, inner / 2 - 0.002, 0.016))
    xk.bevel(seat, 0.010, 4, 30)
    back = xk.prim("cube", "BackCushion", velvet, loc=(-0.133, 0, Z0 + 0.090), rot=(0, math.radians(-14), 0),
                   scale=(0.012, inner / 2 - 0.004, 0.048))
    xk.bevel(back, 0.009, 4, 30)
    # tuft buttons
    for ix in (-0.105, -0.055):
        for iy in (-0.035, 0.035):
            xk.prim("uv_sphere", "Tuft", button, loc=(ix, iy, Z0 + 0.0438), radius=0.0032, segments=12, ring_count=8)
    for iz in (0.075, 0.110):
        for iy in (-0.048, 0.0, 0.048):
            # back cushion front face, tilted -14 deg
            zc = Z0 + iz; xc = -0.133 + 0.0125 + (zc - (Z0 + 0.090)) * math.tan(math.radians(14)) * -1
            xk.prim("uv_sphere", "Tuft", button, loc=(xc, iy, zc), radius=0.0032, segments=12, ring_count=8)

    # ---------------- gold trim: rod along panel top edge + painted scrolls ----------------
    top = [p for p in outline if p.y > Z0 + 0.012]
    # walk the outline from the back-bottom going forward along the top: outline is ordered bottom->front->top->back
    idx = [i for i, p in enumerate(outline) if p.x > 0.152 and p.y > Z0 + 0.05]
    start = idx[0]
    path = outline[start:] + []
    path = [p for p in path if p.y > Z0 + 0.03]
    for s in (-1, 1):
        y = s * (W / 2 + 0.0008)
        pts = [(p.x, y, p.y + 0.0015) for p in path[::2]]
        xk.tube("TopTrim", pts, 0.0024, gold, res=4)
        # painted gold S-scroll (thin raised line work on the side panel)
        sc = []
        for k in range(28):
            a = -math.pi / 2 - 2 * math.pi * 1.15 * (1 - k / 27)
            r = 0.0035 + 0.0085 * k / 27
            sc.append((-0.100 + r * math.cos(a), y + s * 0.0005, Z0 + 0.0475 + r * math.sin(a)))
        for k in range(1, 28):
            a = math.pi / 2 - 2 * math.pi * 1.15 * (k / 27)
            r = 0.012 - 0.0085 * k / 27
            sc.append((0.010 + r * math.cos(a), y + s * 0.0005, Z0 + 0.024 + r * math.sin(a)))
        xk.tube("PaintScroll", sc, 0.0011, gold, res=3)
        # gold band along bottom edge
        xk.tube("BottomTrim", [(-0.158, y, Z0 + 0.004), (0.0, y, Z0 + 0.004), (0.112, y, Z0 + 0.004)], 0.0018, gold, res=4)

    # ---------------- runners (round iron rod 10 mm) ----------------
    rr = 0.0045
    for s in (-1, 1):
        y = s * (W / 2 - 0.018)
        pts = []
        # small curl at back
        for k in range(8):
            a = math.pi * 0.5 + k / 7 * math.pi * 1.1
            pts.append((-0.175 + 0.010 * math.cos(a), y, 0.016 + 0.010 * math.sin(a)))
        pts = pts[::-1]
        pts += [(-0.150, y, rr), (-0.05, y, rr), (0.06, y, rr), (0.14, y, rr + 0.004)]
        # sweep up and spiral inward at the front
        cx, cz = 0.168, 0.150
        for k in range(30):
            a = -math.pi * 0.55 + k / 29 * math.pi * 2.3
            r = 0.062 * math.exp(-0.25 * (a + math.pi * 0.55))
            pts.append((cx + r * math.cos(a) * 0.75, y, cz + r * math.sin(a)))
        pts = pts[:8] + pts[8:]
        xk.tube("Runner", pts, rr, iron, res=6, bevel_res=3)
        # stanchions: runner to body underside, with gold ferrule
        for x in (-0.120, -0.040, 0.040, 0.105):
            xk.prim("cylinder", "Stanchion", iron, loc=(x, y, (rr + Z0) / 2), radius=0.0035, depth=Z0 - rr, vertices=16)
            xk.prim("cylinder", "Ferrule", gold, loc=(x, y, Z0 - 0.003), radius=0.0055, depth=0.006, vertices=16)
        # decorative S-brace between first two stanchions
        sb = [(-0.115, y, 0.015), (-0.095, y, 0.040), (-0.070, y, 0.020), (-0.045, y, 0.045)]
        xk.tube("Brace", sb, 0.0022, iron, res=6)
    # cross bars tying the runners
    for x in (-0.080, 0.075):
        xk.prim("cylinder", "CrossBar", iron, loc=(x, 0, Z0 - 0.010), rot=(math.pi / 2, 0, 0),
                radius=0.003, depth=W - 0.036, vertices=16)
