"""Folding wire music stand holding an open carol book, with a small lantern clipped to its side.
Construction follows the common folding (Hamilton/Manhasset-style wire) stand: tripod of three steel legs
pivoting on a bottom collar with struts to a sliding collar, rubber feet, outer tube + telescoping inner tube
with a height-lock wing screw, tilt knuckle with wing nut, and a wire desk (frame, cross bars, fan diagonals,
mounting plate) with a flat book ledge and lip. The open hardback carol book has two curved page blocks
(pages rise toward the gutter) printed with generic music staves only. A spring clip on the side rail
carries a wire arm from which a small black metal lantern hangs (glass panes, LED candle)."""
import math, bmesh, bpy
import numpy as np
from mathutils import Vector, Matrix
import xk

META = dict(name="Carol Music Stand", category="Music & Carols",
            real_size="approx. 1.25 m tall; desk 480 x 270 mm; tripod span ~560 mm; book 205 x 275 mm",
            description="Black folding wire music stand with an open carol book of staff notation on its ledge and "
                        "a small clip-on lantern with a warm LED candle.",
            reference="Typical folding wire music stand (desk ~19 x 10.5 in, height range ~0.7-1.3 m, tripod base); "
                      "hardback carol book ~8 x 11 in; mini hanging candle lantern ~5 x 5 x 10 cm")

TILT = math.radians(-20)          # desk leans back
DESK_O = Vector((0, -0.0318, 0.983))
RX = Matrix.Rotation(TILT, 4, 'X')
DM = Matrix.Translation(DESK_O) @ RX


def catmull(pts, n=6):
    P = [Vector(p) for p in pts]
    P = [P[0] * 2 - P[1]] + P + [P[-1] * 2 - P[-2]]
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for k in range(n):
            t = k / n
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2])
    return out


def rod(name, pts, r, m, smooth_n=1, bres=2, xf=None):
    """Straight-segment (or smoothed) rod through points. xf: matrix applied to points (desk space)."""
    if xf is not None: pts = [xf @ Vector(p) for p in pts]
    dense = catmull(pts, smooth_n) if smooth_n > 1 else [Vector(p) for p in pts]
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
    cu.bevel_depth = r; cu.bevel_resolution = bres; cu.use_fill_caps = True
    sp = cu.splines.new('POLY'); sp.points.add(len(dense) - 1)
    for p, d in zip(sp.points, dense): p.co = (d.x, d.y, d.z, 1.0)
    o = xk.link(bpy.data.objects.new(name, cu)); o.data.materials.append(m)
    o = xk.to_mesh(o); xk.shade_smooth(o)
    return o


def box(name, x0, x1, y0, y1, z0, z1, m, bev=0.0, xf=None):
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((x0 + (v.co.x + 0.5) * (x1 - x0), y0 + (v.co.y + 0.5) * (y1 - y0), z0 + (v.co.z + 0.5) * (z1 - z0)))
    if xf is not None:
        bmesh.ops.transform(bm, matrix=xf, verts=bm.verts)
    o = xk.from_bmesh(name, bm, m, smooth=False)
    if bev: xk.bevel(o, bev, 2)
    return o


def page_tex(seed, W=320, H=440):
    rng = np.random.default_rng(seed)
    img = np.zeros((H, W, 4), np.float32)
    paper = np.array([0.80, 0.75, 0.62])
    img[..., :3] = paper * (0.97 + 0.03 * rng.random((H, W, 1)))
    img[..., 3] = 1
    ink = np.array([0.06, 0.05, 0.05])
    mx0, mx1 = 26, W - 26
    sp = 5
    # staves from top (image row 0 = bottom in Blender, so flip later)
    tops = [60 + i * 52 for i in range(7)]
    for t in tops:
        for l in range(5):
            img[t + l * sp, mx0:mx1, :3] = ink
        # bar lines
        for bx in np.linspace(mx0, mx1 - 1, 5).astype(int):
            img[t:t + 4 * sp + 1, bx:bx + 1, :3] = ink
        # clef-like generic mark: thick vertical stroke at start
        img[t - 4:t + 4 * sp + 5, mx0 + 6:mx0 + 8, :3] = ink
        # note heads + stems
        x = mx0 + 26
        while x < mx1 - 10:
            if x % 1 == 0 and any(abs(x - b) < 6 for b in np.linspace(mx0, mx1 - 1, 5)):
                x += 8; continue
            pos = rng.integers(-2, 11)
            cy = t + pos * sp // 2 + (pos % 2) * 0
            cy = int(t + pos * sp / 2)
            yy, xx = np.ogrid[-4:5, -5:6]
            mask = ((xx / 4.2) ** 2 + (yy / 2.9) ** 2) <= 1
            filled = rng.random() > 0.25
            y0, x0 = cy - 4, x - 5
            if 0 <= y0 and y0 + 9 < H:
                sub = img[y0:y0 + 9, x0:x0 + 11, :3]
                if filled:
                    sub[mask] = ink
                else:
                    ring = mask & (((xx / 2.6) ** 2 + (yy / 1.6) ** 2) > 1)
                    sub[ring] = ink
                up = pos < 4
                if up: img[cy - 17:cy + 1, x + 3:x + 5, :3] = ink
                else: img[cy:cy + 18, x - 5:x - 3, :3] = ink
            x += int(rng.choice([14, 18, 22, 28]))
        # lyric line placeholder: soft grey dashes (no readable text)
        for lx in range(mx0 + 20, mx1 - 20, 24):
            img[t + 4 * sp + 12:t + 4 * sp + 14, lx:lx + int(rng.integers(8, 18)), :3] = paper * 0.55
    # holly-red title band at top (decorative rule, no text)
    img[18:22, mx0:mx1, :3] = np.array([0.45, 0.03, 0.03])
    img[26:27, mx0 + 40:mx1 - 40, :3] = np.array([0.1, 0.25, 0.1])
    return np.ascontiguousarray(img[::-1])


def page_block(name, side, w, h, mats, xf):
    """side=-1 left page, +1 right. Block in desk space: bottom on y=yb (toward front is -y)."""
    yb = -0.0036
    NU = 36
    bm = bmesh.new()
    uv_l = bm.loops.layers.uv.new("UVMap")
    top, bot = [], []
    for i in range(NU + 1):
        f = i / NU          # 0 at gutter, 1 at outer edge
        x = side * (0.003 + f * w)
        rise = 0.004 + 0.016 * math.exp(-f / 0.09) * (1 - f) + 0.003 * math.sin(f * math.pi)
        rowt, rowb = [], []
        for z in (0.004, 0.004 + h):
            rowt.append(bm.verts.new((x, yb - rise, z)))
            rowb.append(bm.verts.new((x, yb, z)))
        top.append(rowt); bot.append(rowb)
    def face(vs, mi, uvs=None):
        if side > 0: vs = vs[::-1]; uvs = uvs[::-1] if uvs else None
        fc = bm.faces.new(vs); fc.material_index = mi; fc.smooth = True
        if uvs:
            for lp, uv in zip(fc.loops, uvs): lp[uv_l].uv = uv
        return fc
    for i in range(NU):
        u0, u1 = i / NU, (i + 1) / NU
        if side < 0: uu0, uu1 = 1 - u0, 1 - u1
        else: uu0, uu1 = u0, u1
        face([top[i][0], top[i + 1][0], top[i + 1][1], top[i][1]], 0, [(uu0, 0), (uu1, 0), (uu1, 1), (uu0, 1)])
        face([bot[i][1], bot[i + 1][1], bot[i + 1][0], bot[i][0]], 1)
        face([bot[i][0], bot[i + 1][0], top[i + 1][0], top[i][0]], 1)
        face([top[i][1], top[i + 1][1], bot[i + 1][1], bot[i][1]], 1)
    face([bot[0][0], top[0][0], top[0][1], bot[0][1]], 1)
    face([bot[NU][1], top[NU][1], top[NU][0], bot[NU][0]], 1)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh.ops.transform(bm, matrix=xf, verts=bm.verts)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    o = xk.link(bpy.data.objects.new(name, me))
    for m in mats: o.data.materials.append(m)
    return o


def build():
    steel = xk.mat("Black powder-coated steel", (0.018, 0.018, 0.02), rough=0.45, metal=0.6)
    chrome = xk.mat("Zinc plated steel", (0.7, 0.7, 0.68), rough=0.25, metal=1.0)
    rubber = xk.mat("Rubber feet", (0.01, 0.01, 0.01), rough=0.85)
    cloth = xk.mat("Book cloth red", (0.30, 0.015, 0.02), rough=0.8, sheen=0.4)
    edge = xk.mat("Page edges", (0.78, 0.73, 0.6), rough=0.9)
    gold = xk.mat("Gilt", (0.85, 0.65, 0.3), rough=0.3, metal=1.0)
    glass = xk.mat("Lantern glass", (0.95, 0.95, 0.92), rough=0.04, trans=1.0, ior=1.5)
    wax = xk.mat("LED candle wax", (0.85, 0.8, 0.68), rough=0.5, sss=0.2)
    flame = xk.mat("LED flame", (1.0, 0.7, 0.3), rough=0.4, emit=(1.0, 0.6, 0.2), emit_strength=6.0)

    # ---------------- tripod base + tubes ----------------
    xk.prim("cylinder", "Outer tube", steel, loc=(0, 0, 0.39), radius=0.0095, depth=0.62, vertices=24)
    xk.prim("cylinder", "Inner tube", chrome, loc=(0, 0, 0.86), radius=0.0072, depth=0.36, vertices=20)
    xk.prim("cylinder", "Height collar", steel, loc=(0, 0, 0.705), radius=0.0125, depth=0.026, vertices=24)
    rod("Height screw", [(0.012, 0, 0.705), (0.03, 0, 0.705)], 0.003, chrome)
    xk.prim("uv_sphere", "Height wing", steel, loc=(0.034, 0, 0.705), scale=(0.004, 0.003, 0.012), radius=1.0, segments=16, ring_count=8)
    xk.prim("cylinder", "Bottom collar", steel, loc=(0, 0, 0.10), radius=0.015, depth=0.03, vertices=24)
    xk.prim("cylinder", "Strut collar", steel, loc=(0, 0, 0.22), radius=0.014, depth=0.024, vertices=24)
    xk.prim("cylinder", "Tube end cap", rubber, loc=(0, 0, 0.083), radius=0.0098, depth=0.006, vertices=24)
    for k in range(3):
        a = math.radians(90 + 120 * k)
        d = Vector((math.cos(a), math.sin(a), 0))
        p0 = d * 0.016 + Vector((0, 0, 0.10)); p1 = d * 0.28 + Vector((0, 0, 0.012))
        rod("Leg", [p0, p1], 0.0048, steel)
        foot = xk.prim("uv_sphere", "Foot", rubber, loc=p1 + Vector((0, 0, -0.0005)), scale=(0.011, 0.011, 0.0125), radius=1.0, segments=16, ring_count=8)
        pm = p0.lerp(p1, 0.42)
        rod("Strut", [d * 0.014 + Vector((0, 0, 0.22)), pm + Vector((0, 0, 0.006))], 0.0032, steel)
        xk.prim("cylinder", "Pivot rivet", chrome, loc=pm + Vector((0, 0, 0.006)), rot=(math.pi / 2, 0, a), radius=0.0035, depth=0.014, vertices=12)

    # ---------------- tilt knuckle ----------------
    xk.prim("cylinder", "Tilt knuckle", steel, loc=(0, 0, 1.04), rot=(0, math.pi / 2, 0), radius=0.012, depth=0.034, vertices=24)
    xk.prim("cylinder", "Tilt stem", steel, loc=(0, 0, 1.03), radius=0.0085, depth=0.02, vertices=20)
    rod("Tilt screw", [(0.017, 0, 1.04), (0.032, 0, 1.04)], 0.0028, chrome)
    xk.prim("uv_sphere", "Tilt wing", steel, loc=(0.036, 0, 1.04), scale=(0.0035, 0.012, 0.004), radius=1.0, segments=16, ring_count=8)

    # ---------------- wire desk (desk space: x across, z up the desk, -y front) ----------------
    W, H = 0.24, 0.27
    ry = 0.0045
    r = 0.0028
    rod("Desk frame", [(-W, ry, 0.004), (-W, ry, H), (W, ry, H), (W, ry, 0.004)], r, steel, xf=DM)
    rod("Desk bottom", [(-W, ry, 0.004), (W, ry, 0.004)], r, steel, xf=DM)
    rod("Desk mid", [(-W, ry, 0.14), (W, ry, 0.14)], r * 0.85, steel, xf=DM)
    for x in (-0.08, 0.08):
        rod("Desk upright", [(x, ry, 0.004), (x, ry, H)], r * 0.85, steel, xf=DM)
    for sx in (-1, 1):
        rod("Desk fan", [(0, ry + 0.0055, 0.03), (sx * W * 0.97, ry + 0.0055, H - 0.008)], r * 0.9, steel, xf=DM)
        rod("Desk fan low", [(0, ry + 0.0055, 0.03), (sx * W * 0.97, ry + 0.0055, 0.13)], r * 0.9, steel, xf=DM)
    box("Desk mount plate", -0.03, 0.03, ry + 0.003, ry + 0.007, 0.02, 0.085, steel, 0.001, xf=DM)
    box("Desk bracket", -0.012, 0.012, ry + 0.007, 0.040, 0.045, 0.07, steel, 0.001, xf=DM)
    for x in (-0.018, 0.018):
        xk.prim("cylinder", "Mount rivet", chrome, loc=DM @ Vector((x, ry + 0.0015, 0.075)), rot=(TILT + math.pi / 2, 0, 0), radius=0.003, depth=0.004, vertices=12)
    # book ledge with lip
    box("Ledge", -W - 0.004, W + 0.004, -0.036, ry + 0.003, -0.0016, 0.0, steel, 0.0005, xf=DM)
    box("Ledge lip", -W - 0.004, W + 0.004, -0.0376, -0.036, -0.0016, 0.013, steel, 0.0005, xf=DM)

    # ---------------- open carol book ----------------
    BW, BH = 0.205, 0.275
    page_l = xk.image_mat("Carol page L", page_tex(3), rough=0.85)
    page_r = xk.image_mat("Carol page R", page_tex(8), rough=0.85)
    for sx in (-1, 1):
        box("Book cover", (0 if sx > 0 else -BW - 0.004), (BW + 0.004 if sx > 0 else 0), -0.0033, -0.0008,
            0.0006, BH + 0.0006, cloth, 0.0008, xf=DM)
        page_block("Pages", sx, BW - 0.006, BH - 0.007, [page_r if sx > 0 else page_l, edge], DM)
    # rounded spine behind gutter + ribbon bookmark hanging over the bottom
    sp = xk.prim("cylinder", "Spine", cloth, loc=DM @ Vector((0, -0.0007, 0.0006 + BH / 2)), rot=(TILT, 0, 0),
                 radius=0.006, depth=BH, vertices=20, scale=(1, 0.35, 1))
    rod("Bookmark", [(0.004, -0.012, BH - 0.01), (0.012, -0.010, 0.12), (0.02, -0.011, 0.03), (0.024, -0.03, 0.006)], 0.0012, gold,
        smooth_n=6, xf=DM)

    # ---------------- spring clip + arm + mini lantern ----------------
    # clip on the right side rail, at desk height 0.20
    cz = 0.20
    box("Clip jaw front", W - 0.006, W + 0.012, ry - 0.0045, ry - 0.0032, cz - 0.02, cz + 0.02, chrome, 0.0004, xf=DM)
    box("Clip jaw back", W - 0.006, W + 0.012, ry + 0.0032, ry + 0.0045, cz - 0.02, cz + 0.02, chrome, 0.0004, xf=DM)
    xk.prim("cylinder", "Clip spring", steel, loc=DM @ Vector((W + 0.012, ry, cz)), rot=(TILT, 0, 0), radius=0.0042, depth=0.03, vertices=16)
    p_clip = DM @ Vector((W + 0.014, ry, cz + 0.012))
    hook = Vector((W + 0.075, p_clip.y, p_clip.z + 0.03))
    rod("Lantern arm", [p_clip, p_clip + Vector((0.025, 0, 0.012)), hook + Vector((-0.012, 0, 0.004)), hook + Vector((0, 0, 0.004)),
                        hook + Vector((0.006, 0, -0.002)), hook + Vector((0.004, 0, -0.008))], 0.0016, chrome, smooth_n=6)
    # lantern hangs: ring centred under hook
    L = Vector((hook.x, hook.y, hook.z - 0.016))
    ringo = xk.prim("torus", "Lantern ring", steel, loc=L + Vector((0, 0, 0.004)), rot=(math.pi / 2, 0, 0),
                    major_radius=0.0085, minor_radius=0.0014, major_segments=24, minor_segments=8)
    top = L.z - 0.004
    xk.prim("cone", "Lantern roof", steel, loc=(L.x, L.y, top - 0.012), radius1=0.034, radius2=0.004, depth=0.022, vertices=4,
            rot=(0, 0, math.pi / 4))
    xk.prim("cylinder", "Roof finial", steel, loc=(L.x, L.y, top - 0.0005), radius=0.004, depth=0.006, vertices=12)
    bz1 = top - 0.023
    bz0 = bz1 - 0.07
    s = 0.024
    box("Lantern top plate", L.x - s, L.x + s, L.y - s, L.y + s, bz1 - 0.003, bz1, steel, 0.0006)
    box("Lantern base", L.x - s - 0.002, L.x + s + 0.002, L.y - s - 0.002, L.y + s + 0.002, bz0 - 0.006, bz0, steel, 0.001)
    for ax in (-1, 1):
        for ay in (-1, 1):
            box("Lantern post", L.x + ax * s - 0.0022, L.x + ax * s + 0.0022, L.y + ay * s - 0.0022, L.y + ay * s + 0.0022, bz0, bz1 - 0.003, steel)
    g = s - 0.0028
    box("Glass F", L.x - g, L.x + g, L.y - s + 0.0012, L.y - s + 0.0027, bz0 + 0.0005, bz1 - 0.0035, glass)
    box("Glass B", L.x - g, L.x + g, L.y + s - 0.0027, L.y + s - 0.0012, bz0 + 0.0005, bz1 - 0.0035, glass)
    box("Glass L", L.x - s + 0.0012, L.x - s + 0.0027, L.y - g, L.y + g, bz0 + 0.0005, bz1 - 0.0035, glass)
    box("Glass R", L.x + s - 0.0027, L.x + s - 0.0012, L.y - g, L.y + g, bz0 + 0.0005, bz1 - 0.0035, glass)
    xk.prim("cylinder", "LED candle", wax, loc=(L.x, L.y, bz0 + 0.016), radius=0.0095, depth=0.032, vertices=24)
    xk.prim("uv_sphere", "LED flame", flame, loc=(L.x, L.y, bz0 + 0.038), scale=(0.0035, 0.0035, 0.0075), radius=1.0, segments=16, ring_count=8)
