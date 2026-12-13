"""Gingerbread house on a snow-iced cake board.
Reference: classic home-baker template (e.g. King Arthur / Betty Crocker style): 5 in wide gable ends with 4 in
eaves rising to a 7 in peak, 6 in side walls, roof slabs with ~3/4 in overhang, dough rolled 1/4 in (6.5 mm baked),
assembled with royal icing. Melted hard-candy windows, shell-piped icing on every seam, icing snow + icicles on the roof,
gumdrops on the ridge and base, peppermint-disc path, striped candy canes at the door, 11.5 in square foil cake drum."""
import math, os, importlib.util
import bpy, bmesh
import numpy as np
from mathutils import Matrix, Vector
from scipy.ndimage import gaussian_filter
import xk

META = dict(name="Gingerbread House", category="Christmas Baking",
            real_size="House 127 x 152 mm footprint, 7 in (178 mm) to the ridge; board 290 x 290 mm; ~215 mm overall height",
            description="Baked gingerbread house with gable walls, overhanging roof slabs under thick icing snow and icicles, "
                        "shell-piped royal-icing seams, melted-candy windows, gumdrops, candy canes and a peppermint path on a foil cake board.",
            reference="Standard 5x6x7 in home gingerbread house template (1/4 in dough), royal icing piping, gumdrops, peppermint discs")

W, D, T = 127.0, 152.0, 6.5        # house width (x), depth (y), dough thickness  (mm)
EAVE, PEAK = 102.0, 178.0
BOARD_H = 10.0
Z0 = BOARD_H + 1.0                 # house sits on board, bedded in snow icing
RNG = np.random.default_rng(12)


# ------------------------------------------------------------------ helpers
def box_uv(o, s=1 / 60.0):
    """Box-projection UVs (mm scale) so the tiling gingerbread texture lands on every face."""
    me = o.data
    if not me.uv_layers: me.uv_layers.new(name="UVMap")
    uvl = me.uv_layers.active.data
    for p in me.polygons:
        n = p.normal; ax = max(range(3), key=lambda i: abs(n[i]))
        for li in p.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            a, b = [(co.y, co.z), (co.x, co.z), (co.x, co.y)][ax]
            uvl[li].uv = (a * s, b * s)


def slab(name, origin, ax, ay, az, m=None):
    """Parallelepiped from an origin corner and three edge vectors."""
    o = Vector(origin); ax, ay, az = Vector(ax), Vector(ay), Vector(az)
    bm = bmesh.new()
    c = [bm.verts.new(o + ax * i + ay * j + az * k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    idx = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    for f in idx: bm.faces.new([c[i] for i in f])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m, smooth=False)


def prism_xz(name, poly, y0, y1, m=None):
    """Extrude an XZ polygon between y0 and y1."""
    bm = bmesh.new()
    a = [bm.verts.new((x, y0, z)) for x, z in poly]
    b = [bm.verts.new((x, y1, z)) for x, z in poly]
    bm.faces.new(a); bm.faces.new(list(reversed(b)))
    n = len(poly)
    for i in range(n):
        bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m, smooth=False)


def cut(o, cutter):
    md = o.modifiers.new("Cut", 'BOOLEAN'); md.operation = 'DIFFERENCE'; md.object = cutter; md.solver = 'EXACT'
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.modifier_apply(modifier=md.name)


def remove(o):
    bpy.data.objects.remove(o, do_unlink=True)


def arch_cutter(name, cx, z0, w, h, y0, y1):
    """Door/window opening: rectangle with a semicircular head."""
    r = w / 2; poly = [(cx - r, z0), (cx + r, z0)]
    for i in range(17):
        a = math.pi * i / 16
        poly.append((cx + r * math.cos(a), z0 + h - r + r * math.sin(a)))
    return prism_xz(name, poly, y0, y1)


def tex_ginger(name, base, size=256):
    n1 = gaussian_filter(RNG.standard_normal((size, size)), 1.0, mode='wrap')
    n2 = gaussian_filter(RNG.standard_normal((size, size)), 10.0, mode='wrap')
    col = np.array(base)[None, None, :] * (1 + 0.12 * (n1 / np.abs(n1).max())[..., None]
                                          + 0.12 * (n2 / np.abs(n2).max())[..., None])
    rgba = np.ones((size, size, 4), np.float32); rgba[..., :3] = np.clip(col, 0, 1)
    return xk.image_mat(name, rgba, rough=0.8)


def bead_line(name, pts, r, m, spacing, squash=0.75):
    """Shell/bead border piped with a round tip: a row of slightly overlapping icing dollops."""
    proto = xk.prim("uv_sphere", name, m, radius=r, segments=12, ring_count=7)
    pts = [Vector(p) for p in pts]
    L = sum((b - a).length for a, b in zip(pts, pts[1:]))
    n = max(2, int(L / spacing))
    out = []
    for i in range(n + 1):
        d = L * i / n
        for a, b in zip(pts, pts[1:]):
            sl = (b - a).length
            if d <= sl + 1e-6:
                p = a + (b - a) * (d / sl) if sl else a; break
            d -= sl
        j = RNG.uniform(0.9, 1.1)
        o = proto if i == 0 else xk.dup(proto)
        o.location = p; o.scale = (j, j, j * squash)
        out.append(o)
    return out


def gumdrop(name, loc, r, col, rot=0.0):
    prof = [(0, 0), (r, 0), (r * 1.0, r * 0.15), (r * 0.93, r * 0.6), (r * 0.78, r * 1.05),
            (r * 0.55, r * 1.33), (r * 0.28, r * 1.48), (0, r * 1.52)]
    o = xk.lathe(name, prof, xk.mat("Gumdrop " + str(col), col, rough=0.6, sheen=0.1, sss=0.05), segments=28)
    o.location = loc; o.rotation_euler = (0, 0, rot)
    return o


def peppermint_disc(name, loc, r=11.0, h=6.0, rot=0.0):
    """Round starlight mint: pinwheel of 8 red/white wedges, UV-projected from the top."""
    S = 256
    yy, xx = np.mgrid[0:S, 0:S]; X = (xx + 0.5) / S * 2 - 1; Y = (yy + 0.5) / S * 2 - 1
    ang = np.arctan2(Y, X) + 0.55 * np.hypot(X, Y)       # slight swirl
    w = 0.5 + 0.5 * np.cos(ang * 8)
    red = np.clip((w - 0.5) * 8 + 0.5, 0, 1) * (np.hypot(X, Y) > 0.12)
    col = np.array([0.93, 0.92, 0.9])[None, None] * (1 - red[..., None]) + np.array([0.65, 0.01, 0.02])[None, None] * red[..., None]
    rgba = np.ones((S, S, 4), np.float32); rgba[..., :3] = col
    if "PepMat" not in bpy.data.materials:
        m = xk.image_mat("PepMat", rgba, rough=0.15, coat=0.7)
    else:
        m = bpy.data.materials["PepMat"]
    prof = [(0, 0), (r * 0.9, 0), (r, h * 0.25), (r, h * 0.7), (r * 0.9, h), (0, h * 1.05)]
    o = xk.lathe(name, prof, m, segments=48)
    me = o.data; me.uv_layers.new(name="UVMap"); uvl = me.uv_layers.active.data
    for p in me.polygons:
        for li in p.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            uvl[li].uv = (co.x / (2 * r) + 0.5, co.y / (2 * r) + 0.5)
    o.location = loc; o.rotation_euler = (0, 0, rot)
    return o


def icing_sheet(name, origin, ax, ay, nx, ny, base, amp, m, edge_drop=0.0, thick=1.2):
    """Lumpy spread-icing snow layer over a rectangle (origin + u*ax + v*ay), lifted along its normal."""
    o = Vector(origin); ax = Vector(ax); ay = Vector(ay)
    nrm = ax.cross(ay).normalized()
    hgt = gaussian_filter(RNG.standard_normal((nx + 1, ny + 1)), 2.5)
    hgt = hgt / np.abs(hgt).max()
    bm = bmesh.new(); vs = []
    for i in range(nx + 1):
        row = []
        for j in range(ny + 1):
            u, v = i / nx, j / ny
            e = min(u, 1 - u, v, 1 - v)                    # distance to edge (0..0.5)
            k = min(1.0, e * 14)                           # rounded-off margin
            h = (base + amp * hgt[i, j]) * math.sqrt(k)
            p = o + ax * u + ay * v + nrm * h
            row.append(bm.verts.new(p))
        vs.append(row)
    for i in range(nx):
        for j in range(ny):
            bm.faces.new((vs[i][j], vs[i + 1][j], vs[i + 1][j + 1], vs[i][j + 1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    s = xk.from_bmesh(name, bm, m)
    md = s.modifiers.new("Solid", 'SOLIDIFY'); md.thickness = thick; md.offset = -1
    return s


def icicle(name, loc, length, r, m):
    prof = [(0, -length)]
    for i in range(1, 9):
        t = i / 8
        prof.append((r * (t ** 0.8) * (1 + 0.15 * math.sin(t * 9)), -length * (1 - t)))
    prof.append((0, 0.5))
    o = xk.lathe(name, prof, m, segments=10)
    o.location = loc
    return o


def load_cane_module():
    p = os.path.join(xk.ROOT, "models_src", "candy-cane.py")
    spec = importlib.util.spec_from_file_location("cc_mod", p)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ build
def build():
    ginger = tex_ginger("Gingerbread", (0.30, 0.105, 0.032))
    icing = xk.mat("Royal icing", (0.90, 0.895, 0.875), rough=0.55, sss=0.12)
    snow = xk.mat("Snow icing", (0.88, 0.89, 0.9), rough=0.62, sss=0.15)
    foil = xk.mat("Board foil", (0.8, 0.8, 0.82), rough=0.32, metal=1.0)
    candy_glass = xk.mat("Melted candy window", (0.95, 0.55, 0.08), rough=0.12, trans=0.55,
                         emit=(1.0, 0.55, 0.15), emit_strength=0.6, ior=1.5)

    # ---------- cake board + spread snow
    BW, BD, BY = 290.0, 290.0, -28.0      # 11.5 in square drum, house set back to leave a front yard
    b = slab("Cake board", (-BW / 2, -BD / 2 + BY, 0), (BW, 0, 0), (0, BD, 0), (0, 0, BOARD_H), foil); xk.bevel(b, 1.5, 2)
    icing_sheet("Board snow", (-BW / 2 + 4, -BD / 2 + 4 + BY, BOARD_H), (BW - 8, 0, 0), (0, BD - 8, 0), 72, 72,
                2.0, 1.6, snow, thick=1.5)

    # ---------- walls (front gable faces -Y)
    gable = [(-W / 2, 0), (W / 2, 0), (W / 2, EAVE), (0, PEAK), (-W / 2, EAVE)]
    gable = [(x, z + Z0) for x, z in gable]
    walls = []
    front = prism_xz("Gable front", gable, -D / 2, -D / 2 + T, ginger)
    back = prism_xz("Gable back", gable, D / 2 - T, D / 2, ginger)
    walls += [front, back]
    # door: 40 x 64 mm arched opening
    c = arch_cutter("c", 0, Z0 - 1, 40, 65, -D / 2 - 5, -D / 2 + T + 5); cut(front, c); remove(c)
    # round attic windows in both gables
    for g, y in ((front, -D / 2), (back, D / 2 - T)):
        bpy.ops.mesh.primitive_cylinder_add(radius=13, depth=30, vertices=32, location=(0, y + T / 2, Z0 + 128),
                                            rotation=(math.pi / 2, 0, 0))
        c = bpy.context.active_object; cut(g, c); remove(c)
    # side walls between the gables, two arched windows each
    for s in (-1, 1):
        x0 = W / 2 - T if s > 0 else -W / 2
        sw = slab("Side wall", (x0, -D / 2 + T, Z0), (T, 0, 0), (0, D - 2 * T, 0), (0, 0, EAVE), ginger)
        for wy in (-34, 34):
            cbm = arch_cutter("c", 0, 0, 28, 38, -15, 15)
            cbm.rotation_euler = (0, 0, math.pi / 2); cbm.location = (s * (W / 2 - T / 2), wy, Z0 + 44)
            bpy.context.view_layer.update()
            cut(sw, cbm); remove(cbm)
        walls.append(sw)
    for wl in walls:
        box_uv(wl); xk.bevel(wl, 0.8, 2)

    # melted-candy panes set behind the openings (2 mm sheets)
    for s in (-1, 1):
        for wy in (-34, 34):
            p = slab("Candy pane", (s * (W / 2 - T) - (1.0 if s > 0 else -1.0) * 0 - (2.0 if s > 0 else 0), wy - 16, Z0 + 42),
                     (2.0, 0, 0), (0, 32, 0), (0, 0, 42), candy_glass)
    for y in (-D / 2 + T, D / 2 - T - 2):
        slab("Candy pane", (-16, y, Z0 + 112), (32, 0, 0), (0, 2, 0), (0, 0, 32), candy_glass)
    # warm interior back-plate so the openings read as a lit room, not a void
    slab("Interior", (-W / 2 + T + 1, -D / 2 + T + 1, Z0), (W - 2 * T - 2, 0, 0), (0, 1.5, 0), (0, 0, 2), ginger)

    # door: gingerbread slab hinged ajar, piped plank lines, candy knob
    door = slab("Door", (0, 0, 0), (38, 0, 0), (0, 5, 0), (0, 0, 62), ginger)
    box_uv(door); xk.bevel(door, 0.8, 2)
    door.location = (-19, -D / 2 - 4.5, Z0); door.rotation_euler = (0, 0, math.radians(-38))
    bpy.context.view_layer.update()
    M = door.matrix_world
    for px in (10, 19, 28):
        xk.tube("Door plank icing", [tuple(M @ Vector((px, -0.4, z))) for z in (6, 30, 56)], 0.8, icing, res=4, bevel_res=2)
    xk.prim("uv_sphere", "Door knob", xk.mat("Red candy", (0.6, 0.015, 0.02), rough=0.2, coat=0.8),
            loc=tuple(M @ Vector((32, -2.5, 30))), radius=2.6, segments=16, ring_count=8)

    # ---------- roof slabs (50 deg pitch) with overhang
    a = math.atan2(PEAK - EAVE, W / 2)
    dvec = Vector((math.cos(a), 0, -math.sin(a)))
    nvec = Vector((math.sin(a), 0, math.cos(a)))
    over_eave, over_gable = 20.0, 14.0
    Ls = (W / 2) / math.cos(a) + over_eave
    Ly = D + 2 * over_gable
    ridge = Vector((0, -Ly / 2, Z0 + PEAK))
    roof_top_pts = {}
    for s in (-1, 1):
        dv = Vector((dvec.x * s, 0, dvec.z)); nv = Vector((nvec.x * s, 0, nvec.z))
        org = ridge if s > 0 else ridge
        r = slab("Roof", org, dv * Ls, (0, Ly, 0), nv * T, ginger)
        box_uv(r); xk.bevel(r, 0.8, 2)
        # snow icing over the roof, lifted from the slab top
        top0 = org + nv * T
        icing_sheet("Roof snow", top0 + dv * 1.0 - Vector((0, -2, 0)) * 0 + Vector((0, -2, 0)), dv * (Ls + 1.0),
                    (0, Ly + 4, 0), 28, 58, 2.6, 1.4, snow, thick=1.6) if s > 0 else \
            icing_sheet("Roof snow", top0 + dv * (Ls + 1.0) + Vector((0, -2, 0)), -dv * (Ls + 1.0),
                        (0, Ly + 4, 0), 28, 58, 2.6, 1.4, snow, thick=1.6)
        # icicles hanging from the eave edge
        eave_edge = org + dv * Ls
        n = 26
        for i in range(n):
            y = -Ly / 2 + 4 + (Ly - 8) * (i + RNG.uniform(-0.25, 0.25)) / (n - 1)
            Lc = T + RNG.uniform(4, 15) * (1.35 if i % 3 == 0 else 1.0)
            p = Vector((eave_edge.x + s * 0.9, y, eave_edge.z)) + nv * (T + 2.0)
            icicle("Icicle", tuple(p), Lc, RNG.uniform(1.8, 2.6), icing)
        roof_top_pts[s] = (org, dv, nv)
        # row of mini starlight mints pressed into the snow just above the eave
        for i in range(7):
            y = -Ly / 2 + 20 + (Ly - 40) * i / 6
            pc = org + dv * (Ls - 12) + nv * (T + 2.2) + Vector((0, y + Ly / 2, 0))
            pm = peppermint_disc("Roof mint", tuple(pc), r=7.5, h=4.0, rot=RNG.uniform(0, 6))
            pm.rotation_mode = 'ZYX'          # spin about own axis first, then tilt to the roof pitch
            pm.rotation_euler = (0, s * a, RNG.uniform(0, 6))

    # ridge: piped bead + gumdrops
    rz = Z0 + PEAK + T / math.cos(a) * 0.9
    bead_line("Ridge bead", [(0, -Ly / 2 + 3, rz), (0, Ly / 2 - 3, rz)], 3.4, icing, 4.5)
    cols = [(0.62, 0.02, 0.03), (0.06, 0.38, 0.08), (0.85, 0.55, 0.02), (0.75, 0.2, 0.02), (0.3, 0.05, 0.4)]
    for i in range(9):
        y = -Ly / 2 + 14 + (Ly - 28) * i / 8
        gumdrop("Gumdrop", (0, y, rz + 1.5), 6.0, cols[i % len(cols)], rot=RNG.uniform(0, 6))

    # chimney on the right slab
    cx, cw = 32.0, 22.0
    zr = Z0 + PEAK - (cx - cw / 2) * math.tan(a) + T
    ch = slab("Chimney", (cx - cw / 2, 18, zr - 25), (cw, 0, 0), (0, cw, 0), (0, 0, 52), ginger)
    box_uv(ch); xk.bevel(ch, 0.8, 2)
    ctop = zr - 25 + 52
    icing_sheet("Chimney snow", (cx - cw / 2 - 2, 16, ctop - 0.5), (cw + 4, 0, 0), (0, cw + 4, 0), 10, 10, 2.8, 1.0, snow, thick=1.5)
    for zz in (ctop - 14, ctop - 30):    # piped brick courses
        xk.tube("Chimney icing", [(cx - cw / 2 - 0.6, 17.4, zz), (cx + cw / 2 + 0.6, 17.4, zz)], 0.8, icing, res=2, bevel_res=2)

    # ---------- seams: shell-piped corners and base
    for sx in (-1, 1):
        for sy in (-1, 1):
            bead_line("Corner bead", [(sx * W / 2, sy * D / 2, Z0 + 2), (sx * W / 2, sy * D / 2, Z0 + EAVE - 1)], 2.8, icing, 4.2, squash=1.0)
    base = [(-W / 2 - 2.2, -D / 2 - 2.2, Z0 + 1.5), (W / 2 + 2.2, -D / 2 - 2.2, Z0 + 1.5), (W / 2 + 2.2, D / 2 + 2.2, Z0 + 1.5),
            (-W / 2 - 2.2, D / 2 + 2.2, Z0 + 1.5), (-W / 2 - 2.2, -D / 2 - 2.2, Z0 + 1.5)]
    bead_line("Base bead", base, 3.0, icing, 4.6)

    # piped frames around openings (front door arch, attic rounds, side windows)
    def ring_xz(cx_, cz_, r_, y_, a0=0, a1=2 * math.pi, n=24):
        return [(cx_ + r_ * math.cos(a0 + (a1 - a0) * i / n), y_, cz_ + r_ * math.sin(a0 + (a1 - a0) * i / n)) for i in range(n + 1)]
    yf = -D / 2 - 0.6
    door_frame = [(-22.5, yf, Z0 + 1)] + ring_xz(0, Z0 + 44, 22.5, yf, math.pi, 0, 20) + [(22.5, yf, Z0 + 1)]
    door_frame = [door_frame[0]] + list(reversed(ring_xz(0, Z0 + 44, 22.5, yf, 0, math.pi, 20))) + [door_frame[-1]]
    xk.tube("Door frame icing", door_frame, 1.3, icing, res=3, bevel_res=3)
    for y in (yf, D / 2 + 0.6):
        xk.tube("Attic window icing", ring_xz(0, Z0 + 128, 15, y)[:-1], 1.2, icing, res=3, closed=True, bevel_res=3)
        xk.tube("Attic mullion", [(-14, y, Z0 + 128), (14, y, Z0 + 128)], 0.8, icing, res=2, bevel_res=2)
        xk.tube("Attic mullion", [(0, y, Z0 + 114), (0, y, Z0 + 142)], 0.8, icing, res=2, bevel_res=2)
    for s in (-1, 1):
        xw = s * (W / 2 + 0.6)
        for wy in (-34, 34):
            fr = [(xw, wy - 16, Z0 + 43)] + [(xw, wy + 16 * math.cos(t), Z0 + 44 + 24 + 16 * math.sin(t))
                                            for t in np.linspace(math.pi, 0, 14)] + [(xw, wy + 16, Z0 + 43), (xw, wy - 16, Z0 + 43)]
            xk.tube("Window icing", fr, 1.2, icing, res=3, bevel_res=3)
            xk.tube("Window mullion", [(xw, wy, Z0 + 44), (xw, wy, Z0 + 81)], 0.8, icing, res=2, bevel_res=2)
            xk.tube("Window mullion", [(xw, wy - 14, Z0 + 62), (xw, wy + 14, Z0 + 62)], 0.8, icing, res=2, bevel_res=2)
            # window-sill gumdrops under each window
            for k in (-1, 0, 1):
                gumdrop("Sill gumdrop", (s * (W / 2 + 4), wy + k * 10, Z0 + 37), 3.6, cols[(k + 1 + (wy > 0)) % 5])

    # ---------- yard: base gumdrops, candy canes by the door, peppermint path
    for i, (x, y) in enumerate([(-W / 2 - 12, -D / 2 + 20), (-W / 2 - 12, 10), (-W / 2 - 12, D / 2 - 20),
                                (W / 2 + 12, -D / 2 + 20), (W / 2 + 12, 10), (W / 2 + 12, D / 2 - 20),
                                (-45, -D / 2 - 14), (45, -D / 2 - 14)]):
        gumdrop("Yard gumdrop", (x, y, BOARD_H + 2.5), 8.5, cols[i % 5], rot=RNG.uniform(0, 6))
    cc = load_cane_module()
    for s in (-1, 1):
        o, _ = cc.sweep("Door candy cane", cc.path_points(), cc.R, xk.image_mat("Cane stripes",
                        cc.stripe_texture(sum(math.dist(p, q) for p, q in zip(cc.path_points(), cc.path_points()[1:]))),
                        rough=0.18, coat=0.6))
        sc = 480.0           # cane module works in metres; this file in mm -> 67 mm tall cane
        o.scale = (sc * -s, sc, sc)
        o.rotation_euler = (math.pi / 2, 0, 0)
        o.location = (s * 30, -D / 2 - 9, BOARD_H + 1.0)
    for i in range(5):
        y = -D / 2 - 32 - i * 20
        x = 5 * math.sin(i * 1.3)
        if y < -BD / 2 + BY + 12: break
        peppermint_disc("Peppermint", (x, y, BOARD_H + 1.6), rot=RNG.uniform(0, 6))

    # ---------- convert mm -> m, centre on X/Y
    bpy.context.view_layer.update()
    S = Matrix.Scale(0.001, 4) @ Matrix.Translation((0, -BY, 0))
    for o in bpy.context.scene.objects:
        if o.parent is None:
            o.matrix_world = S @ o.matrix_world
