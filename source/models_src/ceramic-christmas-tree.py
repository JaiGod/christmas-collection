"""Vintage 1970s hobby-ceramic light-up Christmas tree (Atlantic Mold / Holland Mold style).
Slip-cast hollow tree with seven drooping, scalloped branch tiers and moulded needle texture,
green glaze dry-brushed white on the tips, ~60 little twist-in plastic 'peg' bulbs pushed through
holes, a plastic star bulb on top, sitting on a separate round base that holds the lamp socket."""
import math, bpy
import numpy as np
import xk

META = dict(name="Vintage Ceramic Christmas Tree", category="Trees & Greenery",
            real_size="41 cm tall overall incl. star (33 cm tree on a 19.5 cm wide, 5 cm tall base)",
            description="1970s glazed slip-cast ceramic tree with drooping needle-textured tiers, white dry-brushed tips, "
                        "multicolour plastic twist bulbs, a plastic star topper and a lamp base with cord.",
            reference="Atlantic Mold / Holland Mold medium hobby-ceramic light-up trees (c. 1970-79), ~15 in overall")


def _mesh(name, verts, faces, m=None, cols=None, smooth=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    me.update()
    if cols is not None:
        ca = me.color_attributes.new("Color", 'FLOAT_COLOR', 'POINT')
        ca.data.foreach_set("color", np.ascontiguousarray(cols, dtype=np.float32).ravel())
    o = xk.link(bpy.data.objects.new(name, me))
    if smooth:
        for p in me.polygons: p.use_smooth = True
    if m: xk.assign(o, m)
    return o


def _grid_faces(rings, segs):
    f = []
    for j in range(rings - 1):
        for i in range(segs):
            a = j * segs + i; b = j * segs + (i + 1) % segs
            f.append((a, b, b + segs, a + segs))
    return f


def _vcol_mat(name, rough=0.2, coat=0.6):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; b = nt.nodes.get("Principled BSDF")
    a = nt.nodes.new("ShaderNodeVertexColor"); a.layer_name = "Color"
    nt.links.new(a.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = rough
    b.inputs["Coat Weight"].default_value = coat
    return m


def _resample(pts, n):
    pts = np.array(pts, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    t = np.linspace(0, d[-1], n)
    return np.c_[np.interp(t, d, pts[:, 0]), np.interp(t, d, pts[:, 1])]


def build():
    SEG = 256
    Z0 = 0.040                      # tree seat height inside the base recess
    H = 0.330
    NT = 7
    # tier heights shrink slightly towards the top
    hw = np.array([1.18, 1.12, 1.06, 1.0, 0.94, 0.88, 0.82])
    hts = hw / hw.sum() * (H - 0.012)
    tops = Z0 + 0.012 + np.cumsum(hts)   # top z of tier k (k=0 bottom)
    bots = tops - hts
    r_out = np.linspace(0.094, 0.030, NT)
    r_in = r_out * 0.50
    lobes = [20, 18, 15, 13, 11, 9, 7]

    green = np.array([0.010, 0.075, 0.022]); dark = np.array([0.004, 0.030, 0.010]); white = np.array([0.82, 0.84, 0.80])
    th = np.linspace(0, 2 * math.pi, SEG, endpoint=False)

    all_rings = []; all_cols = []; bulb_sites = []
    for k in range(NT - 1, -1, -1):          # build top tier first, going down
        zt, zb, ro, ri, h = tops[k], bots[k], r_out[k], r_in[k], hts[k]
        droop = 0.22 * h
        nxt_ri = r_in[k - 1] if k > 0 else 0.088
        top_r = ri if k < NT - 1 else 0.0035
        top_z = zt if k < NT - 1 else zt + 0.004
        # profile: upper surface (convex, slightly concave near trunk) -> rounded rim -> underside back in
        ctrl = [(top_r, top_z)]
        for s in np.linspace(0.08, 1, 10):
            ctrl.append((top_r + (ro - top_r) * s ** 0.85, top_z - (zt - (zb - droop)) * s ** 1.25 * 0.97))
        rim_z = zb - droop
        ctrl += [(ro + 0.0015, rim_z + 0.002), (ro + 0.0008, rim_z - 0.0035), (ro - 0.004, rim_z - 0.005),
                 (ro * 0.8, rim_z - 0.002), (nxt_ri + 0.25 * (ro * 0.8 - nxt_ri), zb - 0.002 * (k > 0))]
        if k > 0:
            ctrl.append((nxt_ri, zb))
        else:
            ctrl.append((nxt_ri, Z0))
        n = 30 if k > 0 else 32
        prof = _resample(ctrl, n)
        if k < NT - 1: prof = prof[1:]       # first ring already emitted by tier above
        rimi = int(np.argmax(prof[:, 0]))
        nl = lobes[k]; ph = (math.pi / nl) * (k % 2)
        c = 0.5 + 0.5 * np.cos(nl * (th - ph))
        lobe = c ** 1.6
        for j, (r, z) in enumerate(prof):
            f = np.clip((r - ri * 0.9) / (ro - ri * 0.9), 0, 1) ** 1.2
            upper = j <= rimi + 2
            rr = r * (1 - 0.17 * f * (1 - lobe))
            zz = z - 0.10 * h * f * lobe * (1 if upper else 0.6) + 0.05 * h * f * (1 - lobe)
            # moulded needle texture: fine ridges running down each branch
            rr = rr + 0.00055 * f * np.sin(th * 64 + j * 0.9) * (0.4 + 0.6 * lobe)
            ring = np.c_[rr * np.cos(th), rr * np.sin(th), zz]
            all_rings.append(ring)
            # glaze colour: green, darker in recesses, dry-brushed white on upper tips
            fl = np.clip((f - 0.72) / 0.28, 0, 1) * lobe ** 3 * (1.0 if upper else 0.25)
            fl = np.clip(fl * 1.1 * (0.6 + 0.4 * np.sin(th * 64 + j * 0.9) ** 2), 0, 1)
            base = dark + (green - dark) * (0.35 + 0.65 * f * (0.5 + 0.5 * lobe))[:, None]
            col = base * (1 - fl[:, None]) + white * fl[:, None]
            all_cols.append(np.c_[col, np.ones(SEG)])
            # bulb sites on upper surface, ~75% out along each lobe
        jsite = int(np.argmin(np.abs(prof[:rimi, 0] - (ri + 0.72 * (ro - ri)))))
        step = 2 if k <= 3 else 1
        for i in range(0, nl, step):
            a = ph + 2 * math.pi * (i + 0.5 * (k % 2 == 0 and step == 2 and False)) / nl
            r, z = prof[jsite]
            f = np.clip((r - ri * 0.9) / (ro - ri * 0.9), 0, 1) ** 1.2
            zz = z - 0.10 * h * f
            bulb_sites.append((r * math.cos(a), r * math.sin(a), zz, a))
    V = np.concatenate(all_rings); C = np.concatenate(all_cols)
    rings = len(all_rings)
    faces = _grid_faces(rings, SEG)
    # close bottom with a ring-cap (hollow casting is open, but closed reads cleaner and is hidden in the base)
    faces.append(tuple(range((rings - 1) * SEG + SEG - 1, (rings - 1) * SEG - 1, -1)))
    glaze = _vcol_mat("Tree glaze", rough=0.18, coat=0.7)
    tree = _mesh("Tree_body", V, faces, glaze, C)

    # ---------------- plastic twist bulbs
    cols = [(0.9, 0.05, 0.03), (0.05, 0.7, 0.1), (1.0, 0.65, 0.05), (0.05, 0.25, 1.0), (1.0, 0.3, 0.02),
            (0.95, 0.95, 0.85), (0.85, 0.1, 0.6)]
    bmats = [xk.mat(f"Bulb {i}", c, rough=0.25, trans=0.6, emit=c, emit_strength=6.0, ior=1.49) for i, c in enumerate(cols)]
    collar_m = xk.mat("Bulb collar", (0.9, 0.9, 0.85), rough=0.35, trans=0.3)
    # bulb: short collar seated in hole + faceted teardrop (local +Z = out of hole)
    bp = [(0, 0)]
    for t in np.linspace(0.05, 1, 9):
        a = t * math.pi
        bp.append((0.0038 * math.sin(a) ** 0.8 * (1.05 - 0.35 * t), 0.0012 + 0.0125 * t))
    bp[-1] = (0, 0.0137)
    bulb_meshes = []
    for i, m in enumerate(bmats):
        b = xk.lathe(f"_bulb{i}", [(0.0022, 0.0)] + bp[1:], m, segments=12)
        bulb_meshes.append(b)
    collar = xk.lathe("_collar", [(0.0038, -0.003), (0.0038, 0.0005), (0.0030, 0.0014), (0.0024, 0.0014), (0, 0.0014)], collar_m, segments=12)
    rng = np.random.default_rng(7)
    for n, (x, y, z, a) in enumerate(bulb_sites):
        src = bulb_meshes[n % len(bulb_meshes)]
        tilt = math.radians(58 + rng.uniform(-6, 6))
        rot = (0, tilt, a)
        from mathutils import Euler, Vector
        e = Euler(rot, 'XYZ')
        o = xk.dup(src, loc=(x, y, z), rot=rot)
        xk.dup(collar, loc=(x, y, z), rot=rot)
    for b in bulb_meshes + [collar]:
        b.location = (0, 0, -5)
        bpy.data.objects.remove(b)

    # ---------------- star bulb on top (flat 5-point star with thickness, on a peg)
    star_m = xk.mat("Star bulb", (1.0, 0.85, 0.2), rough=0.25, trans=0.5, emit=(1.0, 0.8, 0.3), emit_strength=4.0, ior=1.49)
    ztop = tops[-1] + 0.004
    R1, R2, T = 0.019, 0.0085, 0.0055
    pts = []
    for i in range(10):
        a = math.pi / 2 + i * math.pi / 5
        r = R1 if i % 2 == 0 else R2
        pts.append((r * math.cos(a), r * math.sin(a)))
    verts = [(0, -T / 2, 0), (0, T / 2, 0)]   # centre front/back raised -> faceted star
    verts[0] = (0, -T, 0); verts[1] = (0, T, 0)
    for (px, pz) in pts: verts.append((px, -T / 2 * 0.35, pz))
    for (px, pz) in pts: verts.append((px, T / 2 * 0.35, pz))
    faces = []
    for i in range(10):
        j = (i + 1) % 10
        faces.append((0, 2 + j, 2 + i)); faces.append((1, 12 + i, 12 + j))
        faces.append((2 + i, 2 + j, 12 + j, 12 + i))
    sv = [(x, y, z + ztop + 0.0215) for (x, y, z) in verts]
    star = _mesh("Star_bulb", sv, faces, star_m, smooth=False)
    xk.prim("cylinder", "Star_peg", collar_m, loc=(0, 0, ztop + 0.002), radius=0.0032, depth=0.009, vertices=16)

    # ---------------- base: round lamp base, foot ring, beaded band, recess lip
    base_m = xk.mat("Base glaze", (0.006, 0.045, 0.014), rough=0.2, coat=0.6)
    gold = xk.mat("Gold lustre rim", (0.80, 0.62, 0.28), rough=0.25, metal=1.0)
    bprof = [(0, 0.0), (0.088, 0.0), (0.091, 0.002), (0.094, 0.006), (0.094, 0.010), (0.091, 0.012),
             (0.097, 0.020), (0.099, 0.030), (0.098, 0.038), (0.095, 0.044), (0.096, 0.0475), (0.095, 0.050),
             (0.091, 0.050), (0.090, Z0 + 0.002), (0.0, Z0 + 0.002)]
    base = xk.lathe("Base", bprof, base_m, segments=128)
    xk.lathe("Base_rim", [(0.0962, 0.0450), (0.0972, 0.0475), (0.0962, 0.0505), (0.0905, 0.0505), (0.0905, 0.0450)], gold, segments=128)
    # felt pad under the base
    felt = xk.mat("Felt pad", (0.1, 0.08, 0.06), rough=1.0, sheen=0.5)
    xk.prim("cylinder", "Felt", felt, loc=(0, 0, -0.0007), radius=0.086, depth=0.0014, vertices=64)
    # moulded holly-leaf bumps around the base band
    for i in range(24):
        a = 2 * math.pi * i / 24
        xk.prim("uv_sphere", f"Base_bead{i}", base_m, loc=(0.0985 * math.cos(a), 0.0985 * math.sin(a), 0.026),
                scale=(1, 1, 1.6), radius=0.0042, segments=12, ring_count=8)
    # cord: strain-relief grommet at back, short cord lying on the table
    cord_m = xk.mat("Cord PVC", (0.72, 0.70, 0.64), rough=0.45)
    xk.prim("cylinder", "Grommet", cord_m, loc=(0, 0.097, 0.011), rot=(math.pi / 2, 0, 0), radius=0.0045, depth=0.008, vertices=16)
    xk.tube("Cord", [(0, 0.1, 0.011), (0.004, 0.115, 0.004), (0.02, 0.135, 0.0028), (0.055, 0.15, 0.0028),
                     (0.09, 0.145, 0.0028)], 0.0028, cord_m, res=8, bevel_res=2)
