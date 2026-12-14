"""Mexican posada piñata — 'estrella de siete picos'.
Construction: a fired clay olla (pot) as the core, seven cardboard/paper cones glued around it, the whole surface
covered in rows of fringed tissue paper (papel de china) in bright bands, long tissue streamers hanging from every
point, and a twisted cord loop on top for hanging over the street during Las Posadas."""
import math, bmesh
import numpy as np
from mathutils import Vector, Matrix
import xk

META = dict(name="Seven-Point Star Piñata", category="Mexican Christmas", real_size="about 1 m across the points, 1.17 m tall including streamers and hanging cord",
            description="Traditional posada star piñata: clay-pot core with seven cardboard cones, covered in fringed "
                        "tissue-paper bands with long streamers at each point and a hanging cord.",
            reference="Traditional Mexican 'piñata de 7 picos' (clay olla core ~30 cm, cones ~35 cm) used at Las Posadas")

RNG = np.random.default_rng(11)
COLS = {
    "pink": (0.8, 0.01, 0.22), "orange": (0.9, 0.18, 0.0), "yellow": (0.9, 0.6, 0.0),
    "turq": (0.0, 0.38, 0.45), "purple": (0.22, 0.02, 0.45), "green": (0.03, 0.42, 0.06), "red": (0.75, 0.02, 0.03),
    "silver": (0.75, 0.75, 0.78),
}


class Sheets:
    """Accumulates thin tissue-paper strips per colour; each becomes one solidified mesh."""
    def __init__(self): self.bms = {}
    def strip(self, col, pts_l, pts_r):
        bm = self.bms.setdefault(col, bmesh.new())
        L = [bm.verts.new(p) for p in pts_l]; R = [bm.verts.new(p) for p in pts_r]
        for i in range(len(L) - 1):
            bm.faces.new((L[i], R[i], R[i + 1], L[i + 1]))
    def emit(self):
        for col, bm in self.bms.items():
            m = xk.mat("Tissue " + col, COLS[col], rough=0.55 if col != "silver" else 0.25,
                       metal=0.0 if col != "silver" else 0.9)
            o = xk.from_bmesh("Tissue_" + col, bm, m)
            md = o.modifiers.new("Solid", 'SOLIDIFY'); md.thickness = 0.0003; md.offset = 1.0


def build():
    S = Sheets()
    R0 = 0.15            # covered clay pot radius
    L = 0.38             # cone length from pot surface
    RB = 0.075           # cone base radius
    C = Vector((0, 0, 0))
    # pot core (under the tissue) and cones
    xk.prim("uv_sphere", "ClayPotCore", xk.mat("Tissue base pink", COLS["pink"], rough=0.6), radius=R0 - 0.003,
            segments=48, ring_count=24)
    dirs = [Vector((0, 0, -1))]
    for i in range(6):
        a = 2 * math.pi * i / 6 + math.pi / 6
        el = math.radians(18 if i % 2 == 0 else -6)
        dirs.append(Vector((math.cos(a) * math.cos(el), math.sin(a) * math.cos(el), math.sin(el))))
    cone_cols = [("yellow", "orange", "pink", "turq"), ("purple", "pink", "yellow", "green"),
                 ("orange", "yellow", "turq", "pink"), ("green", "yellow", "red", "purple"),
                 ("turq", "purple", "orange", "yellow"), ("red", "yellow", "green", "pink"),
                 ("pink", "turq", "yellow", "orange")]
    tips = []
    for ci, d in enumerate(dirs):
        mtx = d.to_track_quat('Z', 'Y').to_matrix().to_4x4()
        base = C + d * (R0 - 0.035)
        Mw = Matrix.Translation(base) @ mtx
        cols = cone_cols[ci]
        # cone body: cardboard covered by the first colour
        cone = xk.lathe("Cone", [(RB, 0), (RB * 0.5, L * 0.5), (0.004, L - 0.004), (0, L)],
                        xk.mat("Tissue base " + cols[0], COLS[cols[0]], rough=0.6), segments=40)
        cone.matrix_world = Mw
        tips.append(Mw @ Vector((0, 0, L)))
        # fringe rows: each row of strips is glued along its top edge (towards the pot) and hangs toward the tip
        nrow = 9
        for r in range(nrow):
            z0 = 0.03 + r * (L - 0.07) / nrow
            z1 = z0 + (L - 0.07) / nrow * 1.25
            col = cols[min(3, r * 4 // nrow)]
            rz = lambda z: RB * (1 - z / L) + 0.0012
            n = max(14, int(2 * math.pi * rz(z0) / 0.009))
            for i in range(n):
                a0 = 2 * math.pi * (i + 0.08) / n + r * 0.17
                a1 = 2 * math.pi * (i + 0.86) / n + r * 0.17
                lift = RNG.uniform(0.002, 0.006); tw = RNG.uniform(-0.04, 0.04)
                pl, pr = [], []
                for k in range(4):
                    t = k / 3; z = z0 + (z1 - z0) * t
                    rr = rz(z) + 0.0006 * r % 3 * 0.0001 + lift * t * t + 0.0005 * (r % 2)
                    for (a, lst) in ((a0 + tw * t, pl), (a1 + tw * t, pr)):
                        lst.append(Mw @ Vector((rr * math.cos(a), rr * math.sin(a), z)))
                S.strip(col, pl, pr)
        # silver foil collar where the cone meets the pot
        n = 40
        for i in range(n):
            a0 = 2 * math.pi * i / n; a1 = a0 + 2 * math.pi / n * 0.8
            pl = [Mw @ Vector(((RB + 0.004 + 0.012 * t) * math.cos(a0), (RB + 0.004 + 0.012 * t) * math.sin(a0), 0.035 - 0.03 * t)) for t in (0, 0.5, 1)]
            pr = [Mw @ Vector(((RB + 0.004 + 0.012 * t) * math.cos(a1), (RB + 0.004 + 0.012 * t) * math.sin(a1), 0.035 - 0.03 * t)) for t in (0, 0.5, 1)]
            S.strip("silver", pl, pr)
    # fringe rows over the pot: latitude rows hanging downward, skipping where cones sit
    rows = 14
    for r in range(rows):
        ph0 = math.radians(8 + r * 160 / rows); ph1 = ph0 + math.radians(160 / rows * 1.35)
        col = ("pink", "yellow", "turq", "orange", "purple", "green", "red")[r % 7]
        n = max(10, int(2 * math.pi * R0 * math.sin(ph0 + 0.1) / 0.011))
        for i in range(n):
            a0 = 2 * math.pi * (i + 0.08) / n + r * 0.3; a1 = 2 * math.pi * (i + 0.86) / n + r * 0.3
            mid = Vector((math.sin(ph0 + 0.05) * math.cos(a0), math.sin(ph0 + 0.05) * math.sin(a0), math.cos(ph0 + 0.05)))
            if any(mid.dot(d) > math.cos(math.radians(24)) for d in dirs): continue
            lift = RNG.uniform(0.002, 0.008)
            pl, pr = [], []
            for k in range(4):
                t = k / 3; ph = ph0 + (ph1 - ph0) * t; rr = R0 + 0.0008 * (r % 2) + lift * t * t
                for a, lst in ((a0, pl), (a1, pr)):
                    lst.append(Vector((rr * math.sin(ph) * math.cos(a), rr * math.sin(ph) * math.sin(a), rr * math.cos(ph))))
            S.strip(col, pl, pr)
    # streamers: 6 tissue strips hanging from each tip, falling under gravity
    for ti, tip in enumerate(tips):
        for j in range(6):
            col = ("pink", "yellow", "turq", "orange", "purple", "green")[(j + ti) % 6]
            ln = RNG.uniform(0.28, 0.4) if ti else RNG.uniform(0.3, 0.42)
            a = 2 * math.pi * j / 6 + RNG.uniform(-0.3, 0.3)
            spread = Vector((math.cos(a), math.sin(a), 0)) * 0.025
            pts = []
            for k in range(14):
                t = k / 13
                p = tip + spread * math.sqrt(t) * 2 + Vector((0, 0, -ln * t)) + Vector((math.sin(t * 6 + j) * 0.008, 0, 0))
                pts.append(p)
            w = 0.018; tw = RNG.uniform(0, math.pi)
            pl, pr = [], []
            for k, p in enumerate(pts):
                ang = tw + k * 0.25
                side = Vector((math.cos(ang), math.sin(ang), 0)) * (w / 2)
                pl.append(p - side); pr.append(p + side)
            S.strip(col, pl, pr)
        # small knot of tissue gathering the streamers at the tip
        xk.prim("uv_sphere", "TipKnot", xk.mat("Tissue base yellow", COLS["yellow"], rough=0.6), loc=tuple(tip),
                radius=0.009, segments=12, ring_count=8)
    S.emit()
    # hanging cord: twisted jute loop tied through the top of the pot
    jute = xk.mat("Jute cord", (0.5, 0.36, 0.2), rough=0.85)
    top = R0 + 0.004
    xk.tube("CordLoop", [(-0.02, 0, top - 0.005), (-0.03, 0, top + 0.05), (0, 0, top + 0.12), (0.03, 0, top + 0.05),
                         (0.02, 0, top - 0.005)], 0.003, jute)
    # rest lowest point on the floor
    import bpy
    dg = bpy.context.evaluated_depsgraph_get()
    zs = []
    for o in bpy.context.scene.objects:
        if o.type == 'MESH':
            zs += [(o.matrix_world @ Vector(b)).z for b in o.bound_box]
    for o in bpy.context.scene.objects:
        if o.parent is None: o.location.z -= min(zs) - 0.0003
