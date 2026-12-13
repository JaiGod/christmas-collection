"""Cast-iron reindeer mantel stocking holder: heavy stepped plinth (felt pads under), flat sand-cast stag
silhouette with antlers, and a forward-projecting J hook with ball tip that overhangs the mantel edge.
Reference: Dibor / Birch Lane cast-iron reindeer stocking holders (~17 cm tall, ~13 x 7.5 cm base, ~1.3 kg)."""
import math, bmesh
import xk

META = dict(name="Cast Iron Reindeer Stocking Holder", category="Stockings & Mantel",
            real_size="approx. 18 cm tall x 13.5 cm wide x 11.5 cm deep (incl. hook), ~1.3 kg",
            description="Weighted cast-iron mantel stocking holder: stepped plinth on felt pads, standing reindeer silhouette with branching antlers, and a J hook projecting forward past the mantel edge.",
            reference="Typical cast-iron reindeer/stag mantel stocking holders (Dibor, Birch Lane, Kohl's 2-pack): 15-18 cm tall, 1-1.5 kg, flat 1-1.5 cm thick figure on a heavy base with front hook")

# reindeer outline in cm (x forward, z up), feet at z=0
DEER = [(0.9, 0), (1.8, 0), (1.85, 0.7), (1.7, 1.4), (1.95, 2.8), (2.3, 4.0), (2.9, 4.9),
        (3.6, 5.2), (4.8, 5.3), (6.0, 5.25), (6.7, 5.0),
        (7.0, 4.4), (7.1, 3.2), (6.95, 1.4), (7.05, 0.7), (7.0, 0), (7.9, 0),
        (7.95, 0.7), (7.85, 1.5), (7.95, 3.2), (8.1, 4.4), (8.5, 5.6),
        (8.9, 6.6), (9.2, 7.6), (9.5, 8.6), (9.85, 9.6), (10.4, 10.4),
        (11.0, 10.65), (11.7, 10.75), (12.2, 10.95), (12.35, 11.3), (12.15, 11.65), (11.6, 11.95), (11.0, 12.35), (10.7, 12.75),
        # antler: brow tine, beam, bez tine, top tines, back tine
        (10.8, 13.4), (11.6, 13.8), (12.1, 13.9), (12.15, 14.25), (11.5, 14.25), (10.95, 14.1), (11.0, 14.9), (11.6, 15.9),
        (12.2, 16.4), (12.1, 16.75), (11.4, 16.3), (10.75, 15.6), (10.5, 16.6), (10.6, 17.6), (10.25, 17.7), (10.05, 16.6),
        (9.9, 15.6), (9.5, 16.4), (9.15, 16.3), (9.55, 15.1), (9.6, 14.2), (9.2, 14.7), (8.8, 14.55), (9.25, 13.6), (9.7, 13.0),
        # ear
        (9.4, 12.95), (8.5, 12.95), (8.2, 12.75), (9.0, 12.3),
        (8.75, 11.4), (8.4, 10.6), (7.7, 10.05), (6.5, 9.95), (4.8, 10.0), (3.0, 9.95), (1.8, 9.85),
        (1.1, 9.75), (0.6, 10.1), (0.35, 9.75), (0.5, 9.3),
        (0.4, 8.5), (0.5, 7.2), (0.8, 6.0), (1.15, 5.0), (1.1, 3.4), (0.75, 2.6), (0.95, 1.4), (0.85, 0.7)]
SC = 0.009  # cm -> m with casting scale

def box(name, sx, sy, sz, loc, m, bev=0.002, seg=3):
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts: v.co.x *= sx; v.co.y *= sy; v.co.z *= sz
    o = xk.from_bmesh(name, bm, m, smooth=False); o.location = loc
    xk.bevel(o, bev, seg, angle=40)
    o.modifiers.new("WN", 'WEIGHTED_NORMAL')
    return o

def build():
    iron = xk.mat("Cast iron", (0.028, 0.025, 0.023), rough=0.7, metal=0.65)
    felt = xk.mat("Felt pad", (0.05, 0.12, 0.07), rough=1.0, sheen=0.8)
    FELT = 0.0018
    # felt pads
    for sx in (-1, 1):
        for sy in (-1, 1):
            xk.prim("cylinder", "Felt pad", felt, loc=(sx * 0.055, sy * 0.028, FELT / 2), radius=0.007, depth=FELT, vertices=24)
    # stepped plinth (the weight)
    z = FELT
    box("Plinth", 0.135, 0.075, 0.014, (0, 0, z + 0.007), iron, bev=0.003)
    box("Plinth top step", 0.118, 0.060, 0.007, (0, 0.002, z + 0.014 + 0.0035), iron, bev=0.0022)
    zt = z + 0.021
    # reindeer silhouette, 13 mm thick casting
    T = 0.013
    bm = bmesh.new()
    xs = [p[0] for p in DEER]; cx = (min(xs) + max(xs)) / 2
    vs = [bm.verts.new(((x - cx) * SC, -T / 2, zt + zz * SC)) for x, zz in DEER]
    f = bm.faces.new(vs)
    r = bmesh.ops.extrude_face_region(bm, geom=[f])
    for v in [e for e in r["geom"] if isinstance(e, bmesh.types.BMVert)]: v.co.y += T
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh.ops.triangulate(bm, faces=[fc for fc in bm.faces if len(fc.verts) > 4])
    deer = xk.from_bmesh("Reindeer", bm, iron, smooth=False)
    deer.location.y = 0.004
    md = deer.modifiers.new("Bevel", 'BEVEL'); md.width = 0.0016; md.segments = 2; md.limit_method = 'ANGLE'; md.angle_limit = math.radians(50)
    deer.modifiers.new("WN", 'WEIGHTED_NORMAL')
    # cast relief details: eye boss, collar ring with bell on both faces
    for sy in (-1, 1):
        y = 0.004 + sy * T / 2
        xk.prim("uv_sphere", "Eye", iron, loc=((11.25 - cx) * SC, y, zt + 11.75 * SC), radius=0.0024, segments=16, ring_count=8, scale=(1, 0.45, 1))
        xk.tube("Collar", [((8.75 - cx) * SC, y, zt + 11.0 * SC), ((9.4 - cx) * SC, y + sy * 0.0007, zt + 10.3 * SC), ((10.05 - cx) * SC, y, zt + 9.8 * SC)], 0.0013, iron, res=6, bevel_res=2)
        xk.prim("uv_sphere", "Bell", iron, loc=((9.55 - cx) * SC, y + sy * 0.0012, zt + 9.9 * SC), radius=0.0042, segments=16, ring_count=8, scale=(1, 0.5, 1))
    # J hook: cast into the plinth front, projects past the mantel edge and turns up
    hz = z + 0.008
    pts = [(0, -0.030, hz), (0, -0.045, hz - 0.0005), (0, -0.062, hz + 0.001), (0, -0.074, hz + 0.008), (0, -0.077, hz + 0.02), (0, -0.0725, hz + 0.031)]
    xk.tube("Hook", pts, 0.0045, iron, res=10, bevel_res=4)
    xk.prim("uv_sphere", "Hook ball tip", iron, loc=(0, -0.0718, hz + 0.0335), radius=0.0062, segments=24, ring_count=12)
    # boss where hook leaves the plinth
    xk.prim("cylinder", "Hook boss", iron, loc=(0, -0.0385, hz), rot=(math.pi / 2, 0, 0), radius=0.0068, depth=0.004, vertices=24)
