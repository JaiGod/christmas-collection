"""Swedish Dala horse (Dalahäst) — Nusnäs style, 13 cm red horse.
Construction: hand-carved from a pine block (flat parallel sides, chamfered knife edges, legs left as one solid
block per pair with an arched cut between front and rear legs), dipped in red, then the 'kurbits' harness and
saddle cloth painted freehand on both sides, finished with clear varnish."""
import math, bmesh
import numpy as np
import xk

META = dict(name="Dala Horse", category="Scandinavian Decor", real_size="13 cm tall x 13.5 cm long x 3.3 cm thick",
            description="Hand-carved pine Dalecarlian horse dipped in red and painted with the traditional kurbits "
                        "saddle cloth and harness, varnished.",
            reference="Nils Olsson / Grannas Olsson Nusnäs red Dala horse, 13 cm size (Skansen / Swedish Gift Store listings)")

# side silhouette in cm, horse facing +X  (counter-clockwise)
SIL = [(-4.6, 0), (-1.9, 0), (-1.9, 3.5), (-1.5, 4.25), (-0.6, 4.6), (0.5, 4.55), (1.4, 4.15), (1.75, 3.4), (1.8, 0),
       (4.3, 0), (4.15, 2.6), (4.25, 5.0), (4.6, 6.5), (5.4, 8.2), (6.5, 8.95), (7.5, 9.15), (7.95, 9.7),
       (7.85, 10.55), (7.0, 11.55), (6.0, 12.3), (5.55, 13.0), (5.25, 13.3), (4.95, 12.6), (4.1, 12.05),
       (3.3, 10.7), (2.5, 9.3), (1.1, 8.65), (-1.4, 8.45), (-3.4, 8.7), (-4.75, 8.4), (-5.45, 7.6),
       (-5.85, 6.7), (-5.75, 5.55), (-5.1, 5.35), (-4.85, 3.9)]
XMIN, XMAX, ZMAX = -6.0, 8.1, 13.4
S = 13.0 / 13.3 * 0.01   # cm -> m, top of ear = 13 cm
T = 3.3                   # thickness cm


def _paint(res=1024):
    """Kurbits harness painted in the side-projection texture space (u = x, v = z)."""
    W = XMAX - XMIN
    ys, xs = np.mgrid[0:res, 0:res].astype(np.float32)
    X = XMIN + (xs + 0.5) / res * W
    Z = (ys + 0.5) / res * ZMAX
    img = np.zeros((res, res, 4), np.float32); img[..., 3] = 1
    red = np.array([0.62, 0.035, 0.03]); img[..., :3] = red
    def put(mask, c):
        img[mask, :3] = c
    def seg_d(ax, az, bx, bz):
        dx, dz = bx - ax, bz - az
        t = np.clip(((X - ax) * dx + (Z - az) * dz) / (dx * dx + dz * dz), 0, 1)
        return np.hypot(X - (ax + t * dx), Z - (az + t * dz))
    def poly_d(pts):
        d = np.full(X.shape, 1e9, np.float32)
        for a, b in zip(pts, pts[1:]): d = np.minimum(d, seg_d(*a, *b))
        return d
    def ell(cx, cz, rx, rz, rot=0.0):
        c, s = math.cos(rot), math.sin(rot)
        u = ((X - cx) * c + (Z - cz) * s) / rx; v = (-(X - cx) * s + (Z - cz) * c) / rz
        return u * u + v * v
    white = (0.9, 0.86, 0.74); black = (0.02, 0.02, 0.02); yellow = (0.95, 0.66, 0.08)
    green = (0.08, 0.32, 0.12); blue = (0.06, 0.2, 0.55); dkred = (0.35, 0.01, 0.01)

    # --- saddle cloth (scalloped, outlined white, green field) ---
    cx, top = -0.55, 8.6
    sx = np.abs(X - cx)
    edge = 5.6 + 0.35 * np.cos((X - cx) * 2.4)          # scalloped lower edge
    cloth = (sx < 2.55) & (Z > edge) & (Z < top + 0.5)
    rim = (sx < 2.85) & (Z > edge - 0.3) & (Z < top + 0.5)
    put(rim, white); put(cloth, green)
    # kurbits flower in the middle of the cloth: big yellow/white tulip with blue leaves
    put(ell(cx - 1.15, 7.2, 0.95, 0.42, 0.55) < 1, blue)
    put(ell(cx + 1.15, 7.2, 0.95, 0.42, -0.55) < 1, blue)
    put(ell(cx - 1.15, 7.2, 0.75, 0.22, 0.55) < 1, white)
    put(ell(cx + 1.15, 7.2, 0.75, 0.22, -0.55) < 1, white)
    put(ell(cx, 7.1, 0.75, 1.05) < 1, yellow)
    put(ell(cx, 7.35, 0.42, 0.72) < 1, dkred)
    put(ell(cx, 7.55, 0.18, 0.4) < 1, white)
    for k in (-1, 1):
        put(ell(cx + k * 0.55, 8.05, 0.32, 0.18, k * 0.7) < 1, white)
    # small dots along cloth border
    for i in range(-5, 6):
        xx = cx + i * 0.45; zz = 5.6 + 0.35 * math.cos(i * 0.45 * 2.4) + 0.32
        put(ell(xx, zz, 0.11, 0.11) < 1, yellow)
    # --- breast strap (collar) and crupper strap: yellow band outlined black with white dots ---
    for pts in ([(4.55, 6.1), (3.4, 7.4), (2.6, 8.9)], [(-4.9, 8.0), (-4.3, 6.6), (-4.0, 5.4)]):
        d = poly_d(pts)
        put(d < 0.36, black); put(d < 0.26, yellow)
    # --- bridle: noseband, cheek strap, brow band, behind ears ---
    for pts in ([(7.75, 9.3), (7.25, 10.7)], [(7.3, 10.3), (5.5, 10.4)], [(5.4, 9.2), (5.5, 12.3)],
                [(5.5, 12.3), (6.8, 11.55)]):
        d = poly_d(pts)
        put(d < 0.3, black); put(d < 0.2, yellow)
    # rein from noseband to saddle
    d = poly_d([(7.2, 10.1), (5.2, 9.2), (3.4, 8.85), (1.9, 8.6)])
    put(d < 0.16, black); put(d < 0.08, white)
    # --- eye ---
    put(ell(6.15, 11.15, 0.62, 0.44, -0.4) < 1, black)
    put(ell(6.15, 11.15, 0.5, 0.33, -0.4) < 1, white)
    put(ell(6.25, 11.12, 0.22, 0.22) < 1, black)
    # nostril + mouth line
    put(ell(7.6, 10.1, 0.18, 0.1) < 1, black)
    put(seg_d(7.95, 9.62, 7.35, 9.5) < 0.06, black)
    # mane: black brushed strokes along the back of the neck
    for i in range(7):
        t = i / 6
        bx, bz = 4.85 - t * 2.3, 12.4 - t * 3.3
        put(seg_d(bx, bz, bx + 0.55, bz - 0.25) < 0.1, black)
    # hooves: dark band at leg bottoms
    put((Z < 0.55) & (((X > -4.7) & (X < -1.8)) | ((X > 1.7) & (X < 4.4))), black)
    # tail hair strokes
    for i in range(4):
        put(seg_d(-5.3 - i * 0.12, 7.4 - i * 0.1, -5.55 - i * 0.08, 5.8) < 0.06, black)
    # slight paint grain noise
    rng = np.random.default_rng(3)
    img[..., :3] *= (1 + rng.normal(0, 0.025, (res, res, 1))).astype(np.float32)
    return np.clip(img, 0, 1)


def build():
    bm = bmesh.new()
    vs = [bm.verts.new((x * S, -T * S / 2, z * S)) for x, z in SIL]
    f = bm.faces.new(vs)
    bmesh.ops.recalc_face_normals(bm, faces=[f])
    if f.normal.y > 0: f.normal_flip()
    ext = bmesh.ops.extrude_face_region(bm, geom=[f])
    nv = [e for e in ext["geom"] if isinstance(e, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, verts=nv, vec=(0, T * S, 0))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    # UV: side projection for the flat painted faces, edge faces sample plain red
    uv = bm.loops.layers.uv.new("UVMap")
    W = (XMAX - XMIN) * S
    for fc in bm.faces:
        side = abs(fc.normal.y) > 0.7
        for lp in fc.loops:
            x, z = lp.vert.co.x, lp.vert.co.z
            lp[uv].uv = ((x - XMIN * S) / W, z / (ZMAX * S)) if side else (0.995, 0.6)
    m = xk.image_mat("Dala paint", _paint(), rough=0.32, coat=0.35)
    o = xk.from_bmesh("DalaHorse", bm, m, smooth=False)
    # knife-chamfered carving edges
    md = o.modifiers.new("Bevel", 'BEVEL'); md.width = 0.0028; md.segments = 3
    md.limit_method = 'ANGLE'; md.angle_limit = math.radians(30)
    xk.apply_mods(o)
    me = o.data
    for p in me.polygons: p.use_smooth = abs(p.normal.y) < 0.98
    o.location.x = -((XMIN + XMAX) / 2 - 0.15) * S
