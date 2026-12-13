"""Gold metal five-point star tree topper with spiral wire mount.
Reference: classic stamped-metal 3D faceted star topper (~23 cm star) — two pressed halves
crimped together along a rolled seam, short collar, tapered coil spring that screws onto the leader branch."""
import math, bmesh
import xk

META = dict(name="Gold Star Tree Topper", category="Tree Toppers",
            real_size="star 23 cm across, 26 cm tall overall incl. 9 cm coil mount",
            description="Faceted five-point star of two pressed brass-tone halves joined by a crimped seam, "
                        "on a collar and tapered spiral spring that twists onto the tree's top shoot.",
            reference="Typical 9-inch gold metal 3D star toppers with spiral coil base (Kurt Adler / Alpine style)")

R_OUT, R_IN, DEPTH = 0.115, 0.047, 0.026   # tip radius, valley radius, half-thickness at centre ridge


def star_pts(cz, r_out=R_OUT, r_in=R_IN):
    pts = []
    for i in range(10):
        a = math.pi / 2 + i * math.pi / 5
        r = r_out if i % 2 == 0 else r_in
        pts.append((r * math.cos(a), r * math.sin(a) + cz))
    return pts


def build():
    gold = xk.mat("Gold metal", (0.88, 0.66, 0.28), rough=0.22, metal=1.0)
    gold_dark = xk.mat("Gold seam", (0.75, 0.53, 0.2), rough=0.35, metal=1.0)
    wire = xk.mat("Coil wire", (0.85, 0.64, 0.27), rough=0.3, metal=1.0)

    cz = 0.09 + 0.016 + R_IN   # star centre height: coil + collar + bottom valley
    outline = star_pts(cz)

    # Two pressed halves: each a 10-ridge pyramid (ridge -> tip, valley between), flat-shaded facets.
    bm = bmesh.new()
    rim_f = [bm.verts.new((x, -0.0015, z)) for x, z in outline]
    rim_b = [bm.verts.new((x, 0.0015, z)) for x, z in outline]
    cf = bm.verts.new((0, -DEPTH, cz)); cb = bm.verts.new((0, DEPTH, cz))
    for i in range(10):
        j = (i + 1) % 10
        bm.faces.new((cf, rim_f[j], rim_f[i]))
        bm.faces.new((cb, rim_b[i], rim_b[j]))
        bm.faces.new((rim_f[i], rim_f[j], rim_b[j], rim_b[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    star = xk.from_bmesh("Star", bm, gold, smooth=False)
    xk.bevel(star, 0.0006, 2, 25)

    # Crimped seam flange where the two halves meet (rolled edge, slightly proud of outline)
    cu = xk.bpy.data.curves.new("SeamC", 'CURVE'); cu.dimensions = '3D'
    cu.bevel_depth = 0.0016; cu.bevel_resolution = 2; cu.use_fill_caps = True
    sp = cu.splines.new('POLY'); sp.points.add(len(outline) - 1)
    for p, (x, z) in zip(sp.points, outline):
        p.co = (x, 0, z, 1)
    sp.use_cyclic_u = True
    so = xk.link(xk.bpy.data.objects.new("Seam", cu)); so.data.materials.append(gold_dark)
    xk.to_mesh(so)

    # Collar: short pressed tube soldered under the bottom valley, flared lip into the star
    zc_top = cz - R_IN + 0.004
    xk.lathe("Collar", [(0.0, 0.09), (0.0085, 0.09), (0.0095, 0.092), (0.0095, 0.104),
                         (0.0085, 0.106), (0.0085, zc_top - 0.006), (0.011, zc_top), (0.0, zc_top)],
             gold, segments=40)

    # Tapered spiral spring: narrow at top, wider at the bottom so it twists down over the top shoot
    pts = []
    turns, n = 7.5, 260
    for i in range(n + 1):
        t = i / n
        a = t * turns * 2 * math.pi
        r = 0.009 + (1 - t) * 0.014   # 23 mm radius at bottom -> 9 mm at top
        z = 0.002 + t * 0.088
        pts.append((r * math.cos(a), r * math.sin(a), z))
    cu = xk.bpy.data.curves.new("CoilC", 'CURVE'); cu.dimensions = '3D'
    cu.bevel_depth = 0.0013; cu.bevel_resolution = 3; cu.use_fill_caps = True
    sp = cu.splines.new('POLY'); sp.points.add(len(pts) - 1)
    for p, c in zip(sp.points, pts):
        p.co = (*c, 1)
    co = xk.link(xk.bpy.data.objects.new("Coil", cu)); co.data.materials.append(wire)
    co = xk.to_mesh(co); xk.shade_smooth(co)
