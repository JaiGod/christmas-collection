"""Angel tree topper — classic stylised figurine.
Reference: traditional 10-11 inch (25-28 cm) fabric/resin angel toppers: hollow cone gown that slides over the
leader branch, gold trim at hem and waist, bell sleeves with hands folded in prayer, feathered wings on the back,
gold halo on a wire stalk."""
import math, bmesh
import xk

META = dict(name="Angel Tree Topper", category="Tree Toppers",
            real_size="29 cm tall incl. halo, gown 13 cm across, 22 cm wingspan",
            description="Ivory satin angel with hollow cone gown (fits over the tree's top shoot), gold braid trim, "
                        "bell sleeves with praying hands, feathered gold-edged wings and a halo on a wire stalk.",
            reference="Traditional 10-11 in. fabric angel tree toppers with cone skirt (hollow interior ~4 cm opening)")


def ruffle(o, n, amp, zmax):
    for v in o.data.vertices:
        if v.co.z < zmax:
            a = math.atan2(v.co.y, v.co.x)
            k = 1 + amp * math.sin(a * n) * (1 - v.co.z / zmax)
            v.co.x *= k; v.co.y *= k


def wing(name, side, m_feather, m_edge):
    """Flat feathered wing outline in local (u = outward, w = up), extruded 4 mm."""
    outline = []
    # leading edge: from shoulder root up and out to the tip
    for i in range(13):
        t = i / 12
        u = 0.012 + t * 0.098
        w = 0.0 + math.sin(t * math.pi * 0.85) * 0.055 + t * 0.03
        outline.append((u, w))
    # trailing edge: scalloped primary feathers from tip back to root, lower
    nf = 7
    for i in range(nf * 6 + 1):
        t = i / (nf * 6)
        u = 0.11 - t * 0.098
        base_w = 0.03 - math.sin(t * math.pi) * 0.075 - t * 0.02
        sc = abs(math.sin(t * nf * math.pi)) * 0.007
        outline.append((u, base_w - sc + 0.007))
    bm = bmesh.new()
    vs = [bm.verts.new((side * u, 0, w)) for u, w in outline]
    f = bm.faces.new(vs)
    ext = bmesh.ops.extrude_face_region(bm, geom=[f])
    for v in ext["geom"]:
        if isinstance(v, bmesh.types.BMVert): v.co.y += 0.004
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, m_feather, smooth=False)
    xk.bevel(o, 0.0012, 2, 40)
    # feather shafts: thin gold ridges radiating from the root on the back face of the wing
    for i in range(5):
        a = math.radians(-50 + i * 22)
        L = 0.06 + 0.02 * math.cos(a)
        pts = [(side * 0.016, -0.0006, 0.002), (side * (0.016 + L * 0.5 * math.cos(a)), -0.0006, 0.002 + L * 0.5 * math.sin(a)),
               (side * (0.016 + L * math.cos(a)), -0.0006, 0.002 + L * math.sin(a))]
        r = xk.tube(f"{name}_vein{i}", pts, 0.0007, m_edge, res=4, bevel_res=1)
        r.parent = o
    return o


def build():
    satin = xk.mat("Ivory satin", (0.88, 0.84, 0.74), rough=0.35, sheen=0.6, coat=0.2)
    lining = xk.mat("Gown lining", (0.75, 0.7, 0.6), rough=0.8)
    gold = xk.mat("Gold braid", (0.86, 0.64, 0.26), rough=0.3, metal=1.0)
    skin = xk.mat("Porcelain skin", (0.93, 0.78, 0.68), rough=0.45, sss=0.15)
    hair = xk.mat("Golden hair", (0.62, 0.42, 0.16), rough=0.55)
    feather = xk.mat("Wing white", (0.95, 0.94, 0.9), rough=0.6, sheen=0.4)
    eye = xk.mat("Eye", (0.08, 0.06, 0.05), rough=0.3)
    cheek = xk.mat("Cheek", (0.9, 0.55, 0.5), rough=0.5)

    # --- hollow cone gown: lathe outer profile, then inner wall so it slides over the leader branch
    H = 0.175
    outer = [(0.066, 0.0), (0.064, 0.012), (0.058, 0.04), (0.049, 0.08), (0.038, 0.12), (0.027, 0.155), (0.02, H)]
    inner = [(0.0185, H - 0.012), (0.026, 0.14), (0.036, 0.09), (0.047, 0.04), (0.057, 0.004), (0.0615, 0.0)]
    prof = [(0.0615, 0.0)] + outer + [(0.0, H)]
    gown = xk.lathe("Gown", outer + [(0.0, H)], satin, segments=96, cap=False)
    ruffle(gown, 9, 0.045, 0.13)
    lin = xk.lathe("Gown lining", [(0.0, H - 0.012)] + inner, lining, segments=96, cap=False)
    ruffle(lin, 9, 0.045, 0.13)
    # hem: rolled gold braid joining outer and inner walls
    hem = []
    for i in range(193):
        a = 2 * math.pi * i / 192
        r = 0.0638 * (1 + 0.045 * math.sin(a * 9))
        hem.append((r * math.cos(a), r * math.sin(a), 0.0025))
    xk.shade_smooth(xk.tube("Hem braid", hem, 0.003, gold, res=2, closed=True, bevel_res=2))

    # --- bodice and waist sash
    xk.lathe("Bodice", [(0.02, H - 0.002), (0.0215, H + 0.012), (0.019, H + 0.03), (0.0145, H + 0.042),
                         (0.008, H + 0.047), (0.0, H + 0.047)], satin, segments=48)
    xk.prim("torus", "Waist braid", gold, loc=(0, 0, H + 0.002), major_radius=0.0205, minor_radius=0.0025,
            major_segments=48, minor_segments=10)

    # --- head, neck, hair, face
    zh = H + 0.07
    xk.lathe("Neck", [(0.0065, H + 0.044), (0.006, H + 0.054), (0, H + 0.054)], skin, segments=24)
    head = xk.prim("uv_sphere", "Head", skin, loc=(0, 0, zh), radius=0.021, segments=40, ring_count=24)
    head.scale = (0.95, 0.95, 1.05)
    hr = xk.prim("uv_sphere", "Hair", hair, loc=(0, 0.004, zh + 0.004), radius=0.0225, segments=40, ring_count=24)
    hr.scale = (1.0, 1.0, 1.04)
    # trim the hair cap away from the face (front, -Y) by deleting front-lower verts
    bm = bmesh.new(); bm.from_mesh(hr.data)
    kill = [v for v in bm.verts if v.co.y < -0.006 and (v.co.x / 0.0165) ** 2 + ((v.co.z + 0.006) / 0.0175) ** 2 < 1]
    bmesh.ops.delete(bm, geom=kill, context='VERTS'); bm.to_mesh(hr.data); bm.free()
    xk.solidify(hr, 0.0015)
    # hair falling to the shoulders at the back
    xk.lathe("Hair back", [(0.019, zh - 0.03), (0.022, zh - 0.015), (0.021, zh), (0.0, zh)], hair, segments=32).location.y = 0.006
    for sx in (-1, 1):
        xk.prim("uv_sphere", "Eye", eye, loc=(sx * 0.0072, -0.0195, zh + 0.002), radius=0.0016, segments=12, ring_count=8)
        c = xk.prim("uv_sphere", "Cheek", cheek, loc=(sx * 0.011, -0.0168, zh - 0.006), radius=0.0035, segments=12, ring_count=8)
        c.scale = (1, 0.35, 0.8); c.rotation_euler = (0, 0, sx * -0.55)

    # --- halo on a thin wire stalk from the back of the head
    zt = zh + 0.042
    xk.prim("torus", "Halo", gold, loc=(0, 0.006, zt), rot=(math.radians(-12), 0, 0),
            major_radius=0.019, minor_radius=0.0018, major_segments=48, minor_segments=10)
    xk.tube("Halo stalk", [(0, 0.021, zh + 0.0), (0, 0.026, zh + 0.02), (0, 0.012, zt - 0.001)], 0.0007, gold, res=6, bevel_res=1)

    # --- bell sleeves meeting in front, hands folded in prayer
    zs = H + 0.036
    for sx in (-1, 1):
        sl = xk.tube("Sleeve", [(sx * 0.018, 0.0, zs), (sx * 0.024, -0.012, zs - 0.012), (sx * 0.012, -0.03, zs - 0.018)],
                     0.0075, satin, res=10, bevel_res=4)
        xk.shade_smooth(sl)
        xk.prim("torus", "Cuff braid", gold, loc=(sx * 0.0095, -0.0315, zs - 0.0185), rot=(0, math.radians(90), math.radians(sx * 50)),
                major_radius=0.0085, minor_radius=0.0013, major_segments=32, minor_segments=8)
        hd = xk.prim("uv_sphere", "Hand", skin, loc=(sx * 0.003, -0.036, zs - 0.012), radius=0.006, segments=20, ring_count=12)
        hd.scale = (0.45, 0.8, 1.25)

    # --- wings on the back (+Y), splayed 30 deg out of the back plane
    for sx in (-1, 1):
        w = wing("Wing_L" if sx < 0 else "Wing_R", sx, feather, gold)
        w.location = (sx * 0.004, 0.022, H + 0.022)
        w.rotation_euler = (math.radians(-8), 0, math.radians(sx * -28))
