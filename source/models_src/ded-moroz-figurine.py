"""Ded Moroz (Grandfather Frost) carved and painted wooden figurine.
Reference: Russian hand-carved/painted Ded Moroz figures (Sergiev Posad style, 15-30 cm): ankle-length blue
shuba with silver snowflake decoration and white fur trim (hem, front opening, collar, cuffs), rounded boyar
hat with fur band, very long white beard to the belt, mittens, and a tall staff (posokh) with a star finial."""
import math, bmesh, bpy
import numpy as np
import xk
from mathutils import Vector

META = dict(name="Ded Moroz Figurine", category="Figurines",
            real_size="approx. 18.5 cm to hat top, 22 cm to staff star, 8.2 cm base diameter",
            description="Carved, painted wooden Grandfather Frost: ankle-length blue fur-trimmed shuba with silver "
                        "snowflakes, sash belt, rounded boyar hat, waist-long beard, white mittens, felt valenki toes "
                        "and a twisted silver staff topped with a star, on a turned wooden base.",
            reference="Russian hand-carved Ded Moroz figurines in blue coat with staff, 18 cm (7 in) class")

def snow_tex(n=512, seed=5):
    rng = np.random.default_rng(seed)
    base = np.array([0.05, 0.13, 0.42]); silver = np.array([0.80, 0.84, 0.90])
    img = np.zeros((n, n, 4), np.float32); img[..., :3] = base; img[..., 3] = 1
    yy, xx = np.mgrid[0:n, 0:n]
    # subtle brush variation
    img[..., :3] *= (0.92 + 0.08 * rng.random((n, 1)))[..., None]
    for gy in range(6):
        for gx in range(8):
            cx = (gx + 0.5 * (gy % 2)) * n / 8 + rng.uniform(-6, 6); cy = (gy + 0.5) * n / 6 + rng.uniform(-6, 6)
            R = rng.uniform(10, 15)
            dx = (xx - cx + n / 2) % n - n / 2; dy = yy - cy
            r = np.hypot(dx, dy); a = np.arctan2(dy, dx)
            ang = np.abs(((a + math.pi / 6) % (math.pi / 3)) - math.pi / 6)  # distance to nearest of 6 arms
            arm = (r * np.sin(ang) < 1.4) & (r < R)
            side = (np.abs(r - R * 0.6) < 1.3) & (ang < 0.45) | (r < 2.5)
            m = arm | (side & (r < R))
            img[m, :3] = silver
    return img

def uv_cyl(o, vscale=6.0):
    me = o.data; uvl = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        cx = sum(me.vertices[me.loops[li].vertex_index].co.x for li in poly.loop_indices)
        cy = sum(me.vertices[me.loops[li].vertex_index].co.y for li in poly.loop_indices)
        ac = math.atan2(cy, cx)
        for li in poly.loop_indices:
            v = me.vertices[me.loops[li].vertex_index].co
            a = math.atan2(v.y, v.x)
            if a - ac > math.pi: a -= 2 * math.pi
            if ac - a > math.pi: a += 2 * math.pi
            uvl.data[li].uv = (a / (2 * math.pi) * 2, v.z * vscale)

def fur(o, amp=0.0006, seed=1):
    rng = np.random.default_rng(seed)
    for v in o.data.vertices:
        n = v.normal
        v.co += n * amp * (rng.random() - 0.3)
    return o

def build():
    wood = xk.mat("Base wood", (0.42, 0.26, 0.14), rough=0.5, coat=0.2)
    coat = xk.image_mat("Coat blue snowflakes", snow_tex(), rough=0.45, coat=0.15)
    blue = xk.mat("Coat blue", (0.035, 0.10, 0.36), rough=0.45, coat=0.15)
    furm = xk.mat("Fur white", (0.90, 0.91, 0.93), rough=0.9, sheen=0.6)
    beardm = xk.mat("Beard white", (0.93, 0.93, 0.92), rough=0.85, sheen=0.5)
    skin = xk.mat("Skin paint", (0.88, 0.64, 0.52), rough=0.5)
    cheek = xk.mat("Cheek paint", (0.86, 0.40, 0.36), rough=0.5)
    black = xk.mat("Eye black", (0.02, 0.02, 0.025), rough=0.3)
    silver = xk.mat("Silver paint", (0.82, 0.84, 0.88), rough=0.3, metal=0.9)
    felt = xk.mat("Valenki felt", (0.75, 0.73, 0.70), rough=0.95, sheen=0.4)
    sash = xk.mat("Sash silver-blue", (0.55, 0.62, 0.75), rough=0.4, metal=0.5)

    # turned base
    xk.lathe("Base", [(0, 0), (0.040, 0), (0.0408, 0.002), (0.040, 0.007), (0.037, 0.0095), (0.035, 0.0105), (0, 0.0105)], wood, segments=64)
    B = 0.0105
    # valenki toes peeking under the hem
    for sx in (-1, 1):
        t = xk.prim("uv_sphere", "Valenok toe", felt, loc=(0.011 * sx, -0.022, B + 0.006), radius=0.009, segments=20, ring_count=10)
        t.scale = (0.9, 1.4, 0.7)

    # ---------------- shuba (long coat), carved as one body
    prof = [(0, B + 0.004), (0.0335, B + 0.004), (0.0330, B + 0.020), (0.0300, B + 0.050), (0.0262, B + 0.080),
            (0.0240, B + 0.098), (0.0236, B + 0.108), (0.0225, B + 0.118), (0.0190, B + 0.126), (0.0120, B + 0.131), (0, B + 0.132)]
    body = xk.lathe("Shuba (coat)", prof, None, segments=64)
    body.scale.y = 0.86
    uv_cyl(body); xk.assign(body, coat)
    # fur hem
    hem = xk.lathe("Fur hem", [(0.0330, B + 0.003), (0.0365, B + 0.004), (0.0368, B + 0.011), (0.0352, B + 0.017), (0.0326, B + 0.018)], furm, segments=72, cap=False)
    hem.scale.y = 0.87; fur(hem, 0.0007, 2)
    # front opening fur strip (follows the coat front)
    pts = []
    for z in np.linspace(B + 0.016, B + 0.126, 9):
        for (r0, z0), (r1, z1) in zip(prof, prof[1:]):
            if z0 <= z <= z1 and z1 > z0: r = r0 + (r1 - r0) * (z - z0) / (z1 - z0)
        pts.append((0, -r * 0.86 - 0.0006, z))
    st = xk.tube("Fur front strip", pts, 0.0042, furm, res=4, bevel_res=3)
    st.scale.y = 0.45; fur(st, 0.0004, 3)
    # sash belt
    sb = xk.lathe("Sash", [(0.0262, B + 0.078), (0.0270, B + 0.079), (0.0262, B + 0.0870), (0.0255, B + 0.0875)], sash, segments=64, cap=False)
    sb.scale.y = 0.88
    for sx, ang in ((1, 0.25), (1.3, -0.1)):
        e = xk.prim("cube", "Sash end", sash, loc=(0.008 * sx, -0.0235, B + 0.072), scale=(0.0028, 0.0010, 0.0090))
        e.rotation_euler = (0.1, ang, 0); xk.bevel(e, 0.0006, 2)
    # fur collar
    col = xk.prim("torus", "Fur collar", furm, loc=(0, 0, B + 0.127), major_radius=0.0145, minor_radius=0.0042, major_segments=40, minor_segments=12)
    col.scale = (1, 0.9, 0.8); fur(col, 0.0005, 4)

    # ---------------- head
    hz = B + 0.146
    xk.prim("uv_sphere", "Head", skin, loc=(0, 0, hz), radius=0.0150, segments=40, ring_count=24)
    nose = xk.prim("uv_sphere", "Nose", skin, loc=(0, -0.0150, hz - 0.001), radius=0.0038, segments=16, ring_count=10)
    for sx in (-1, 1):
        e = xk.prim("uv_sphere", "Eye", black, loc=(0.0052 * sx, -0.0137, hz + 0.0035), radius=0.0013, segments=10, ring_count=6)
        e.scale = (1.2, 0.5, 0.7)
        b = xk.prim("uv_sphere", "Eyebrow", beardm, loc=(0.0058 * sx, -0.0133, hz + 0.0065), radius=0.0026, segments=12, ring_count=6)
        b.scale = (1.5, 0.6, 0.55); b.rotation_euler = (0, -0.25 * sx, 0); fur(b, 0.0002, 5)
        c = xk.prim("uv_sphere", "Cheek", cheek, loc=(0.0085 * sx, -0.0118, hz - 0.0005), radius=0.0030, segments=12, ring_count=6)
        c.scale = (1, 0.35, 0.8); c.rotation_euler = (0, 0, 0.7 * sx)
        mo = xk.prim("uv_sphere", "Moustache", beardm, loc=(0.0045 * sx, -0.0150, hz - 0.0052), radius=0.0042, segments=14, ring_count=8)
        mo.scale = (1.5, 0.6, 0.6); mo.rotation_euler = (0, 0.35 * sx, 0); fur(mo, 0.0003, 6)
    # long beard: wedge running down the chest to the sash, carved strands as ridges
    bm = bmesh.new()
    rows = 14
    prev = None
    for i in range(rows + 1):
        t = i / rows
        z = hz - 0.004 - t * 0.068
        w = 0.0125 * (1 - 0.15 * t) * (1 - t ** 3 * 0.7)
        yb = -0.010 - 0.004 * math.sin(t * math.pi) - t * 0.012
        ring = []
        cols = 16
        for j in range(cols + 1):
            s = j / cols * 2 - 1
            x = s * w
            ridge = 0.0006 * math.cos(s * 9 * math.pi)
            y = yb - (0.0055 * (1 - s * s) + ridge) * (1 - 0.4 * t)
            # back of the beard tucks into coat/face surface
            ring.append(bm.verts.new((x, y, z)))
        back = [bm.verts.new((s * w * 0.95, yb + 0.004, z)) for s in (1, -1)]
        row = ring + back
        if prev:
            for k in range(len(row)):
                bm.faces.new((prev[k], prev[(k + 1) % len(row)], row[(k + 1) % len(row)], row[k]))
        prev = row
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    beard = xk.from_bmesh("Beard", bm, beardm)
    tip = xk.prim("uv_sphere", "Beard tip", beardm, loc=(0, -0.0252, hz - 0.071), radius=0.0042, segments=16, ring_count=8)
    tip.scale = (0.9, 0.5, 0.55)

    # ---------------- boyar hat: fur band + rounded blue crown
    hb = hz + 0.0085
    band = xk.prim("torus", "Hat fur band", furm, loc=(0, 0, hb + 0.003), major_radius=0.0150, minor_radius=0.0050, major_segments=48, minor_segments=14)
    fur(band, 0.0005, 7)
    crown = xk.lathe("Hat crown", [(0.0155, hb + 0.002), (0.0170, hb + 0.012), (0.0158, hb + 0.020), (0.0110, hb + 0.026), (0.0040, hb + 0.0285), (0, hb + 0.0288)], None, segments=48)
    uv_cyl(crown, 10.0); xk.assign(crown, coat)

    # ---------------- arms: wide sleeves, fur cuffs, white mittens
    sh = B + 0.120
    rs = [(0.019, 0.0, sh), (0.028, -0.004, B + 0.106), (0.031, -0.010, B + 0.092), (0.033, -0.017, B + 0.086)]
    ls = [(-0.019, 0.0, sh), (-0.028, -0.002, B + 0.104), (-0.027, -0.010, B + 0.088), (-0.021, -0.020, B + 0.080)]
    for nm, sp, hand in (("R", rs, Vector((0.0345, -0.0215, B + 0.0845))), ("L", ls, Vector((-0.0185, -0.0255, B + 0.078)))):
        xk.tube(f"Sleeve {nm}", sp, 0.0072, blue, res=8, bevel_res=4)
        d = (Vector(sp[-1]) - Vector(sp[-2])).normalized()
        cf = xk.prim("torus", f"Fur cuff {nm}", furm, major_radius=0.0072, minor_radius=0.0030, major_segments=28, minor_segments=10)
        cf.rotation_euler = d.to_track_quat('Z', 'Y').to_euler(); cf.location = Vector(sp[-1]) + d * 0.0005
        fur(cf, 0.0004, 8)
        mt = xk.prim("uv_sphere", f"Mitten {nm}", furm, loc=hand, radius=0.0058, segments=16, ring_count=10)
        mt.scale = (1.0, 1.1, 0.9)
        th = xk.prim("uv_sphere", f"Mitten thumb {nm}", furm, loc=hand + Vector((-0.004 if nm == "R" else 0.004, -0.003, 0.004)), radius=0.0024, segments=10, ring_count=6)

    # ---------------- staff (posokh): twisted silver shaft standing on the base, star finial
    sx, sy = 0.0345, -0.0215
    top = B + 0.185
    pts = [(sx, sy, B + 0.0005 + i * (top - B) / 10) for i in range(11)]
    shaft = xk.tube("Staff shaft", pts, 0.0021, silver, res=4, bevel_res=2)
    # spiral ribbon groove
    sp = [(sx + 0.0021 * math.cos(t * 0.9), sy + 0.0021 * math.sin(t * 0.9), B + 0.002 + t * 0.0048) for t in range(36)]
    xk.tube("Staff spiral", sp, 0.0006, blue, res=3, bevel_res=1)
    xk.lathe("Staff knob", [(0, 0), (0.0030, 0.0005), (0.0038, 0.004), (0.0030, 0.0075), (0.0015, 0.0085), (0, 0.0088)], silver, segments=24).location = (sx, sy, top - 0.0005)
    # 8-point star, thick
    star_r, star_t = 0.0085, 0.0028
    bm = bmesh.new()
    pts2 = []
    for i in range(16):
        a = math.pi / 2 + i * math.pi / 8
        r = star_r if i % 2 == 0 else star_r * 0.42
        pts2.append((r * math.cos(a), r * math.sin(a)))
    front = [bm.verts.new((x, -star_t / 2, z)) for x, z in pts2]
    back = [bm.verts.new((x, star_t / 2, z)) for x, z in pts2]
    cf_ = bm.verts.new((0, -star_t, 0)); cb_ = bm.verts.new((0, star_t, 0))
    for i in range(16):
        j = (i + 1) % 16
        bm.faces.new((front[i], front[j], cf_)); bm.faces.new((back[j], back[i], cb_))
        bm.faces.new((front[j], front[i], back[i], back[j]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    s = xk.from_bmesh("Staff star", bm, silver, smooth=False)
    s.location = (sx, sy, top + 0.0085 + star_r * 0.95)
