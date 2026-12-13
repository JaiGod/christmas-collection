"""Toy snare (marching) drum, 8 in children's size, with zig-zag rope tension, two drumsticks.
Construction follows a classic rope-tension field drum: thin shell, a white drumhead lapped over a
flesh hoop on each end, a wooden counter-hoop pressing each head, and a cord laced through holes in
both counter-hoops in a zig-zag, tightened by leather 'ears' (tugs) pulled down each V."""
import math, bmesh
import numpy as np
import xk

META = dict(name="Toy Snare Drum", category="Toys", real_size="203 mm (8 in) shell diameter, 219 mm over hoops x 135 mm tall; sticks 305 mm",
            description="Red-shelled rope-tension toy drum with navy counter-hoops, white heads, brass zig-zag cord, leather tugs and a pair of maple drumsticks.",
            reference="Classic 8-inch children's toy marching/snare drum (e.g. Cantabile 8in children's drum, Hey Play toy snare) and rope-tension field drum construction")

D = 0.203
R = D / 2
H_SHELL = 0.118      # shell height
HOOP_H = 0.016       # counter hoop height
HOOP_T = 0.008       # counter hoop radial thickness
N_V = 10             # number of V's in the lacing


def shell_tex():
    # glossy lacquer red with a faint vertical wood-grain under it and a thin gold pinstripe band
    h, w = 256, 1024
    y = np.linspace(0, 1, h)[:, None]
    x = np.linspace(0, 1, w)[None, :]
    rng = np.random.default_rng(3)
    grain = np.sin(x * 220 + np.sin(y * 9) * 2.0 + rng.normal(0, 0.02, (1, w)).cumsum(1) * 0.5) * 0.5 + 0.5
    base = np.zeros((h, w, 4), np.float32)
    r = 0.50 + 0.04 * grain
    base[..., 0] = r
    base[..., 1] = 0.035 + 0.01 * grain
    base[..., 2] = 0.04 + 0.01 * grain
    base[..., 3] = 1
    for c in (0.12, 0.88):
        band = (np.abs(y - c) < 0.012) & np.ones_like(x, bool)
        base[band] = (0.80, 0.60, 0.25, 1)
    return base


def build():
    red = xk.image_mat("Shell lacquer", shell_tex(), rough=0.25, coat=1.0)
    navy = xk.mat("Hoop navy", (0.03, 0.05, 0.18), rough=0.3, coat=0.6)
    head = xk.mat("Drumhead", (0.86, 0.84, 0.78), rough=0.55)
    brass_cord = xk.mat("Cord gold", (0.80, 0.55, 0.16), rough=0.38, metal=0.8)
    leather = xk.mat("Leather tug", (0.30, 0.14, 0.06), rough=0.6)
    maple = xk.mat("Maple stick", (0.72, 0.52, 0.30), rough=0.45)
    brass = xk.mat("Brass", (0.85, 0.66, 0.32), rough=0.28, metal=1.0)

    z0 = 0.0
    # --- shell: thick-walled tube (lathe with inner wall), UV is cylindrical via lathe ordering
    zb = 0.0055
    shell = cyl_shell("Shell", R - 0.002, R - 0.006, zb, zb + H_SHELL, red)
    zt = zb + H_SHELL

    # --- heads: thin discs lapped over shell edge (slight collar)
    for zz, sgn in ((zt, 1), (zb, -1)):
        prof = [(0, zz + sgn * 0.0008), (R - 0.004, zz + sgn * 0.0008), (R + 0.0005, zz - sgn * 0.001),
                (R + 0.0005, zz - sgn * 0.006), (R - 0.0005, zz - sgn * 0.006), (R - 0.0005, zz - sgn * 0.0015),
                (R - 0.004, zz), (0, zz)]
        if sgn < 0: prof = prof[::-1]
        xk.lathe("Head", prof, head, segments=96)

    # --- counter hoops (rounded rectangle cross-section)
    hoop_z = []
    for zc in (zt + 0.0015 - HOOP_H / 2 + 0.004, zb - 0.0015 + HOOP_H / 2 - 0.004):
        hoop_z.append(zc)
        ri, ro = R - 0.0005, R + HOOP_T
        prof = [(ri, zc - HOOP_H / 2), (ro - 0.002, zc - HOOP_H / 2), (ro, zc - HOOP_H / 2 + 0.002),
                (ro, zc + HOOP_H / 2 - 0.002), (ro - 0.002, zc + HOOP_H / 2), (ri, zc + HOOP_H / 2), (ri, zc - HOOP_H / 2)]
        h = xk.lathe("CounterHoop", prof, navy, segments=96, cap=False)
    zt_h, zb_h = hoop_z

    # --- zig-zag cord: from top hoop at angle a_i to bottom hoop at a_i + half-step and back
    step = 2 * math.pi / (N_V * 2)
    rc = R + HOOP_T + 0.0016
    cord_pts = []
    for i in range(N_V * 2 + 1):
        a = i * step
        top = (i % 2 == 0)
        z = zt_h if top else zb_h
        cord_pts.append((a, z))
    # Build each leg as its own tube (straight legs, with a small wrap over the hoop)
    for i in range(N_V * 2):
        a0, z0_ = cord_pts[i]; a1, z1_ = cord_pts[i + 1]
        p = []
        for k in range(9):
            t = k / 8
            a = a0 + (a1 - a0) * t
            z = z0_ + (z1_ - z0_) * t
            rr = rc + 0.0006 * math.sin(math.pi * t)
            p.append((rr * math.cos(a), rr * math.sin(a), z))
        xk.tube("Cord", p, 0.0016, brass_cord, res=4, bevel_res=2)
    # wraps over the top of each hoop where cord passes through hole (short loop over the hoop lip)
    for i in range(N_V * 2 + 1):
        a, z = cord_pts[i]
        if i == N_V * 2: break
        sgn = 1 if z == zt_h else -1
        ca, sa = math.cos(a), math.sin(a)
        pts = [((rc) * ca, (rc) * sa, z),
               ((rc - 0.0005) * ca, (rc - 0.0005) * sa, z + sgn * HOOP_H * 0.45),
               ((R + HOOP_T * 0.5) * ca, (R + HOOP_T * 0.5) * sa, z + sgn * (HOOP_H * 0.5 + 0.0012)),
               ((R + 0.001) * ca, (R + 0.001) * sa, z + sgn * (HOOP_H * 0.5 + 0.0008))]
        xk.tube("CordWrap", pts, 0.0015, brass_cord, res=4, bevel_res=2)

    # --- leather tugs: small curved blocks gripping each pair of legs near the bottom V
    for i in range(N_V * 2 + 1):
        a, z = cord_pts[i]
        if z != zb_h or i == 0 and False: continue
        # tug sits 30% up from the bottom point, straddling the two legs
        zt_ = zb_h + (zt_h - zb_h) * 0.30
        spread = step * 0.30
        for dummy in (0,):
            bm = bmesh.new()
            bmesh.ops.create_cube(bm, size=1.0)
            for v in bm.verts:
                v.co.x *= 0.005; v.co.y *= 2 * (rc + 0.0025) * math.sin(spread) * 1.6; v.co.z *= 0.020
            o = xk.from_bmesh("Tug", bm, leather, smooth=False)
            o.location = ((rc + 0.0015) * math.cos(a), (rc + 0.0015) * math.sin(a), zt_)
            o.rotation_euler = (0, 0, a)
            xk.bevel(o, 0.0012, 2)

    # --- brass air vent grommet + strap eyelet on shell
    av = 0.40
    g = xk.prim("torus", "VentGrommet", brass, loc=((R - 0.0015) * math.cos(av), (R - 0.0015) * math.sin(av), (zb + zt) / 2),
                rot=(0, math.pi / 2, av), major_radius=0.0045, minor_radius=0.0012, major_segments=24, minor_segments=8)

    # --- drumsticks resting on top head, crossed
    stick_len = 0.305
    for k, (ang, off) in enumerate(((math.radians(28), -0.022), (math.radians(-14), 0.024))):
        prof = [(0, 0), (0.0055, 0.0005), (0.0065, 0.004), (0.0068, stick_len * 0.55),
                (0.0045, stick_len * 0.88), (0.0022, stick_len * 0.955), (0.0040, stick_len * 0.975),
                (0.0042, stick_len * 0.985), (0.0030, stick_len * 0.997), (0, stick_len)]
        s = xk.lathe("Drumstick", prof, maple, segments=20)
        s.rotation_euler = (0, math.pi / 2, 0)
        s.location = (-stick_len / 2, 0, 0)
        xk.apply_mods(s)
        bpy_apply_transform(s)
        # second stick sits over the first one
        lift = 0.0068 if k == 0 else 0.0068 * 3 - 0.0012
        s.location = (0.02 * k, off, zt_h + HOOP_H / 2 + lift)
        s.rotation_euler = (0, math.radians(-1.0 if k == 0 else 1.5), ang)


def bpy_apply_transform(o):
    import bpy
    for ob in bpy.context.selected_objects: ob.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


def cyl_shell(name, ro, ri, z0, z1, m, seg=96):
    """closed thick tube with cylindrical UVs on the outer wall."""
    import bpy
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    rings = []
    for r, z in ((ri, z0), (ro, z0), (ro, z1), (ri, z1)):
        rings.append([bm.verts.new((r * math.cos(2 * math.pi * i / seg), r * math.sin(2 * math.pi * i / seg), z)) for i in range(seg)])
    for j in range(4):
        r0, r1 = rings[j], rings[(j + 1) % 4]
        for i in range(seg):
            f = bm.faces.new((r0[i], r0[(i + 1) % seg], r1[(i + 1) % seg], r1[i]))
            for l in f.loops:
                vi = l.vert
                ii = (r0 + r1).index(vi) % seg
                u = ii / seg
                if l.vert in (r0[(i + 1) % seg], r1[(i + 1) % seg]) and (i + 1) % seg == 0: u = 1.0
                v = (vi.co.z - z0) / (z1 - z0)
                l[uv].uv = (u, v)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, m, smooth=True)
    xk.bevel(o, 0.0008, 2, 60)
    return o
