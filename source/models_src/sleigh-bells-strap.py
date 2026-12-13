"""Leather door strap with six brass crotal (sleigh) bells, ring hanger and copper rivets.
Reference: Weaver Leather #120 sleigh bell strap (1-1/2 in wide harness leather, ~1-1/2 in solid brass bells)
and antique Victorian harness bell straps. Crotal bell = two pressed hemispheres joined at an equatorial
seam, a 'dumbbell' slot (two round holes joined by a narrow cut) opposite the shank, loose iron pellet inside."""
import math, bmesh
import bpy
import xk

META = dict(name="Sleigh Bells Strap", category="Bells", real_size="approx. 450 mm long overall (incl. 49 mm ring) x 38 mm wide strap, 38 mm (1-1/2 in) bells",
            description="Harness-leather strap with six solid brass crotal sleigh bells (dumbbell slot, seam, iron pellet), "
                        "stitched edges, folded loop around a brass hanging ring closed with two rivets.",
            reference="Weaver Leather #120 sleigh bell strap (1-1/2 in W) and antique harness sleigh-bell straps")

W = 0.038      # strap width (1-1/2 in)
T = 0.005      # harness leather thickness
RB = 0.019     # bell radius (38 mm bell)
N_BELLS = 6
PITCH = 0.056


def sweep_rect(name, pts, w, t, m):
    """Rectangle cross-section (width w along Y, thickness t along the path normal) swept along 2D XZ centreline pts."""
    bm = bmesh.new()
    secs = []
    n = len(pts)
    for i, (x, z) in enumerate(pts):
        a = pts[max(i - 1, 0)]; b = pts[min(i + 1, n - 1)]
        dx, dz = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dz) or 1
        nx, nz = -dz / L, dx / L   # left normal (points +Z for +X travel)
        sec = []
        for (sy, sn) in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            sec.append(bm.verts.new((x + nx * sn * t / 2, sy * w / 2, z + nz * sn * t / 2)))
        secs.append(sec)
    for s0, s1 in zip(secs, secs[1:]):
        for k in range(4):
            bm.faces.new((s0[k], s0[(k + 1) % 4], s1[(k + 1) % 4], s1[k]))
    bm.faces.new(list(reversed(secs[0]))); bm.faces.new(secs[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, m, smooth=False)
    return o


def boolean(o, cutter, op='DIFFERENCE'):
    md = o.modifiers.new("Bool", 'BOOLEAN'); md.operation = op; md.object = cutter; md.solver = 'EXACT'
    xk.apply_mods(o)
    bpy.data.objects.remove(cutter, do_unlink=True)
    return o


def make_bell(brass, iron):
    """One crotal bell, origin at the base of its shank (strap surface)."""
    neck = 0.004
    zc = neck + RB * 0.96
    # hollow shell: outer sphere + inner sphere via lathe profile (closed solid, 1 mm wall)
    seg = 48
    prof = []
    for i in range(seg + 1):          # outer, bottom to top
        a = -math.pi / 2 + math.pi * i / seg
        prof.append((RB * math.cos(a), zc + RB * math.sin(a)))
    shell = xk.lathe("BellShell", prof, brass, segments=64)
    inner = xk.prim("uv_sphere", "inner", loc=(0, 0, zc), radius=RB - 0.001, segments=48, ring_count=24)
    boolean(shell, inner)
    # dumbbell slot on the crown, running across the strap (Y)
    hole_y = 0.0125
    bpy.ops.mesh.primitive_cube_add(location=(0, 0, zc + RB * 0.75), scale=(0.0011, hole_y, RB * 0.5))
    cut = bpy.context.active_object
    for s in (-1, 1):
        bpy.ops.mesh.primitive_cylinder_add(radius=0.0034, depth=RB, location=(0, s * hole_y, zc + RB * 0.75), vertices=24)
        c2 = bpy.context.active_object
        md = cut.modifiers.new("U", 'BOOLEAN'); md.operation = 'UNION'; md.object = c2; md.solver = 'EXACT'
        xk.apply_mods(cut); bpy.data.objects.remove(c2, do_unlink=True)
    boolean(shell, cut)
    xk.shade_smooth(shell)
    # equatorial seam where the two pressed halves are crimped together
    seam = xk.prim("torus", "BellSeam", brass, loc=(0, 0, zc), major_radius=RB + 0.0002, minor_radius=0.0009,
                   major_segments=64, minor_segments=8)
    # second decorative bead ring on upper half (typical pressed crotal)
    # neck / shank boss that passes into the strap
    neckm = xk.lathe("BellNeck", [(0.0055, 0), (0.005, 0.0012), (0.0032, 0.0022), (0.0032, zc - RB + 0.002), (0, zc - RB + 0.002)], brass, segments=32)
    # scalloped brass washer (rosette) under the bell, on the leather
    ros = xk.lathe("Rosette", [(0, 0), (0.0085, 0), (0.0085, 0.0006), (0.006, 0.0011), (0, 0.0011)], brass, segments=96)
    for v in ros.data.vertices:
        r = math.hypot(v.co.x, v.co.y)
        if r > 0.007:
            a = math.atan2(v.co.y, v.co.x)
            k = 1 - 0.12 * abs(math.sin(a * 4))
            v.co.x *= k; v.co.y *= k
    # loose iron pellet resting on the bottom of the cavity
    pel = xk.prim("uv_sphere", "Pellet", iron, loc=(0.002, -0.003, zc - RB + 0.001 + 0.0055), radius=0.0055, segments=24, ring_count=12)
    parts = [shell, seam, neckm, ros, pel]
    return parts


def build():
    leather = xk.mat("Harness leather", (0.075, 0.03, 0.014), rough=0.5, coat=0.1)
    thread = xk.mat("Waxed linen thread", (0.62, 0.5, 0.32), rough=0.6)
    brass = xk.mat("Polished brass", (0.82, 0.62, 0.3), rough=0.22, metal=1.0)
    iron = xk.mat("Iron pellet", (0.12, 0.11, 0.1), rough=0.6, metal=0.8)
    copper = xk.mat("Copper rivet", (0.85, 0.48, 0.32), rough=0.3, metal=1.0)

    L_main = 0.04 + (N_BELLS - 1) * PITCH + 0.085       # from tip to loop bend
    x0 = -0.2
    xe = x0 + L_main                                    # loop bend location
    rw = 0.0025                                         # ring wire radius
    ring_R = 0.022                                      # ring centre radius (~50 mm OD)
    rho = rw + T / 2 + 0.0003                           # bend radius of leather centreline
    zc = T / 2 + rho
    # centreline: straight lower layer, semicircle round the ring wire, upper layer descending onto lower
    pts = []
    for i in range(41):
        pts.append((x0 + 0.012 + (xe - x0 - 0.012) * i / 40, T / 2))
    for i in range(1, 24):
        a = -math.pi / 2 + math.pi * i / 24
        pts.append((xe + rho * math.cos(a), zc + rho * math.sin(a)))
    top_z = zc + rho
    back = 0.05
    for i in range(0, 21):
        u = i / 20
        s = 0.5 - 0.5 * math.cos(math.pi * min(1, u * 2.0))
        pts.append((xe - back * u, top_z + (1.5 * T - top_z) * s))
    strap = sweep_rect("Strap", pts, W, T, leather)
    xk.bevel(strap, 0.0011, 2, 60)
    # rounded tip (half disc) at the free end
    tip = xk.lathe("StrapTip", [(0, 0), (W / 2, 0), (W / 2, T), (0, T)], leather, segments=48)
    tip.location = (x0 + 0.012, 0, 0)
    bm = bmesh.new(); bm.from_mesh(tip.data)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.x > 0.0005], context='VERTS')
    bm.to_mesh(tip.data); bm.free()
    tip.scale = (0.6, 1, 1)
    # shrink tip a hair so its open side tucks inside the strap end
    xk.bevel(tip, 0.001, 2, 60)

    # stitching rows along both edges of the lower layer and the folded top layer
    st_len, st_gap = 0.0035, 0.0016
    rows = [(x0 + 0.006, xe - 0.004, T), (xe - back + 0.005, xe - 0.026, 2 * T)]
    stitches = []
    bm = bmesh.new()
    for (xa, xb, z) in rows:
        for sy in (-1, 1):
            x = xa
            while x + st_len < xb:
                bmesh.ops.create_cube(bm, size=1, matrix=__import__("mathutils").Matrix.LocRotScale(
                    (x + st_len / 2, sy * (W / 2 - 0.0035), z + 0.0001), None, (st_len, 0.0011, 0.0006)))
                x += st_len + st_gap
    st = xk.from_bmesh("Stitching", bm, thread, smooth=False)
    xk.bevel(st, 0.00025, 1, 30)

    # brass hanging ring through the fold
    tilt = math.atan((zc - rw) / (2 * ring_R))
    ring = xk.prim("torus", "HangingRing", brass, loc=(xe + ring_R, 0, (zc + rw) / 2),
                   rot=(0, tilt, 0), major_radius=ring_R, minor_radius=rw, major_segments=72, minor_segments=14)
    # two copper rivets with burrs closing the fold (heads on top)
    for k in (0, 1):
        x = xe - 0.014 - k * 0.0
        y = (-1 if k == 0 else 1) * 0.0
        x = xe - 0.031 if k == 0 else xe - 0.042
        xk.lathe(f"Rivet{k}", [(0, 2 * T), (0.0042, 2 * T), (0.004, 2 * T + 0.0009), (0.0028, 2 * T + 0.0017), (0, 2 * T + 0.0019)],
                 copper, segments=32).location = (x, 0, 0)

    # bells
    parts = make_bell(brass, iron)
    for p in parts:
        p.location.z += T
    xs = [x0 + 0.04 + i * PITCH for i in range(N_BELLS)]
    for p in parts:
        p.location.x = xs[0]
    for x in xs[1:]:
        for p in parts:
            d = xk.dup(p, loc=(x, p.location.y, p.location.z))
            d.rotation_euler = p.rotation_euler

    # centre on X/Y
    xmin = x0 + 0.012 - W / 2 * 0.6
    xmax = xe + 2 * ring_R + rw
    off = -(xmin + xmax) / 2
    for o in bpy.context.scene.objects:
        if o.parent is None:
            o.location.x += off
