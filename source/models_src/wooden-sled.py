"""Classic steel-runner wooden sled (Flexible Flyer style, 48 in class).
Built from real construction: hardwood deck slats bolted to cross battens, bent-steel knees,
flexible steel runners curled up and back at the front, a pivoting wooden steering bar and a pull rope."""
import math, bmesh
import numpy as np
from mathutils import Vector
import xk

META = dict(name="Wooden Sled", category="Winter Fun",
            real_size="1.22 m long x 0.46 m wide (steering bar) x 0.19 m high",
            description="Classic steerable wooden slat sled: four varnished hardwood deck slats on cross battens, "
                        "red-painted bent-steel knees and runners with polished wear strips, curled steering front, "
                        "pivoting steering bar and a hemp pull rope.",
            reference="Flexible Flyer 48-inch metal-runner steel & wood sled (deck ~0.36 m wide, steering bar ~0.46 m, runner track ~0.33 m)")

RNG = np.random.default_rng(7)

# ---------------------------------------------------------------- helpers
def catmull(ctrl, n=10):
    P = [Vector(c) for c in ctrl]
    P = [P[0] + (P[0] - P[1])] + P + [P[-1] + (P[-1] - P[-2])]
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for k in range(n):
            t = k / n
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2])
    return out

def sweep_rect(name, pts, side, w, h, m, offset_n=0.0):
    """Sweep a w (along `side`) x h (in-plane normal) rectangle along pts."""
    side = Vector(side).normalized()
    bm = bmesh.new(); rings = []
    for i, p in enumerate(pts):
        t = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
        n = side.cross(t).normalized()
        c = p + n * offset_n
        ring = [bm.verts.new(c + side * sx * w / 2 + n * sy * h / 2) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        rings.append(ring)
    for a, b in zip(rings, rings[1:]):
        for k in range(4):
            bm.faces.new((a[k], a[(k + 1) % 4], b[(k + 1) % 4], b[k]))
    bm.faces.new(list(reversed(rings[0]))); bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, m, smooth=False)
    xk.bevel(o, min(w, h) * 0.22, 2, 35)
    return o

def box(name, size, loc, m, bev=0.002):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * size[0], v.co.y * size[1], v.co.z * size[2])) + Vector(loc)
    o = xk.from_bmesh(name, bm, m, smooth=False)
    if bev: xk.bevel(o, bev, 3, 30)
    return o

def box_uv(o, s=1.0):
    me = o.data
    uv = me.uv_layers.new(name="UVMap")
    for p in me.polygons:
        n = p.normal
        for li in p.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            if abs(n.z) >= max(abs(n.x), abs(n.y)): u, v = co.x, co.y
            elif abs(n.y) >= abs(n.x): u, v = co.x, co.z
            else: u, v = co.y, co.z
            uv.data[li].uv = (u * s + 0.13 * hash(o.name) % 1, v * s)

def wood_texture(n=512):
    y = np.linspace(0, 1, n)[:, None]; x = np.linspace(0, 1, n)[None, :]
    def smooth_noise(k, length):
        pts = RNG.random(k + 1)
        return np.interp(np.linspace(0, k, length), np.arange(k + 1), pts)
    warp = smooth_noise(12, n)[None, :] * 0.06 + smooth_noise(40, n)[None, :] * 0.01
    rings = np.sin((y + warp) * 2 * np.pi * 26 + smooth_noise(8, n)[:, None] * 6)
    late = np.clip(rings, 0, 1) ** 3
    fine = (RNG.random((n, 1)) * 0.5 + RNG.random((1, n)) * 0.05)
    base = np.array([0.50, 0.30, 0.135]); dark = np.array([0.30, 0.16, 0.06])
    t = np.clip(late * 0.75 + fine * 0.18, 0, 1)[..., None]
    col = base * (1 - t) + dark * t
    img = np.ones((n, n, 4), np.float32); img[..., :3] = col
    return img

# ---------------------------------------------------------------- build
def build():
    red = xk.mat("Runner red enamel", (0.42, 0.018, 0.015), rough=0.32, coat=0.4)
    steel = xk.mat("Polished runner steel", (0.78, 0.78, 0.76), rough=0.22, metal=1.0)
    zinc = xk.mat("Zinc bolt", (0.70, 0.70, 0.68), rough=0.35, metal=1.0)
    wood = xk.image_mat("Varnished ash", wood_texture(), rough=0.28, coat=0.6)
    batten_wood = xk.image_mat("Ash batten", wood_texture() * np.array([0.85, 0.85, 0.85, 1], np.float32), rough=0.5)
    hemp = xk.mat("Hemp rope", (0.26, 0.18, 0.09), rough=0.92, sheen=0.4)

    TRACK = 0.165          # runner centre-line half spacing
    Z_BAT0, Z_BAT1 = 0.098, 0.116
    Z_DECK = 0.134

    # --- runners: flat steel bar, vertical on the ground, curled up and back at the front
    ctrl = [(-0.600, Z_BAT0 + 0.004), (-0.585, 0.070), (-0.555, 0.022), (-0.500, 0.003),
            (-0.200, 0.002), (0.200, 0.002), (0.400, 0.007), (0.500, 0.034), (0.565, 0.095),
            (0.575, 0.150), (0.540, 0.188), (0.470, 0.192), (0.400, 0.172), (0.345, 0.154)]
    for sgn in (1, -1):
        pts = [Vector((x, sgn * TRACK, z)) for x, z in ctrl]
        path = catmull(pts, 10)
        sweep_rect(f"Runner_{'L' if sgn > 0 else 'R'}", path, (0, 1, 0), 0.010, 0.020, red, offset_n=-0.010)
        # polished wear strip where the runner rides on snow
        flat = [p for p in path if p.z < 0.0025 and -0.50 < p.x < 0.30]
        sweep_rect(f"WearStrip_{'L' if sgn > 0 else 'R'}", flat, (0, 1, 0), 0.0105, 0.004, steel, offset_n=0.0)

    # --- bent-steel knees (A-shaped straps) from runner to battens
    knee_x = (-0.36, -0.02, 0.26)
    for kx in knee_x:
        for sgn in (1, -1):
            y = sgn * TRACK
            pts = catmull([Vector((kx - 0.045, y, Z_BAT0)), Vector((kx - 0.012, y, 0.036)),
                           Vector((kx, y, 0.024)), Vector((kx + 0.012, y, 0.036)),
                           Vector((kx + 0.045, y, Z_BAT0))], 6)
            sweep_rect("Knee", pts, (0, 1, 0), 0.016, 0.004, red)
            # foot rivet onto the runner and feet flanges under the batten
            xk.prim("cylinder", "KneeRivet", zinc, loc=(kx, y + sgn * 0.0058, 0.015), rot=(math.pi / 2, 0, 0),
                    radius=0.0035, depth=0.002, vertices=12)
            for dx in (-0.045, 0.045):
                box("KneeFlange", (0.03, 0.018, 0.003), (kx + dx, y, Z_BAT0 - 0.0015), red, 0.0008)

    # --- cross battens (under the slats)
    for kx in knee_x:
        b = box("Batten", (0.050, 0.40, Z_BAT1 - Z_BAT0), (kx, 0, (Z_BAT0 + Z_BAT1) / 2), batten_wood, 0.003)
        xk.apply_mods(b); box_uv(b, 1.6)

    # --- deck slats: four boards, rounded front, chamfered edges
    n_sl, sw, gap = 4, 0.080, 0.012
    total = n_sl * sw + (n_sl - 1) * gap
    x0, x1 = -0.615, 0.300
    for i in range(n_sl):
        yc = -total / 2 + sw / 2 + i * (sw + gap)
        # outline: rectangle with rounded front corners (radius 0.03) in XY, extruded
        bm = bmesh.new(); r = 0.032
        outline = [(x0, yc - sw / 2), ]
        for k in range(9):
            a = -math.pi / 2 + (math.pi / 2) * k / 8
            outline.append((x1 - r + r * math.cos(a), yc - sw / 2 + r + r * math.sin(a)))
        for k in range(9):
            a = (math.pi / 2) * k / 8
            outline.append((x1 - r + r * math.cos(a), yc + sw / 2 - r + r * math.sin(a)))
        outline.append((x0, yc + sw / 2))
        vs = [bm.verts.new((x, y, Z_BAT1)) for x, y in outline]
        f = bm.faces.new(vs)
        ext = bmesh.ops.extrude_face_region(bm, geom=[f])
        for v in ext["geom"]:
            if isinstance(v, bmesh.types.BMVert): v.co.z = Z_DECK
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        s = xk.from_bmesh(f"Slat{i}", bm, wood, smooth=False)
        xk.bevel(s, 0.003, 3, 30); xk.apply_mods(s); box_uv(s, 1.1)
        # carriage-bolt heads at each batten
        for kx in knee_x:
            xk.prim("uv_sphere", "BoltHead", zinc, loc=(kx, yc, Z_DECK - 0.0012), scale=(1, 1, 0.45),
                    radius=0.0055, segments=16, ring_count=8)

    # --- steering: pivot plate + bolt, wooden steering bar, steel links down to runner curls
    box("PivotPlate", (0.13, 0.09, 0.004), (0.275, 0, Z_DECK + 0.002), red, 0.001)
    box("PivotBlock", (0.05, 0.05, 0.018), (0.315, 0, Z_DECK + 0.013), red, 0.002)
    ZB0, ZB1 = Z_DECK + 0.022, Z_DECK + 0.046
    bar = box("SteeringBar", (0.050, 0.47, ZB1 - ZB0), (0.315, 0, (ZB0 + ZB1) / 2), wood, 0.006)
    xk.apply_mods(bar); box_uv(bar, 1.1)
    xk.prim("cylinder", "PivotBolt", zinc, loc=(0.315, 0, ZB1 + 0.002), radius=0.009, depth=0.005, vertices=20)
    for sgn in (1, -1):
        # steel link from runner curl end up to underside of steering bar
        box("SteerLink", (0.028, 0.014, ZB0 - 0.145), (0.335, sgn * TRACK, (ZB0 + 0.145) / 2), red, 0.0015)
        xk.prim("cylinder", "LinkBolt", zinc, loc=(0.315, sgn * TRACK, ZB1 + 0.0015), radius=0.0055, depth=0.003, vertices=14)
        # rope hole + knot wrapped around bar end
        yk = sgn * 0.215
        xk.prim("torus", "RopeWrap", hemp, loc=(0.315, yk, (ZB0 + ZB1) / 2), rot=(0, math.pi / 2, 0),
                major_radius=0.026, minor_radius=0.0055, major_segments=28, minor_segments=10,
                scale=(1, 0.55, 1))
        xk.prim("uv_sphere", "RopeKnot", hemp, loc=(0.343, yk, (ZB0 + ZB1) / 2), radius=0.0095, segments=14, ring_count=8)

    # --- pull rope: from both bar ends, down to the snow, loop in front
    ropepts = [(0.348, 0.215, 0.158), (0.40, 0.21, 0.12), (0.47, 0.20, 0.04), (0.56, 0.18, 0.007),
               (0.70, 0.15, 0.006), (0.80, 0.09, 0.006), (0.84, 0.0, 0.006), (0.80, -0.09, 0.006),
               (0.70, -0.15, 0.006), (0.56, -0.18, 0.007), (0.47, -0.20, 0.04), (0.40, -0.21, 0.12),
               (0.348, -0.215, 0.158)]
    rope = xk.tube("PullRope", ropepts, 0.0055, hemp, res=10, bevel_res=3)
    xk.shade_smooth(rope)
