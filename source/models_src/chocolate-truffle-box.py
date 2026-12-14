"""Open gift box of 12 assorted chocolate truffles in fluted paper cups, with its ribboned lid beside it.
Reference: standard 12-piece truffle box (3 x 4 grid, about 15 x 11.5 x 3 cm) of rigid paperboard with a
card divider grid. Hand-rolled ganache truffles are ~27-30 mm across, sitting in No. 6-size fluted glassine
candy cups (25 mm base, ~33 mm top, 15 mm tall). Assortment: cocoa-powder dusted, rolled in chopped hazelnuts,
and dipped truffles with a piped zig-zag drizzle (white on dark, dark on milk)."""
import math, random
import bpy, bmesh
from mathutils import Vector, Matrix
import xk

META = dict(name="Chocolate Truffle Box", category="Christmas Food",
            real_size="Box 152 x 116 x 28 mm; truffles 27-29 mm; lid 156 x 120 x 20 mm; overall 325 x 120 x 40 mm (with bow)",
            description="A red rigid-paperboard gift box holding 12 truffles in brown fluted paper cups inside a gold card "
                        "divider grid: cocoa-dusted, hazelnut-rolled, and dipped truffles with white or dark zig-zag "
                        "drizzle. The lid lies beside it, wrapped with a crossed satin ribbon and bow.",
            reference="Typical 12-piece chocolatier truffle box (3 x 4) with No. 6 fluted glassine candy cups")

rnd = random.Random(12)
PITCH = 0.037
NX, NY = 4, 3
IX, IY = NX * PITCH / 2, NY * PITCH / 2      # interior half extents
WALL, FLOOR, H = 0.0018, 0.0022, 0.028
BOX_X = -0.083                               # box centre x
LID_X = 0.088


def box_part(name, cx, cy, z0, sx, sy, sz, m, bv=0.0006):
    o = xk.prim("cube", name, m, loc=(cx, cy, z0 + sz / 2), scale=(sx / 2, sy / 2, sz / 2), size=2.0)
    xk.bevel(o, bv, 2)
    return o


def lumpy_ball(name, r, m, seed, amp=0.05, flat=0.9, sub=3):
    rs = random.Random(seed)
    ph = [rs.uniform(0, 6.3) for _ in range(9)]
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=r)
    for v in bm.verts:
        n = v.co.normalized()
        d = (math.sin(3.1 * n.x + ph[0]) * math.sin(2.7 * n.y + ph[1]) * math.sin(3.3 * n.z + ph[2])
             + 0.5 * math.sin(6.3 * n.x + ph[3]) * math.sin(5.9 * n.z + ph[4])
             + 0.3 * math.sin(9.7 * n.y + ph[5]) * math.sin(8.9 * n.x + ph[6]))
        v.co = n * r * (1 + amp * d)
        v.co.z *= flat
        if v.co.z < -r * 0.78 * flat:   # flattened where it sat on the tray while setting
            v.co.z = -r * 0.78 * flat
    return xk.from_bmesh(name, bm, m)


def cup(name, loc, m):
    prof = [(0, 0), (0.0125, 0), (0.0129, 0.0006), (0.0145, 0.008), (0.0165, 0.015)]
    c = xk.lathe(name, prof, m, segments=120, cap=False)
    for v in c.data.vertices:
        r = math.hypot(v.co.x, v.co.y)
        if r > 0.0124:
            a = math.atan2(v.co.y, v.co.x)
            k = 1 + (0.03 + 0.05 * v.co.z / 0.015) * math.cos(a * 30)
            v.co.x *= k; v.co.y *= k
    md = c.modifiers.new("Paper", 'SOLIDIFY'); md.thickness = 0.00018; md.offset = 1
    c.location = loc
    return c


def drizzle(name, ctr, r, m, seed):
    rs = random.Random(seed)
    pts = []
    rot = rs.uniform(0, math.pi)
    n = 6
    for i in range(n):
        y = -0.6 * r + 1.2 * r * i / (n - 1)
        x0 = 0.75 * r * (1 if i % 2 == 0 else -1)
        for k in range(5):
            x = x0 * (1 - 2 * k / 4) + rs.uniform(-0.0004, 0.0004)
            yy = y + (k / 4) * 1.2 * r / (n - 1) * 0.85
            p = Vector((x * math.cos(rot) - yy * math.sin(rot), x * math.sin(rot) + yy * math.cos(rot), 0))
            d2 = p.length_squared
            rr = r * 1.07
            p.z = math.sqrt(max(rr * rr - d2, (0.35 * rr) ** 2))
            p = p.normalized() * rr
            p.z *= 0.92
            pts.append(tuple(Vector(ctr) + p))
    return xk.tube(name, pts, 0.00055, m, res=4, bevel_res=2)


def build():
    red = xk.mat("Box red paperboard", (0.16, 0.006, 0.011), rough=0.6)
    cream = xk.mat("Box liner paper", (0.62, 0.55, 0.43), rough=0.7)
    gold = xk.mat("Gold card divider", (0.78, 0.58, 0.28), rough=0.35, metal=0.7)
    cupm = xk.mat("Glassine cup brown", (0.17, 0.075, 0.035), rough=0.35, coat=0.3)
    cocoa = xk.mat("Cocoa powder", (0.13, 0.065, 0.035), rough=1.0)
    dark = xk.mat("Dark chocolate coating", (0.03, 0.013, 0.007), rough=0.22, coat=0.4)
    milk = xk.mat("Milk chocolate coating", (0.10, 0.045, 0.022), rough=0.25, coat=0.4)
    white = xk.mat("White chocolate drizzle", (0.82, 0.75, 0.6), rough=0.3, coat=0.3)
    nut = xk.mat("Chopped hazelnut", (0.52, 0.34, 0.17), rough=0.6)
    nutskin = xk.mat("Hazelnut skin", (0.30, 0.15, 0.07), rough=0.6)
    satin = xk.mat("Satin ribbon gold", (0.55, 0.36, 0.10), rough=0.25, metal=0.4, sheen=0.5)

    # ---- box base: floor, 4 walls, cream liner, gold divider grid
    ox, oy = IX + WALL, IY + WALL
    box_part("Box_floor", BOX_X, 0, 0, ox * 2, oy * 2, FLOOR, red)
    box_part("Box_wall_front", BOX_X, -oy + WALL / 2, FLOOR - 0.0002, ox * 2, WALL, H - FLOOR + 0.0002, red)
    box_part("Box_wall_back", BOX_X, oy - WALL / 2, FLOOR - 0.0002, ox * 2, WALL, H - FLOOR + 0.0002, red)
    box_part("Box_wall_left", BOX_X - ox + WALL / 2, 0, FLOOR - 0.0002, WALL, oy * 2 - 2 * WALL - 0.0002, H - FLOOR + 0.0002, red)
    box_part("Box_wall_right", BOX_X + ox - WALL / 2, 0, FLOOR - 0.0002, WALL, oy * 2 - 2 * WALL - 0.0002, H - FLOOR + 0.0002, red)
    box_part("Liner", BOX_X, 0, FLOOR, IX * 2 - 0.0004, IY * 2 - 0.0004, 0.0006, cream, bv=0.0002)
    zf = FLOOR + 0.0006 + 0.0001     # top of liner (cups stand here)
    DH = 0.017
    for i in range(1, NX):
        box_part(f"Divider_x{i}", BOX_X - IX + i * PITCH, 0, zf, 0.0008, IY * 2 - 0.0006, DH, gold, bv=0.0002)
    for j in range(1, NY):
        box_part(f"Divider_y{j}", BOX_X, -IY + j * PITCH, zf, IX * 2 - 0.0006, 0.0007, DH - 0.0004, gold, bv=0.0002)

    # ---- truffles
    kinds = ["cocoa", "nut", "drizW", "drizD"]
    nut_bm = {nut: bmesh.new(), nutskin: bmesh.new()}
    k = 0
    for j in range(NY):
        for i in range(NX):
            cx = BOX_X - IX + PITCH * (i + 0.5); cy = -IY + PITCH * (j + 0.5)
            cup(f"Cup_{k}", (cx, cy, zf), cupm)
            kind = kinds[(i + j * 2) % 4]
            r = rnd.uniform(0.0134, 0.0144)
            flat = 0.9
            zc = zf + 0.0004 + r * 0.78 * flat
            if kind == "cocoa":
                b = lumpy_ball(f"Truffle_{k}_cocoa", r, cocoa, k, amp=0.07)
            elif kind == "nut":
                b = lumpy_ball(f"Truffle_{k}_nut", r * 0.96, milk, k, amp=0.05)
                for q in range(70):
                    a = rnd.uniform(0, 2 * math.pi); el = math.asin(rnd.uniform(-0.55, 1.0))
                    n = Vector((math.cos(el) * math.cos(a), math.cos(el) * math.sin(a), math.sin(el)))
                    p = n * r * 0.98; p.z *= flat
                    s = rnd.uniform(0.0011, 0.0022)
                    bmn = nut_bm[nut if rnd.random() < 0.75 else nutskin]
                    ret = bmesh.ops.create_cube(bmn, size=1.0)
                    M = (Matrix.Translation(Vector((cx, cy, zc)) + p) @ n.to_track_quat('Z', 'Y').to_matrix().to_4x4()
                         @ Matrix.Rotation(rnd.uniform(0, 6.3), 4, 'Z')
                         @ Matrix.Diagonal((s, s * rnd.uniform(0.5, 0.9), s * rnd.uniform(0.4, 0.7), 1)))
                    for v in ret['verts']:
                        v.co = M @ Vector((v.co.x * rnd.uniform(0.75, 1.2), v.co.y * rnd.uniform(0.75, 1.2), v.co.z))
            elif kind == "drizW":
                b = lumpy_ball(f"Truffle_{k}_dark", r, dark, k, amp=0.025)
                drizzle(f"Drizzle_{k}", (cx, cy, zc), r, white, k)
            else:
                b = lumpy_ball(f"Truffle_{k}_milk", r, milk, k, amp=0.025)
                drizzle(f"Drizzle_{k}", (cx, cy, zc), r, dark, k)
            b.location = (cx, cy, zc)
            b.rotation_euler = (0, 0, rnd.uniform(0, 6.3))
            k += 1
    for mm, bmn in nut_bm.items():
        o = xk.from_bmesh("Chopped hazelnuts " + mm.name.split()[-1], bmn, mm, smooth=False)

    # ---- lid, lying top-up beside the box, with crossed ribbon and bow
    LW, LT = 0.0015, 0.002
    lx, ly, LH = ox + LW + 0.0005, oy + LW + 0.0005, 0.020
    box_part("Lid_top", LID_X, 0, LH - LT, lx * 2, ly * 2, LT, red)
    box_part("Lid_wall_front", LID_X, -ly + LW / 2, 0, lx * 2, LW, LH - LT + 0.0002, red)
    box_part("Lid_wall_back", LID_X, ly - LW / 2, 0, lx * 2, LW, LH - LT + 0.0002, red)
    box_part("Lid_wall_left", LID_X - lx + LW / 2, 0, 0, LW, ly * 2 - 2 * LW - 0.0002, LH - LT + 0.0002, red)
    box_part("Lid_wall_right", LID_X + lx - LW / 2, 0, 0, LW, ly * 2 - 2 * LW - 0.0002, LH - LT + 0.0002, red)
    RW, RT = 0.012, 0.0004
    # band along X: over the top and down both end walls
    box_part("Ribbon_x_top", LID_X, 0, LH + 0.0001, lx * 2 + 2 * RT, RW, RT, satin, bv=0.0001)
    box_part("Ribbon_x_end_L", LID_X - lx - RT / 2 - 0.0001, 0, 0.0002, RT, RW, LH, satin, bv=0.0001)
    box_part("Ribbon_x_end_R", LID_X + lx + RT / 2 + 0.0001, 0, 0.0002, RT, RW, LH, satin, bv=0.0001)
    # band along Y crosses on top of the X band
    box_part("Ribbon_y_top", LID_X, 0, LH + 0.0001 + RT + 0.0001, RW, ly * 2 + 2 * RT, RT, satin, bv=0.0001)
    box_part("Ribbon_y_end_F", LID_X, -ly - RT / 2 - 0.0001, 0.0002, RW, RT, LH + RT + 0.0001, satin, bv=0.0001)
    box_part("Ribbon_y_end_B", LID_X, ly + RT / 2 + 0.0001, 0.0002, RW, RT, LH + RT + 0.0001, satin, bv=0.0001)
    zt = LH + 0.0001 + 2 * RT + 0.0002
    # bow: two flattened loops (width along Y), a knot and two cut tails
    for sgn in (-1, 1):
        lp = xk.prim("torus", f"Bow_loop_{sgn}", satin, loc=(LID_X + sgn * 0.0135, 0, zt + 0.0065),
                     rot=(math.pi / 2, sgn * 0.45, 0), major_radius=0.0125, minor_radius=0.0007,
                     major_segments=48, minor_segments=6)
        lp.scale = (1, 0.55, 8.5)   # loop squashed into a teardrop height; cross-section 1.4 x 12 mm
        tail = box_part(f"Bow_tail_{sgn}", 0, 0, -0.0002, 0.032, 0.010, RT, satin, bv=0.0001)
        tail.location = (LID_X + sgn * 0.008, sgn * 0.016, zt)
        tail.rotation_euler = (0, 0, sgn * 1.0 + 0.2)
    knot = xk.prim("uv_sphere", "Bow_knot", satin, loc=(LID_X, 0, zt + 0.004), radius=0.006, segments=24, ring_count=12)
    knot.scale = (0.75, 1.0, 0.65)
