"""Erzgebirge Schwibbogen (candle arch), 7 lights.
Reference: classic electric 7-light Schwibbogen ~45 cm wide x ~28 cm tall: a semicircular fretwork arch of
~8 mm birch plywood on a moulded base, candle sleeves with 14 mm bulb-candles on the arch, and a sawn
village silhouette (houses, church, fir trees, miners) inside, its windows lit from behind; mains cord exits
the back of the base."""
import math, bmesh
import numpy as np
import xk

META = dict(name="Schwibbogen Candle Arch", category="Decorations",
            real_size="approx. 45 cm wide x 34 cm tall (incl. candles) x 7 cm deep base",
            description="Fretwork wooden candle arch from the Erzgebirge: plywood arch with 7 electric candles on "
                        "turned holders, sawn village silhouette with lit windows, moulded base and rear power cord.",
            reference="Traditional Erzgebirge 7-light electric Schwibbogen (birch plywood fretwork, 45 cm)")

# ---------------------------------------------------------------- helpers
def ply_tex(n=512, seed=7):
    rng = np.random.default_rng(seed)
    y = np.linspace(0, 1, n)[:, None]; x = np.linspace(0, 1, n)[None, :]
    base = np.array((0.78, 0.60, 0.40)); dark = np.array((0.60, 0.42, 0.25))
    warp = 0.04 * np.sin(x * 7 + 1.0) + 0.02 * np.sin(x * 19)
    rings = np.sin((y + warp) * 2 * math.pi * 14) * 0.5 + 0.5
    t = np.clip(rings ** 4 * 0.6 + rng.random((n, 1)) * 0.2, 0, 1)
    img = np.ones((n, n, 4), np.float32)
    for c in range(3): img[..., c] = base[c] * (1 - t) + dark[c] * t
    return img

def uv_front(o, scale=3.0):
    me = o.data
    uvl = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        n = poly.normal
        for li in poly.loop_indices:
            v = me.vertices[me.loops[li].vertex_index].co + o.location
            if abs(n.y) > 0.5: uvl.data[li].uv = (v.z * scale, v.x * scale)
            elif abs(n.z) > 0.5: uvl.data[li].uv = (v.y * scale, v.x * scale)
            else: uvl.data[li].uv = (v.y * scale, v.z * scale)

def extrude_xz(name, outline, y0, y1, m=None, holes=None):
    """Extrude a closed (x,z) outline between y0..y1. holes: list of (x,z) outlines cut through."""
    bm = bmesh.new()
    def loop(pts, y): return [bm.verts.new((x, y, z)) for x, z in pts]
    if not holes:
        f = loop(outline, y0); b = loop(outline, y1)
        bm.faces.new(f); bm.faces.new(list(reversed(b)))
        k = len(outline)
        for i in range(k): bm.faces.new((f[i], b[i], b[(i + 1) % k], f[(i + 1) % k]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m, smooth=False)

def arch_band(name, cx, cz, r_out, r_in, z_leg, y0, y1, m, seg=96):
    """Semicircular arch band with straight legs down to z_leg, as one closed outline."""
    pts = [(cx + r_out, z_leg)]
    for i in range(seg + 1):
        a = math.pi * i / seg
        pts.append((cx + r_out * math.cos(a), cz + r_out * math.sin(a)))
    pts.append((cx - r_out, z_leg)); pts.append((cx - r_in, z_leg))
    for i in range(seg + 1):
        a = math.pi - math.pi * i / seg
        pts.append((cx + r_in * math.cos(a), cz + r_in * math.sin(a)))
    pts.append((cx + r_in, z_leg))
    return extrude_xz(name, pts, y0, y1, m)

def box(name, m, cx, cy, cz, sx, sy, sz):
    o = xk.prim("cube", name, m, loc=(cx, cy, cz), size=1.0)
    o.scale = (sx, sy, sz)
    return o

# ---------------------------------------------------------------- build
def build():
    import bpy
    ply = xk.image_mat("Birch plywood", ply_tex(), rough=0.55)
    stain = xk.mat("Walnut stain", (0.10, 0.05, 0.025), rough=0.45, coat=0.2)
    silh = xk.mat("Silhouette dark stain", (0.05, 0.028, 0.016), rough=0.5)
    wax = xk.mat("Candle sleeve", (0.93, 0.90, 0.82), rough=0.35, sss=0.2)
    bulb = xk.mat("Flame bulb", (1.0, 0.75, 0.35), rough=0.2, emit=(1.0, 0.62, 0.22), emit_strength=10)
    window = xk.mat("Lit window", (1.0, 0.72, 0.30), rough=0.4, emit=(1.0, 0.6, 0.2), emit_strength=4)
    red = xk.mat("Holder red", (0.48, 0.05, 0.03), rough=0.45, coat=0.2)
    snow = xk.mat("Snow white paint", (0.90, 0.91, 0.93), rough=0.7)
    cord = xk.mat("Cable", (0.85, 0.84, 0.80), rough=0.5)
    brass = xk.mat("Brass", (0.85, 0.66, 0.33), rough=0.3, metal=1.0)

    W, D, HB = 0.45, 0.070, 0.032          # base: 450 x 70 x 32 mm
    T = 0.008                               # plywood thickness
    # --- moulded base: stained box + stepped top + routed foot strip
    b = box("Base", None, 0, 0, HB / 2, W, D, HB); uv_front(b); xk.assign(b, stain); xk.bevel(b, 0.003, 3)
    st = box("Base top step", None, 0, 0, HB + 0.003, W - 0.012, D - 0.012, 0.006); uv_front(st); xk.assign(st, ply); xk.bevel(st, 0.0015, 2)
    zt = HB + 0.006
    # rocker switch on the right end of the base front (real electric arches have an inline/base switch)
    box("Switch housing", red, W / 2 - 0.030, -D / 2 - 0.002, HB / 2, 0.018, 0.004, 0.010)

    # --- arch: outer R 0.21, band 22 mm, centre 50 mm above base top (straight legs)
    ro, ri = 0.212, 0.190
    cz = zt + 0.025
    arch = arch_band("Arch", 0, cz, ro, ri, zt, -T / 2, T / 2, None); uv_front(arch); xk.assign(arch, ply); xk.bevel(arch, 0.0008, 1)
    # thin dark inlay arch (second layer glued on front, typical double-layer arch)
    arch2 = arch_band("Arch front layer", 0, cz, ro - 0.006, ri + 0.006, zt, -T / 2 - 0.003, -T / 2, silh)
    # star cut-out decorations on the front layer: small gold stars along the band
    for i in range(9):
        a = math.pi * (i + 0.5) / 9
        r = (ro + ri) / 2
        x, z = r * math.cos(a), cz + r * math.sin(a)
        pts = []
        for k in range(10):
            rr = 0.0045 if k % 2 == 0 else 0.0019
            aa = math.pi / 2 + k * math.pi / 5
            pts.append((x + rr * math.cos(aa), z + rr * math.sin(aa)))
        extrude_xz(f"Star {i}", pts, -T / 2 - 0.0042, -T / 2 - 0.0028, brass)

    # --- 7 candles on the arch top: holder cup (red) + sleeve + flame bulb, standing upright
    for i in range(7):
        a = math.radians(160 - 140 * i / 6)
        x, z = ro * math.cos(a), cz + ro * math.sin(a)
        zb = z - 0.004  # holder seat sinks into the arch top edge
        cup = xk.lathe(f"Candle holder {i}", [(0, 0), (0.0105, 0), (0.0110, 0.003), (0.0080, 0.006), (0.0080, 0.010),
                                              (0.0100, 0.013), (0.0100, 0.015), (0, 0.015)], red, segments=24)
        cup.location = (x, 0, zb)
        sl = xk.lathe(f"Candle sleeve {i}", [(0, 0), (0.0070, 0), (0.0070, 0.036), (0.0060, 0.0375), (0.0040, 0.0378), (0, 0.0378)], wax, segments=24)
        sl.location = (x, 0, zb + 0.015)
        # sleeve wax drip ridges (moulded plastic sleeves imitate drips)
        drip = xk.prim("uv_sphere", f"Sleeve drip {i}", wax, loc=(x + 0.0066, -0.002, zb + 0.047), radius=0.0016, segments=8, ring_count=6)
        drip.scale = (0.6, 0.8, 2.4)
        fb = xk.lathe(f"Flame bulb {i}", [(0, 0), (0.0040, 0.002), (0.0052, 0.007), (0.0045, 0.012), (0.0022, 0.018), (0, 0.021)], bulb, segments=16)
        fb.location = (x, 0, zb + 0.015 + 0.0375)
        xk.prim("cylinder", f"Bulb socket {i}", brass, loc=(x, 0, zb + 0.015 + 0.0385), radius=0.0042, depth=0.003, vertices=16)

    # --- village silhouette panel behind/inside the arch: union of sawn shapes on a ground strip
    yb0, yb1 = T / 2 + 0.006, T / 2 + 0.006 + T    # second plane, 6 mm behind the arch
    ground = [(-0.205, zt), (0.205, zt), (0.205, zt + 0.012), (0.12, zt + 0.018), (0.05, zt + 0.014), (-0.03, zt + 0.019),
              (-0.10, zt + 0.013), (-0.205, zt + 0.016)]
    g = extrude_xz("Snow ground", ground, yb0, yb1, snow)
    shapes = []
    def house(x, w, h, roof, name):
        o = [(x - w / 2, zt + 0.010), (x + w / 2, zt + 0.010), (x + w / 2, zt + h), (x + w / 2 + 0.004, zt + h),
             (x, zt + h + roof), (x - w / 2 - 0.004, zt + h)]
        o2 = [(x - w / 2, zt + 0.010), (x + w / 2, zt + 0.010), (x + w / 2, zt + h - 0.002), (x + w / 2 + 0.005, zt + h - 0.002),
              (x, zt + h + roof), (x - w / 2 - 0.005, zt + h - 0.002), (x - w / 2, zt + h - 0.002)]
        hs = extrude_xz(name, o2, yb0, yb1, None); shapes.append(hs)
        return hs
    def tree(x, h, name):
        w = h * 0.42
        o = [(x - 0.003, zt + 0.010), (x + 0.003, zt + 0.010), (x + 0.003, zt + 0.016)]
        for k in range(3):
            zb = zt + 0.016 + k * h * 0.28; ww = w * (1 - k * 0.25)
            o += [(x + ww / 2, zb), (x + ww * 0.18, zb + h * 0.32)]
        o += [(x, zt + 0.016 + h)]
        for k in reversed(range(3)):
            zb = zt + 0.016 + k * h * 0.28; ww = w * (1 - k * 0.25)
            o += [(x - ww * 0.18, zb + h * 0.32), (x - ww / 2, zb)]
        o += [(x - 0.003, zt + 0.016)]
        # outline order: left/right halves -> ensure CCW consistency by sorting isn't needed (simple polygon)
        t = extrude_xz(name, o, yb0, yb1, None); shapes.append(t)
    def miner(x, name, scale=1.0, lamp=1):
        s = scale
        o = [(x - 0.007 * s, zt + 0.010), (x - 0.002 * s, zt + 0.010), (x - 0.002 * s, zt + 0.025 * s), (x + 0.002 * s, zt + 0.025 * s),
             (x + 0.002 * s, zt + 0.010), (x + 0.007 * s, zt + 0.010), (x + 0.008 * s, zt + 0.040 * s), (x + 0.016 * s, zt + 0.032 * s),
             (x + 0.017 * s, zt + 0.035 * s), (x + 0.009 * s, zt + 0.046 * s), (x + 0.006 * s, zt + 0.050 * s), (x + 0.006 * s, zt + 0.060 * s),
             (x + 0.003 * s, zt + 0.066 * s), (x - 0.004 * s, zt + 0.066 * s), (x - 0.007 * s, zt + 0.061 * s), (x - 0.006 * s, zt + 0.050 * s),
             (x - 0.009 * s, zt + 0.046 * s), (x - 0.009 * s, zt + 0.020 * s)]
        if lamp < 0: o = [(2 * x - px, pz) for px, pz in o][::-1]
        m_ = extrude_xz(name, o, yb0, yb1, None); shapes.append(m_)
    # church with tower (centre)
    church = [(-0.030, zt + 0.010), (0.030, zt + 0.010), (0.030, zt + 0.060), (0.034, zt + 0.060), (0.000, zt + 0.088),
              (-0.034, zt + 0.060), (-0.030, zt + 0.060)]
    shapes.append(extrude_xz("Church nave", church, yb0, yb1, None))
    tower = [(0.012, zt + 0.050), (0.034, zt + 0.050), (0.034, zt + 0.120), (0.037, zt + 0.120), (0.033, zt + 0.128), (0.029, zt + 0.132),
             (0.029, zt + 0.138), (0.025, zt + 0.142), (0.023, zt + 0.165), (0.021, zt + 0.142), (0.017, zt + 0.138), (0.017, zt + 0.132),
             (0.013, zt + 0.128), (0.009, zt + 0.120), (0.012, zt + 0.120)]
    shapes.append(extrude_xz("Church tower", tower, yb0, yb1, None))
    house(-0.068, 0.040, 0.050, 0.026, "House L1")
    house(-0.118, 0.034, 0.040, 0.022, "House L2")
    house(0.070, 0.042, 0.046, 0.028, "House R1")
    house(0.122, 0.030, 0.036, 0.020, "House R2")
    tree(-0.165, 0.110, "Fir L"); tree(-0.142, 0.070, "Fir L3"); tree(-0.093, 0.055, "Fir L2"); tree(0.098, 0.060, "Fir R2"); tree(0.166, 0.115, "Fir R"); tree(0.143, 0.068, "Fir R3")
    miner(-0.040, "Miner L", 1.0, 1); miner(0.045, "Miner R", 1.0, -1)
    for o in shapes:
        uv_front(o); xk.assign(o, silh)
    # lit windows (amber acrylic behind the sawn openings) on the front face of buildings
    yw = yb0 - 0.0006
    def win(x, z, w, h, nm):
        box(nm, window, x, yw, zt + z, w, 0.0012, h)
    win(0.000, 0.032, 0.010, 0.016, "Church window C")
    win(-0.018, 0.030, 0.007, 0.013, "Church window L"); win(0.018, 0.030, 0.007, 0.013, "Church window R")
    win(0.023, 0.100, 0.006, 0.010, "Tower window")
    win(0.000, 0.065, 0.008, 0.008, "Rose window")
    for hx, hw, hh in ((-0.068, 0.040, 0.050), (-0.118, 0.034, 0.040), (0.070, 0.042, 0.046), (0.122, 0.030, 0.036)):
        for wx in (-hw * 0.25, hw * 0.25):
            win(hx + wx, hh * 0.55, 0.0075, 0.009, f"Window {hx:.3f}{wx:.3f}")
        win(hx, hh + 0.008, 0.005, 0.006, f"Gable window {hx:.3f}")
    # two short dowels fixing the silhouette plane to the arch legs (structural)
    for sx in (-1, 1):
        xk.prim("cylinder", f"Spacer dowel {sx}", None, loc=(0.199 * sx, (T / 2 + yb0) / 2, zt + 0.006),
                rot=(math.pi / 2, 0, 0), radius=0.003, depth=yb0 - T / 2 + 0.002, vertices=12)
        o = bpy.context.active_object; xk.assign(o, ply)
    # --- power cord exiting the back of the base
    xk.prim("cylinder", "Cord grommet", xk.mat("Grommet black", (0.02, 0.02, 0.02), rough=0.6), loc=(0.15, D / 2 + 0.002, 0.012),
            rot=(math.pi / 2, 0, 0), radius=0.005, depth=0.005, vertices=16)
    xk.tube("Power cord", [(0.15, D / 2 + 0.003, 0.012), (0.155, D / 2 + 0.025, 0.006), (0.17, D / 2 + 0.06, 0.0022),
                           (0.20, D / 2 + 0.09, 0.0022)], 0.0022, cord, res=8, bevel_res=2)
