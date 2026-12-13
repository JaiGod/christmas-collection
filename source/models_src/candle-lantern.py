"""Black metal tabletop candle lantern with a lit pillar candle.
Reference: common 14 in (approx. 36 cm to top of ring) square black metal pillar-candle lantern — square
frame with corner posts, glass panes on four sides, hinged front door with latch, pyramid roof with
finial eyelet and ring handle, stepped base on bun feet; holds a 3 x 4 in pillar candle."""
import math
from mathutils import Vector
import xk

META = dict(name="Candle Lantern", category="Christmas Decor", real_size="14 x 14 cm footprint, 36 cm tall incl. ring; 3 x 4 in pillar candle",
            description="Black powder-coated steel lantern: four glass panes, hinged front door with hook latch, "
                        "pyramid roof with collar and eyelet finial, ring handle, stepped base on bun feet, lit cream wax pillar candle.",
            reference="Typical 14\" square black metal pillar-candle lantern (e.g. retail tabletop lanterns) with 3x4\" pillar candle")


def box(name, m, x0, x1, y0, y1, z0, z1, bev=0.0008):
    o = xk.prim("cube", name, m, loc=((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2),
                scale=((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2))
    if bev: xk.bevel(o, bev, 2)
    return o


def build():
    import bpy
    iron = xk.mat("Black powder coat", (0.012, 0.012, 0.013), rough=0.6, metal=0.1)
    glass = xk.mat("Lantern glass", (0.97, 0.99, 1.0), rough=0.02, trans=1.0, ior=1.5)
    wax = xk.mat("Pillar wax", (0.90, 0.80, 0.60), rough=0.45, sss=0.5)
    wick_m = xk.mat("Wick", (0.03, 0.025, 0.02), rough=0.9)
    flame = xk.mat("Flame", (1.0, 0.75, 0.35), rough=0.5, emit=(1.0, 0.62, 0.22), emit_strength=40.0)

    H = 0.07           # half width of frame
    P = 0.008          # post size
    zb = 0.026         # top of base tray
    zt = 0.215         # top of frame
    # ---------------- base: bun feet, plinth, tray
    for sx in (-1, 1):
        for sy in (-1, 1):
            xk.prim("uv_sphere", "Bun foot", iron, loc=(sx * 0.062, sy * 0.062, 0.006), radius=0.008, segments=20, ring_count=10,
                    scale=(1, 1, 0.75))
    box("Plinth", iron, -0.076, 0.076, -0.076, 0.076, 0.0055, 0.0135, 0.002)
    box("Base tray", iron, -0.072, 0.072, -0.072, 0.072, 0.0135, zb, 0.0015)

    # ---------------- corner posts and rails
    c = H - P / 2
    for sx in (-1, 1):
        for sy in (-1, 1):
            box("Post", iron, sx * c - P / 2, sx * c + P / 2, sy * c - P / 2, sy * c + P / 2, zb, zt, 0.0006)
    for z0, z1 in ((zb, zb + 0.007), (zt - 0.007, zt)):
        box("Rail", iron, -c, c, H - 0.004, H, z0, z1, 0.0004)       # back
        box("Rail", iron, -H, -H + 0.004, -c, c, z0, z1, 0.0004)     # left
        box("Rail", iron, H - 0.004, H, -c, c, z0, z1, 0.0004)       # right
    # ---------------- glass panes (3 mm), sitting in the frame
    gz0, gz1 = zb + 0.004, zt - 0.004
    box("Pane back", glass, -c, c, c - 0.0015, c + 0.0015, gz0, gz1, 0)
    box("Pane left", glass, -c - 0.0015, -c + 0.0015, -c, c, gz0, gz1, 0)
    box("Pane right", glass, c - 0.0015, c + 0.0015, -c, c, gz0, gz1, 0)
    # ---------------- front door: own frame around its pane, hinged on the left post
    dy0, dy1 = -H - 0.0005, -H + 0.0035
    dx0, dx1 = -c + 0.0045, c - 0.0045
    box("Door stile", iron, dx0, dx0 + 0.006, dy0, dy1, zb + 0.002, zt - 0.002, 0.0004)
    box("Door stile", iron, dx1 - 0.006, dx1, dy0, dy1, zb + 0.002, zt - 0.002, 0.0004)
    box("Door rail", iron, dx0, dx1, dy0, dy1, zb + 0.002, zb + 0.009, 0.0004)
    box("Door rail", iron, dx0, dx1, dy0, dy1, zt - 0.009, zt - 0.002, 0.0004)
    box("Pane door", glass, dx0 + 0.003, dx1 - 0.003, -H + 0.0018, -H + 0.0048, zb + 0.005, zt - 0.005, 0)
    for hz in (zb + 0.03, zt - 0.03):
        xk.prim("cylinder", "Hinge knuckle", iron, loc=(-c + 0.0015, -H - 0.0028, hz), radius=0.0028, depth=0.014, vertices=16)
        box("Hinge leaf", iron, -c + 0.0015, dx0 + 0.006, -H - 0.0012, -H - 0.0002, hz - 0.006, hz + 0.006, 0.0002)
    # hook latch on right: staple on post + hook on door
    lz = (zb + zt) / 2
    xk.tube("Latch staple", [(c - 0.001, -H - 0.0003, lz - 0.004), (c + 0.0015, -H - 0.0045, lz - 0.0035),
                             (c + 0.0015, -H - 0.0045, lz + 0.0035), (c - 0.001, -H - 0.0003, lz + 0.004)], 0.0008, iron)
    xk.tube("Latch hook", [(dx1 - 0.003, -H - 0.001, lz + 0.012), (dx1 + 0.002, -H - 0.0045, lz + 0.006),
                           (c + 0.0015, -H - 0.0045, lz + 0.0005), (c + 0.0005, -H - 0.0025, lz - 0.002)], 0.0009, iron)
    xk.prim("uv_sphere", "Door knob", iron, loc=(dx1 - 0.003, -H - 0.004, lz + 0.016), radius=0.0035, segments=16, ring_count=8)

    # ---------------- cap plate, pyramid roof, collar, finial eyelet, ring handle
    box("Cap plate", iron, -0.075, 0.075, -0.075, 0.075, zt, zt + 0.006, 0.0015)
    rz0, rh = zt + 0.006, 0.04
    roof = xk.prim("cone", "Roof", iron, loc=(0, 0, rz0 + rh / 2), rot=(0, 0, math.radians(45)),
                   radius1=0.072 * math.sqrt(2), radius2=0.012 * math.sqrt(2), depth=rh, vertices=4)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
    xk.bevel(roof, 0.0012, 2)
    cz = rz0 + rh
    xk.lathe("Roof collar", [(0, cz - 0.001), (0.0135, cz - 0.001), (0.0135, cz + 0.006), (0.0155, cz + 0.007),
                              (0.0155, cz + 0.009), (0.011, cz + 0.010), (0.0085, cz + 0.016), (0.004, cz + 0.019),
                              (0.0028, cz + 0.022), (0, cz + 0.022)], iron, segments=48)
    # vent holes on the collar (dark recesses read as slots)
    vent = xk.mat("Vent shadow", (0.002, 0.002, 0.002), rough=0.9)
    for i in range(8):
        a = i * math.pi / 4
        o = box("Vent slot", vent, -0.0012, 0.0012, -0.0006, 0.0006, cz + 0.0015, cz + 0.0050, 0)
        o.location = (0.0136 * math.cos(a), 0.0136 * math.sin(a), cz + 0.00325)
        o.rotation_euler = (0, 0, a + math.pi / 2)
    ez = cz + 0.022 + 0.0055
    xk.prim("torus", "Eyelet", iron, loc=(0, 0, ez), rot=(0, math.radians(90), 0), major_radius=0.0055,
            minor_radius=0.0018, major_segments=32, minor_segments=10)
    ring_r = 0.032
    xk.prim("torus", "Ring handle", iron, loc=(0, 0, ez - 0.0055 + 0.0018 + 0.0028 + ring_r),
            rot=(math.radians(90), 0, 0), major_radius=ring_r, minor_radius=0.0028, major_segments=64, minor_segments=12)

    # ---------------- 3 x 4 in pillar candle with melt pool, wick and flame
    cr, ch = 0.038, 0.10
    top = zb + ch
    xk.lathe("Pillar candle", [(0, zb), (cr - 0.001, zb), (cr, zb + 0.001), (cr, top - 0.004), (cr - 0.0008, top - 0.0008),
                               (cr - 0.0035, top), (cr - 0.006, top - 0.0015), (0.022, top - 0.005), (0.01, top - 0.0065),
                               (0, top - 0.007)], wax, segments=72)
    wb = top - 0.007
    xk.tube("Wick", [(0, 0, wb - 0.001), (0, 0, wb + 0.004), (0.0008, 0, wb + 0.008), (0.0018, 0, wb + 0.0105)], 0.0007, wick_m)
    fz = wb + 0.006
    prof = [(0, fz)]
    for i in range(1, 18):
        t = i / 17
        r = 0.0055 * math.sin(math.pi * min(1, t * 1.25)) ** 0.8 * (1 - t) ** 0.6 if t < 1 else 0
        prof.append((max(r, 0.0001) if i < 17 else 0, fz + 0.028 * t))
    fl = xk.lathe("Flame", prof, flame, segments=24)
    fl.scale = (1, 0.85, 1)
    L = bpy.data.lights.new("Candle light", 'POINT'); L.energy = 0.6; L.color = (1.0, 0.62, 0.28); L.shadow_soft_size = 0.004
    lo = xk.link(bpy.data.objects.new("Candle light", L)); lo.location = (0, 0, fz + 0.01)
