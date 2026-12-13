"""Glazed white ceramic house tealight holder (Scandinavian 'lyshus' style): one-piece hollow house with a pitched roof,
open unglazed base, cut-out door, mullioned windows and a round gable window, set over a lit tealight.
Reference: retail ceramic tealight houses (approx. 9-12 cm tall, 6 x 9 cm footprint, e.g. 'light house' tealight holders),
standard tealight 38 mm x 16 mm in an aluminium cup."""
import math, bmesh
import bpy
from mathutils import Vector
import xk

L, W = 0.085, 0.064        # footprint: eave length (X) x gable width (Y)
HW = 0.064                 # wall height
HR = 0.108                 # ridge height
T = 0.0035                 # wall thickness of the cast/slip body

META = dict(name="Ceramic House Tealight Holder", category="Christmas Lights",
            real_size="8.5 x 6.4 cm footprint, 11.4 cm to ridge (12.1 cm incl. chimney), 9.1 x 7.0 cm over the roof overhang; holds a 38 mm tealight",
            description="One-piece glossy white glazed ceramic house with steep pitched roof and chimney, 3 mm roof overhang, cut-out arched door, "
                        "cross-mullioned windows and a round gable window, unglazed open foot ring, placed over a lit tealight in an aluminium cup.",
            reference="Scandinavian-style ceramic 'light house' tealight holders (approx. 9-12 cm tall); standard 38 x 16 mm tealight")


def prism(name, hl, hw, hwall, hridge, z0=0.0):
    bm = bmesh.new()
    prof = [(-hw, z0), (hw, z0), (hw, hwall), (0, hridge), (-hw, hwall)]
    a = [bm.verts.new((-hl, y, z)) for y, z in prof]
    b = [bm.verts.new((hl, y, z)) for y, z in prof]
    bm.faces.new(list(reversed(a))); bm.faces.new(b)
    for i in range(5):
        j = (i + 1) % 5
        bm.faces.new((a[i], a[j], b[j], b[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, None, smooth=False)


def box(name, x0, x1, y0, y1, z0, z1):
    return xk.prim("cube", name, None, loc=((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2),
                   scale=((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2))


def boolean(o, cutter, op='DIFFERENCE'):
    md = o.modifiers.new("Bool", 'BOOLEAN'); md.object = cutter; md.operation = op; md.solver = 'EXACT'
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.modifier_apply(modifier=md.name)
    bpy.data.objects.remove(cutter, do_unlink=True)


def window_cutters(axis, centre_a, zc, size, depth_lo, depth_hi, bar=0.0025):
    """Four panes of a cross-mullioned window. axis 'y' = window in a Y-facing wall (spans X)."""
    p = (size - bar) / 2
    cs = []
    for da in (-1, 1):
        for dz in (-1, 1):
            a0 = centre_a + da * (bar / 2 + p / 2) - p / 2
            z0 = zc + dz * (bar / 2 + p / 2) - p / 2
            if axis == 'y':
                cs.append(box("cut", a0, a0 + p, depth_lo, depth_hi, z0, z0 + p))
            else:
                cs.append(box("cut", depth_lo, depth_hi, a0, a0 + p, z0, z0 + p))
    return cs


def build():
    glaze = xk.mat("White glaze", (0.86, 0.86, 0.84), rough=0.08, coat=1.0)
    bisque = xk.mat("Unglazed bisque", (0.80, 0.76, 0.70), rough=0.85)
    hl, hw = L / 2, W / 2
    slope = (HR - HW) / hw
    house = prism("Ceramic house", hl, hw, HW, HR)
    # roof slabs: 3.5 mm thick, 3 mm overhang at eaves and gables, part of the same casting
    oh, insv = 0.003, T * math.sqrt(1 + slope * slope)
    for sgn in (-1, 1):
        bm = bmesh.new()
        ye = sgn * (hw + oh); ze = HR - slope * (hw + oh)
        prof = [(0.0, HR - 0.0005), (ye, ze), (ye, ze + insv), (0.0, HR + insv)]
        a = [bm.verts.new((-hl - oh, y, z)) for y, z in prof]
        b = [bm.verts.new((hl + oh, y, z)) for y, z in prof]
        bm.faces.new(a); bm.faces.new(list(reversed(b)))
        for i in range(4):
            j = (i + 1) % 4; bm.faces.new((a[i], a[j], b[j], b[i]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        boolean(house, xk.from_bmesh("slab", bm, None, smooth=False), 'UNION')
    # chimney on the front (-Y) roof slope, merged with the body
    cx, cy0, cy1 = 0.018, -0.0185, -0.0065
    ztop = HR + 0.013
    zlow = HW + (hw - abs(cy0)) * slope - 0.003
    chim = box("chim", cx - 0.0065, cx + 0.0065, cy0, cy1, zlow, ztop)
    boolean(house, chim, 'UNION')
    # hollow inside, open at the bottom (the house is lowered over the tealight)
    ins = T * math.sqrt(1 + slope * slope)      # vertical offset of a roof plane T thick
    cav = prism("cav", hl - T, hw - T, HR - ins - slope * (hw - T), HR - ins, z0=-0.01)
    boolean(house, cav)
    # ---- cut-outs, front (-Y) wall: arched door + two 4-pane windows
    dlo, dhi = -hw - 0.01, -hw + T + 0.004
    door_x = -0.022
    boolean(house, box("cut", door_x - 0.009, door_x + 0.009, dlo, dhi, -0.001, 0.026))
    boolean(house, xk.prim("cylinder", "cut", None, loc=(door_x, (dlo + dhi) / 2, 0.026), rot=(math.pi / 2, 0, 0),
                           radius=0.009, depth=dhi - dlo, vertices=32))
    for c in window_cutters('y', 0.004, 0.038, 0.015, dlo, dhi) + window_cutters('y', 0.025, 0.038, 0.015, dlo, dhi):
        boolean(house, c)
    # back (+Y) wall: two 4-pane windows
    blo, bhi = hw - T - 0.004, hw + 0.01
    for c in window_cutters('y', -0.018, 0.036, 0.015, blo, bhi) + window_cutters('y', 0.018, 0.036, 0.015, blo, bhi):
        boolean(house, c)
    # gable ends: 4-pane window + round window in the gable
    for sx in (-1, 1):
        lo, hi = (hl - T - 0.004, hl + 0.01) if sx > 0 else (-hl - 0.01, -hl + T + 0.004)
        for c in window_cutters('x', 0.0, 0.032, 0.017, lo, hi):
            boolean(house, c)
        boolean(house, xk.prim("cylinder", "cut", None, loc=((lo + hi) / 2, 0, HW + 0.014), rot=(0, math.pi / 2, 0),
                               radius=0.0068, depth=hi - lo, vertices=32))
    # foot: faces on the bottom are unglazed bisque (wiped before glaze firing)
    me = house.data
    me.materials.append(glaze); me.materials.append(bisque)
    for p in me.polygons:
        c = p.center
        p.material_index = 1 if (p.normal.z < -0.9 and c.z < 0.0005) else 0
    xk.bevel(house, 0.0006, 2, 35)
    xk.apply_mods(house)
    # ---------------- tealight: aluminium cup 38.5 x 16 mm, wax with a melt pool, wick, flame
    alu = xk.mat("Aluminium cup", (0.80, 0.80, 0.80), rough=0.3, metal=1.0)
    wax = xk.mat("Tealight wax", (0.94, 0.93, 0.90), rough=0.35, sss=0.4)
    wick_m = xk.mat("Wick", (0.03, 0.025, 0.02), rough=0.9)
    flame = xk.mat("Flame", (1.0, 0.75, 0.35), rough=0.5, emit=(1.0, 0.62, 0.22), emit_strength=40.0)
    R = 0.01925
    cup = xk.lathe("Tealight cup", [(0, 0.0), (R - 0.0012, 0.0), (R, 0.0008), (R, 0.0158), (R - 0.0003, 0.0160), (R - 0.0003, 0.0010),
                                    (0, 0.0010)], alu, segments=48)
    for v in cup.data.vertices:          # fine crimped pleats around the cup wall
        r = math.hypot(v.co.x, v.co.y)
        if r > R - 0.0006 and 0.001 < v.co.z:
            a = math.atan2(v.co.y, v.co.x); k = 1 + 0.012 * math.cos(a * 24)
            v.co.x *= k; v.co.y *= k
    top = 0.0135
    xk.lathe("Tealight wax", [(0, 0.0011), (R - 0.0006, 0.0011), (R - 0.0006, top), (0.012, top - 0.0004), (0.004, top - 0.0008), (0, top - 0.0008)],
             wax, segments=48)
    wb = top - 0.0008
    xk.tube("Wick", [(0, 0, wb - 0.001), (0, 0, wb + 0.003), (0.0005, 0, wb + 0.0055), (0.0011, 0, wb + 0.007)], 0.00045, wick_m)
    fz = wb + 0.0045
    xk.lathe("Flame", [(0, fz), (0.0027, fz + 0.003), (0.0033, fz + 0.007), (0.0025, fz + 0.0125), (0.0011, fz + 0.017), (0, fz + 0.020)],
             flame, segments=20)
    ld = bpy.data.lights.new("Tealight glow", 'POINT'); ld.energy = 1.6; ld.color = (1.0, 0.62, 0.3); ld.shadow_soft_size = 0.004
    lo = xk.link(bpy.data.objects.new("Tealight glow", ld)); lo.location = (0, 0, fz + 0.009)
