"""Turned and painted wooden spinning top with spindle (stem) handle.
Construction follows a classic lathe-turned beech finger/twirl top: a rounded hardwood point, a conical
underside widening to a broad rim, a domed crown, and a slender spindle ending in a knurled finger knob.
Decorative turned grooves (scribed lines) separate lacquer-painted colour bands.
Shown at rest the way a top really lies: tilted over, touching the table at its point and its rim."""
import math, bmesh
import numpy as np
import bpy
from mathutils import Matrix, Vector
import xk

META = dict(name="Wooden Spinning Top", category="Toys",
            real_size="56 mm body diameter x 78 mm tall (point to knob), spindle 8.4 mm diameter",
            description="Lathe-turned beech spinning top with a twirl spindle and knurled knob, lacquered in red, green and gold bands divided by scribed turning grooves, with a bare polished hardwood point.",
            reference="Traditional European turned wooden twirl tops (e.g. Mader Kreiselmanufaktur 45-55 mm classic tops, Erzgebirge painted tops): beech body, spindle handle, scribed bands")

MM = 0.001

# profile in mm: (radius, z). Grooves are tiny notches cut into the profile.
def profile():
    p = [(0.0, 0.0), (0.7, 0.12), (1.4, 0.5), (2.0, 1.1), (2.5, 2.0), (3.2, 3.0)]
    # conical underside
    for z in np.linspace(3.6, 24.0, 22):
        t = (z - 3.0) / 22.0
        r = 3.2 + (27.6 - 3.2) * (1 - (1 - t) ** 1.35)
        p.append((r, z))
    p += [(27.9, 25.3), (28.0, 27.0), (28.0, 29.3), (27.7, 30.8), (27.0, 32.0), (25.8, 33.2),
          (24.0, 34.4), (21.5, 35.6), (18.0, 36.8), (14.0, 37.8), (10.0, 38.6), (7.2, 39.2),
          (5.6, 39.8), (4.7, 40.6), (4.3, 41.6)]
    # spindle
    for z in np.linspace(42.5, 62.0, 8):
        p.append((4.2, z))
    # collar under the knob
    p += [(4.6, 62.6), (5.3, 63.1), (5.3, 64.4), (4.6, 64.9), (4.1, 65.5)]
    # finger knob (knurled later by grooves)
    p += [(4.4, 66.4), (5.2, 67.6), (6.0, 69.0), (6.4, 70.6), (6.4, 72.2), (6.1, 73.8),
          (5.3, 75.4), (4.0, 76.6), (2.4, 77.4), (1.0, 77.8), (0.0, 77.9)]
    return p

GROOVES = [6.5, 15.0, 25.2, 33.2, 37.9, 66.6]   # z (mm) of scribed rings

def cut_grooves(p):
    out = []
    for (r, z) in p:
        out.append((r, z))
    # insert V-notches
    res = []
    for i in range(len(out) - 1):
        r0, z0 = out[i]; r1, z1 = out[i + 1]
        res.append((r0, z0))
        for g in GROOVES:
            if z0 < g <= z1 and r0 > 3:
                f = (g - z0) / (z1 - z0)
                rg = r0 + (r1 - r0) * f
                # normal direction in profile plane (pointing outward)
                dr, dz = r1 - r0, z1 - z0
                L = math.hypot(dr, dz); nr, nz = dz / L, -dr / L
                tr, tz = dr / L, dz / L
                w, d = 0.35, 0.35
                res.append((rg - tr * w, g - tz * w))
                res.append((rg - nr * d, g - nz * d))
                res.append((rg + tr * w, g + tz * w))
    res.append(out[-1])
    return res


def lathe_uv(name, prof, m, segments=96):
    """Lathe with UVs: u = angle, v = z / zmax. prof in metres."""
    zmax = max(z for _, z in prof)
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    rings = []
    for (r, z) in prof:
        if r <= 1e-7:
            rings.append([bm.verts.new((0, 0, z))])
        else:
            rings.append([bm.verts.new((r * math.cos(2 * math.pi * i / segments), r * math.sin(2 * math.pi * i / segments), z)) for i in range(segments)])
    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        v0, v1 = prof[k][1] / zmax, prof[k + 1][1] / zmax
        for i in range(segments):
            j = (i + 1) % segments
            u0, u1 = i / segments, (i + 1) / segments
            if len(r0) == 1:
                f = bm.faces.new((r0[0], r1[i], r1[j])); uvs = [((u0 + u1) / 2, v0), (u0, v1), (u1, v1)]
            elif len(r1) == 1:
                f = bm.faces.new((r0[i], r1[0], r0[j])); uvs = [(u0, v0), ((u0 + u1) / 2, v1), (u1, v0)]
            else:
                f = bm.faces.new((r0[i], r0[j], r1[j], r1[i])); uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
            for l, c in zip(f.loops, uvs):
                l[uv].uv = c
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m, smooth=True)


def paint_tex(zmax_mm):
    H, W = 1024, 512
    v = (np.arange(H)[:, None] + 0.5) / H * zmax_mm     # z in mm for each row
    u = (np.arange(W)[None, :] + 0.5) / W
    rng = np.random.default_rng(11)
    # beech: pale pinkish-tan with fine grain lines running along the axis (v), flecks
    noise = rng.normal(0, 1, (1, W)).cumsum(1); noise = (noise - noise.min()) / (np.ptp(noise) + 1e-9)
    grain = 0.5 + 0.5 * np.sin(u * 2 * math.pi * 38 + noise * 9 + v * 0.05)
    wood = np.stack([0.62 + 0.06 * grain, 0.42 + 0.05 * grain, 0.27 + 0.04 * grain], -1) * np.ones((H, W, 1))
    img = wood.copy()
    def band(z0, z1, col):
        sel = ((v >= z0) & (v < z1))[:, 0]
        # lacquer lets a hint of the grain show through
        img[sel] = np.array(col)[None, None, :] * (0.93 + 0.07 * grain[0][None, :, None])
    red = (0.50, 0.035, 0.03); green = (0.03, 0.22, 0.08); gold = (0.74, 0.44, 0.05); cream = (0.80, 0.70, 0.50)
    band(6.5, 15.0, green)
    band(15.0, 25.2, red)
    band(25.2, 33.2, gold)
    band(33.2, 37.9, red)
    band(62.4, 65.2, gold)     # collar
    band(66.6, 80, red)        # knob
    # painted dots ring on the green band (brush dabs), like Erzgebirge tops
    for k in range(18):
        uc = (k + 0.5) / 18
        dz = (v - 10.75) / 1.6
        du = ((u - uc + 0.5) % 1 - 0.5) / 0.012
        dot = (dz ** 2 + du ** 2) < 1
        img[dot] = cream
    # scribed groove lines: burnt dark
    for g in GROOVES:
        sel = (np.abs(v - g) < 0.42)[:, 0]
        img[sel] = (0.06, 0.035, 0.02)
    # slight wear: lighten the paint at the rim's widest band edge, and darken the bare point
    tip = (v < 3.2)[:, 0]
    img[tip] = img[tip] * 0.72
    out = np.ones((H, W, 4), np.float32); out[..., :3] = np.clip(img, 0, 1)
    return out


def build():
    prof_mm = cut_grooves(profile())
    zmax_mm = max(z for _, z in prof_mm)
    prof = [(r * MM, z * MM) for r, z in prof_mm]
    m = xk.image_mat("Lacquered beech", paint_tex(zmax_mm), rough=0.28, coat=0.7)
    top = lathe_uv("SpinningTop", prof, m, segments=96)
    # knurling on the finger knob: shallow longitudinal flutes
    for vtx in top.data.vertices:
        z = vtx.co.z / MM
        if 67.5 < z < 75.0:
            a = math.atan2(vtx.co.y, vtx.co.x)
            w = math.sin(math.pi * (z - 67.5) / 7.5)
            k = 1 - 0.035 * w * (0.5 + 0.5 * math.cos(a * 16))
            vtx.co.x *= k; vtx.co.y *= k

    # --- at rest: tilt so the point and the rim both touch the table
    pts = [(r, z) for r, z in prof if z > 0.004]
    alpha = max(math.atan2(r, z) for r, z in pts)          # half-angle of the cone that just contains the body
    tilt = math.pi / 2 - alpha
    top.rotation_euler = (0, tilt, math.radians(32))
    bpy.context.view_layer.update()
    for ob in bpy.context.selected_objects: ob.select_set(False)
    top.select_set(True); bpy.context.view_layer.objects.active = top
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    top.rotation_euler = (0, 0, 0)
    # lowest point to z=0 and centre on XY
    mw = top.matrix_world
    ws = [mw @ vv.co for vv in top.data.vertices]
    zmin = min(w.z for w in ws)
    cx = (min(w.x for w in ws) + max(w.x for w in ws)) / 2
    cy = (min(w.y for w in ws) + max(w.y for w in ws)) / 2
    top.location = (-cx, -cy, -zmin)
