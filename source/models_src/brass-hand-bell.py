"""Brass school / hand bell with turned hardwood handle and hanging iron clapper.
Reference: traditional schoolmaster's hand bell (typ. ~7-8 in tall, ~4 in mouth) - cast brass body with thick
sound bow at the lip, turned rings, brass ferrule, turned beech/walnut handle with knob; clapper on a staple."""
import math, bmesh
import numpy as np
import bpy
import xk

META = dict(name="Brass Hand Bell", category="Bells", real_size="approx. 220 mm tall, 105 mm mouth diameter",
            description="Cast brass hand bell with thick sound-bow lip, turned decorative rings, brass ferrule, "
                        "turned walnut handle and an iron ball clapper hung from a staple inside the crown.",
            reference="Traditional brass schoolmaster's hand bell with wooden handle (approx. 7-8 in x 4 in)")


def cyl_uv(o, zmin, zmax, ru=1.0):
    me = o.data
    uv = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        us = []
        for li in poly.loop_indices:
            v = me.vertices[me.loops[li].vertex_index].co
            us.append((math.atan2(v.y, v.x) / (2 * math.pi)) % 1.0)
        # fix seam wrap
        if max(us) - min(us) > 0.5:
            us = [u + 1 if u < 0.5 else u for u in us]
        for li, u in zip(poly.loop_indices, us):
            v = me.vertices[me.loops[li].vertex_index].co
            uv.data[li].uv = (u * ru, (v.z - zmin) / (zmax - zmin))


def wood_texture(n=512):
    rng = np.random.default_rng(7)
    u = np.linspace(0, 1, n)[None, :]
    v = np.linspace(0, 1, n)[:, None]
    # low-frequency wobble so grain lines drift along the length
    wob = np.zeros((n, 1))
    for k in range(1, 5):
        wob += rng.uniform(-1, 1) * 0.02 / k * np.sin(2 * np.pi * (k * v + rng.uniform()))
    g = np.sin(2 * np.pi * (u * 9 + wob * 9 + 0.15 * np.sin(2 * np.pi * v * 2)))
    fine = rng.normal(0, 1, (1, n)).repeat(n, 0)
    fine = np.convolve(fine[0], np.ones(3) / 3, mode='same')[None, :].repeat(n, 0)
    t = 0.5 + 0.5 * g
    t = np.clip(t ** 3 * 0.7 + 0.08 * fine, 0, 1)
    base = np.array([0.20, 0.095, 0.045]); dark = np.array([0.075, 0.032, 0.015])
    rgb = base[None, None, :] * (1 - t[..., None]) + dark[None, None, :] * t[..., None]
    a = np.ones((n, n, 1))
    return np.concatenate([rgb, a], -1).astype(np.float32)


def build():
    brass = xk.mat("Cast brass", (0.80, 0.60, 0.29), rough=0.25, metal=1.0)
    brass_in = xk.mat("Cast brass inside", (0.62, 0.44, 0.2), rough=0.5, metal=1.0)
    iron = xk.mat("Black iron", (0.06, 0.055, 0.05), rough=0.55, metal=0.85)
    wood = xk.image_mat("Turned walnut", wood_texture(), rough=0.35, coat=0.4)
    mm = 0.001

    # ---- bell body: outer profile up, crown, inner profile down (closed solid of revolution)
    outer = [(52.5, 0.6), (52.6, 1.6), (52.3, 3.2), (50.8, 7.0), (49.4, 10.0), (49.9, 11.0), (49.9, 12.2), (48.6, 13.2),
             (45.0, 19.0), (40.5, 28), (36.5, 39), (33.5, 51), (31.6, 62), (30.6, 72), (30.2, 80),
             (30.7, 82), (30.7, 83.4), (29.8, 84.4), (29.3, 90), (28.0, 95), (25.5, 99.0), (21.0, 102.3),
             (14.0, 104.4), (6.0, 105.3), (0.0, 105.5)]
    inner = [(0, 101.5), (6.0, 101.3), (13.0, 100.4), (19.0, 98.4), (23.0, 95.2), (25.3, 91), (26.6, 85), (27.4, 78),
             (28.2, 70), (29.4, 60), (31.4, 49), (34.4, 37), (38.4, 26), (42.6, 17), (45.6, 10), (46.6, 5), (46.8, 1.5), (46.6, 0.5)]
    lip = [(47.4, 0.0), (51.8, 0.0)]
    prof = inner + lip + outer
    prof = [(r * mm, z * mm) for r, z in prof]
    body = xk.lathe("BellBody", prof, brass, segments=96)
    # inside faces darker/rougher (unpolished casting)
    body.data.materials.append(brass_in)
    ni = len(inner)
    for p in body.data.polygons:
        c = p.center
        r = math.hypot(c.x, c.y)
        # inner surface faces point inward/downward: test against interpolated inner radius
        if p.normal.x * c.x + p.normal.y * c.y < 0 or (p.normal.z < -0.5 and c.z > 0.01):
            p.material_index = 1

    # ---- crown boss, ferrule, handle
    z0 = 105.0
    boss = xk.lathe("CrownBoss", [(r * mm, z * mm) for r, z in
                    [(0, z0 - 1), (12.5, z0 - 1), (12.5, z0 + 1.5), (11.0, z0 + 3.2), (0, z0 + 3.2)]], brass, segments=64)
    xk.bevel(boss, 0.0005, 2, 30)
    zf = z0 + 3.2
    ferrule = xk.lathe("Ferrule", [(r * mm, z * mm) for r, z in
                       [(0, zf), (12.0, zf), (12.4, zf + 1.2), (12.4, zf + 2.4), (11.4, zf + 3.2), (11.2, zf + 11),
                        (12.0, zf + 11.8), (12.0, zf + 13.0), (11.0, zf + 13.6), (0, zf + 13.6)]], brass, segments=64)
    zh = zf + 13.6
    hp = [(0, zh), (10.6, zh), (11.2, zh + 1.5), (13.6, zh + 4), (14.2, zh + 6), (13.6, zh + 8), (11.0, zh + 10),
          (10.0, zh + 14), (10.6, zh + 22), (12.8, zh + 34), (14.2, zh + 46), (14.4, zh + 52), (13.8, zh + 58),
          (11.6, zh + 66), (9.6, zh + 71), (9.4, zh + 73), (11.5, zh + 76), (15.0, zh + 80), (16.4, zh + 85),
          (16.0, zh + 89), (14.0, zh + 93), (10.0, zh + 96), (5.0, zh + 97.6), (0, zh + 98)]
    handle = xk.lathe("Handle", [(r * mm, z * mm) for r, z in hp], wood, segments=64)
    cyl_uv(handle, zh * mm, (zh + 98) * mm)

    # ---- clapper: staple in crown, iron rod, ball (hangs at rest with ball inside the sound bow)
    zi = 101.5
    staple = xk.prim("torus", "ClapperStaple", iron, loc=(0, 0, (zi - 4.0) * mm), rot=(math.pi / 2, 0, 0),
                     major_radius=3.2 * mm, minor_radius=1.2 * mm, major_segments=24, minor_segments=8)
    eye = xk.prim("torus", "ClapperEye", iron, loc=(0, 0, (zi - 8.6) * mm), rot=(math.pi / 2, 0, math.pi / 2),
                  major_radius=3.0 * mm, minor_radius=1.3 * mm, major_segments=24, minor_segments=8)
    rod = xk.lathe("ClapperRod", [(r * mm, z * mm) for r, z in
                   [(0, 21), (2.6, 21), (2.2, 40), (2.0, 80), (2.6, 88.5), (0, 88.5)]], iron, segments=20)
    ball = xk.prim("uv_sphere", "ClapperBall", iron, loc=(0, 0, 15.5 * mm), radius=9.0 * mm, segments=32, ring_count=16)
