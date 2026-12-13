"""Starlight-style peppermint swirl candy in a clear twist wrapper.
Reference: round hard peppermint 'starlight mint' — ~21 mm disc, ~8 mm thick, 8 red pinwheel wedges with
slight swirl on a white body, wrapped in clear cellophane with both ends twisted into crinkled fans (~70 mm overall)."""
import math, bmesh
import numpy as np
import xk

META = dict(name="Peppermint Swirl Candy", category="Candy & Sweets",
            real_size="21 mm candy, 8 mm thick; wrapper ~70 mm end to end",
            description="Round starlight peppermint with red pinwheel swirl in a clear cellophane wrapper with twisted, crinkled ends.",
            reference="Generic individually wrapped starlight peppermint hard candy (approx. 5 g, 0.8 in diameter)")

R = 0.0105      # candy radius
T = 0.0080      # candy thickness
Z0 = 0.0046     # candy centre height (wrapper film rests on floor)


def swirl_texture(n=512):
    y, x = np.mgrid[0:n, 0:n]
    u = (x + 0.5) / n * 2 - 1
    v = (y + 0.5) / n * 2 - 1
    r = np.sqrt(u * u + v * v)
    a = np.arctan2(v, u) + 0.55 * r          # gentle swirl
    wedge = np.cos(8 * a)                      # 8 wedges
    # wedges taper to a point at the centre, full width at the edge
    width = 0.15 + 0.25 * np.clip(r, 0, 1)
    red = np.clip((wedge - (1 - width * 2)) / 0.08, 0, 1)
    red *= np.clip((r - 0.08) / 0.1, 0, 1)
    white = np.array([0.93, 0.92, 0.90]); rc = np.array([0.72, 0.02, 0.03])
    img = white[None, None, :] * (1 - red[..., None]) + rc[None, None, :] * red[..., None]
    out = np.ones((n, n, 4), np.float32); out[..., :3] = img
    return out


def planar_uv(obj, fn):
    bm = bmesh.new(); bm.from_mesh(obj.data)
    uv = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for l in f.loops:
            l[uv].uv = fn(l.vert.co)
    bm.to_mesh(obj.data); bm.free()


def build():
    # ---------------- candy: disc with fully rounded (pillowed) rim, slightly domed faces
    rr = T / 2 * 0.92
    cx = R - rr
    prof = [(0, -rr - 0.0003)]
    for i in range(1, 9):
        prof.append((cx * i / 8, -rr - 0.0003 * (1 - (i / 8) ** 2)))
    rr = T / 2 * 0.92
    cx = R - rr
    for i in range(1, 24):
        a = -math.pi / 2 + math.pi * i / 24
        prof.append((cx + rr * math.cos(a) * 1.0 + 0.0, rr * math.sin(a) * 1.0))
    for i in range(8, 0, -1):
        prof.append((cx * i / 8, rr + 0.0003 * (1 - (i / 8) ** 2)))
    prof.append((0, rr + 0.0003))
    # fix: make profile monotonic around the rim
    candy_m = xk.image_mat("Peppermint", swirl_texture(), rough=0.12, coat=1.0)
    candy = xk.lathe("Candy", prof, None, segments=96)
    candy.location.z = Z0
    planar_uv(candy, lambda c: (0.5 + c.x / (2 * R * 1.001), 0.5 + c.y / (2 * R * 1.001)))
    xk.assign(candy, candy_m)

    # ---------------- wrapper: one continuous film sleeve along X
    film = xk.mat("Cellophane", (0.95, 0.96, 0.97), rough=0.06, trans=1.0, alpha=0.28, ior=1.47)
    nseg = 48
    bm = bmesh.new()
    xs = np.concatenate([np.linspace(-0.035, -0.0115, 18)[:-1], np.linspace(-0.0115, 0.0115, 16), np.linspace(0.0115, 0.035, 18)[1:]])
    rings = []
    rng = np.random.default_rng(7)
    crinkle_phase = rng.uniform(0, 6.28, 6)
    for x in xs:
        ax = abs(x)
        if ax <= 0.0115:
            # pillow around candy: ellipse-ish, flattening near the edges
            k = math.sqrt(max(0.0, 1 - (ax / 0.0122) ** 2))
            ry = max(0.0013, (R + 0.0011) * k ** 0.35)
            rz = max(0.0013, (T / 2 + 0.0006) * (0.25 + 0.75 * k))
            twist = 0.0
            amp = 0.00008
        elif ax <= 0.0175:
            t = (ax - 0.0115) / 0.006          # gather into the twist
            s = 0.5 - 0.5 * math.cos(math.pi * t)
            ry = (0.0045) * (1 - s) + 0.0014 * s
            rz = (0.0024) * (1 - s) + 0.0013 * s
            twist = 2.2 * s
            amp = 0.0002 + 0.0004 * s
        else:
            t = (ax - 0.0175) / (0.035 - 0.0175)  # flare into crinkled fan
            ry = 0.0014 + 0.0105 * t ** 1.3
            rz = 0.0013 + 0.0022 * t ** 1.5
            twist = 2.2 + 0.9 * t
            amp = 0.0004 + 0.0016 * t
        if x < 0: twist = -twist
        ring = []
        for i in range(nseg):
            a = 2 * math.pi * i / nseg
            # crinkles: pleats from the twist gathering
            pleat = amp * (math.sin(12 * a + twist * 3 + crinkle_phase[0]) + 0.5 * math.sin(19 * a + crinkle_phase[1] + x * 400))
            y = (ry + pleat) * math.cos(a)
            z = (rz + pleat * 0.6) * math.sin(a)
            ca, sa = math.cos(twist), math.sin(twist)
            y, z = y * ca - z * sa, y * sa + z * ca
            # fan ends droop slightly toward the table
            droop = -max(0.0, ax - 0.02) * 0.12
            ring.append(bm.verts.new((x, y, Z0 + z + droop)))
        rings.append(ring)
    for r0, r1 in zip(rings, rings[1:]):
        for i in range(nseg):
            bm.faces.new((r0[i], r0[(i + 1) % nseg], r1[(i + 1) % nseg], r1[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    w = xk.from_bmesh("Wrapper", bm, film)
    xk.solidify(w, 0.00006)
    # heat-sealed back seam: thin overlapping strip running underneath along the wrapper
    seam = xk.prim("cube", "Seam", film, loc=(0, 0, Z0 - T / 2 - 0.00055), scale=(0.0115, 0.0012, 0.00004))
    # sit on Z=0
    import bpy
    bpy.context.view_layer.update()
    mn = min((o.matrix_world @ v.co).z for o in (w,) for v in o.data.vertices)
    for o in (candy, w, seam):
        o.location.z -= mn - 0.00006
