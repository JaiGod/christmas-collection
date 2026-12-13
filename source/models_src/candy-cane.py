"""Peppermint candy cane lying on its side.
Reference: classic 5.5 in (140 mm) boxed peppermint candy cane, ~8.5 mm thick, white pulled-sugar body
with three wide red helical stripes, each flanked by a thin red pinstripe, hook ~45 mm across."""
import math, bmesh
import numpy as np
import xk

META = dict(name="Peppermint Candy Cane", category="Sweets",
            real_size="140 mm long, 8.5 mm diameter, hook 46 mm wide",
            description="Pulled-sugar peppermint candy cane with helical wide and pinstripe red stripes, lying on its side.",
            reference="Standard 12-pack peppermint candy cane (approx. 5.5 in long, 3/8 in thick); stripes twisted at roughly one turn per 32 mm")

R = 0.00425          # tube radius
PITCH = 0.032        # one full helical turn per 32 mm


def path_points(step=0.0008):
    """Planar centreline in XY: straight shank then a 190 deg hook."""
    shank = 0.092
    hr = 0.0188      # hook centreline radius
    pts = []
    n = int(shank / step)
    for i in range(n + 1):
        pts.append((0.0, i * shank / n))
    # hook: arc centred at (hr, shank), from angle 180 -> -10 deg (clockwise over the top)
    arc = math.radians(195)
    m = int(arc * hr / step)
    for i in range(1, m + 1):
        a = math.pi - arc * i / m
        pts.append((hr + hr * math.cos(a), shank + hr * math.sin(a)))
    return pts


def sweep(name, pts2d, radius, m, seg=40):
    """Tube along planar path; UV u = around, v = along arc length (metres scaled to 0..1)."""
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    # arc length
    s = [0.0]
    for a, b in zip(pts2d, pts2d[1:]):
        s.append(s[-1] + math.dist(a, b))
    L = s[-1]
    rings = []
    N = len(pts2d)
    endcap = 0.0022
    for i, p in enumerate(pts2d):
        a = pts2d[max(i - 1, 0)]; b = pts2d[min(i + 1, N - 1)]
        tx, ty = b[0] - a[0], b[1] - a[1]
        tl = math.hypot(tx, ty); tx /= tl; ty /= tl
        nx, ny = -ty, tx            # in-plane normal; binormal is +Z
        # slightly rounded, snapped-looking ends
        d = min(s[i], L - s[i])
        r = radius
        if d < endcap:
            k = d / endcap
            r = radius * (0.55 + 0.45 * math.sqrt(max(0.0, 1 - (1 - k) ** 2)))
        ring = []
        for j in range(seg):
            th = 2 * math.pi * j / seg
            ring.append(bm.verts.new((p[0] + r * math.cos(th) * nx, p[1] + r * math.cos(th) * ny, r * math.sin(th))))
        rings.append(ring)
    for i in range(N - 1):
        for j in range(seg):
            j1 = (j + 1) % seg
            f = bm.faces.new((rings[i][j], rings[i][j1], rings[i + 1][j1], rings[i + 1][j]))
            uvs = [(j / seg, s[i] / L), ((j + 1) / seg, s[i] / L), ((j + 1) / seg, s[i + 1] / L), (j / seg, s[i + 1] / L)]
            for lp, t in zip(f.loops, uvs):
                lp[uv].uv = t
    # end caps (flat-ish snapped ends, fan to centre)
    for idx in (0, N - 1):
        c = bm.verts.new((pts2d[idx][0], pts2d[idx][1], 0.0))
        ring = rings[idx]
        for j in range(seg):
            j1 = (j + 1) % seg
            vs = (ring[j], ring[j1], c) if idx == N - 1 else (ring[j1], ring[j], c)
            f = bm.faces.new(vs)
            v = s[idx] / L
            for lp in f.loops:
                lp[uv].uv = (0.5, v)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m), L


def stripe_texture(L, W=512, H=4096):
    u = (np.arange(W) + 0.5) / W
    v = (np.arange(H) + 0.5) / H
    U, V = np.meshgrid(u, v)
    phase = (U - V * L / PITCH) % 1.0
    p3 = (phase * 3.0) % 1.0          # three-fold repeat around the cane
    aa = 1.5 / W * 3

    def band(c, w):
        d = np.abs(((p3 - c + 0.5) % 1.0) - 0.5)
        return np.clip((w / 2 - d) / aa + 0.5, 0, 1)
    red = np.maximum.reduce([band(0.20, 0.36), band(0.47, 0.045), band(0.93, 0.045)])
    white = np.array([0.93, 0.92, 0.89]); redc = np.array([0.62, 0.012, 0.02])
    col = white[None, None, :] * (1 - red[..., None]) + redc[None, None, :] * red[..., None]
    # faint pulled-sugar streaks along the twist in the white
    streak = 0.035 * np.sin(phase * 2 * np.pi * 23.0)
    col = np.clip(col * (1 + streak[..., None] * (1 - red[..., None])), 0, 1)
    rgba = np.ones((H, W, 4), np.float32); rgba[..., :3] = col
    return rgba


def build():
    pts = path_points()
    # first pass to get length (cheap)
    s = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
    tex = stripe_texture(s)
    m = xk.image_mat("Peppermint stripes", tex, rough=0.18, coat=0.6)
    o, L = sweep("CandyCane", pts, R, m)
    # centre on X/Y, rest on Z=0
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    cx = (min(xs) + max(xs)) / 2; cy = (min(ys) + max(ys) + 2 * R) / 2
    for v in o.data.vertices:
        v.co.x -= cx; v.co.y -= cy; v.co.z += R
    o.rotation_euler = (0, 0, math.radians(-30))
