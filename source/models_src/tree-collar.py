"""Woven rattan Christmas tree collar: tapered ring of 60 round-reed stakes with flat-oval cane weavers
in plain over-under weave, finished with cane-wrapped rolled rims top and bottom.
Reference: rattan/wicker tree collars (e.g. 24-26 in top, ~28 in base, 10-11 in tall)."""
import math, bmesh
import numpy as np
import xk

META = dict(name="Woven Rattan Tree Collar", category="Tree Decor",
            real_size="61 cm top diameter, 68 cm base diameter, 26 cm tall",
            description="Hand-woven natural rattan tree collar: 60 vertical round-reed stakes, flat cane weavers in alternating over-under rows, and spiral cane-wrapped rims; tapers outward to sit over a tree stand.",
            reference="Common rattan/wicker Christmas tree collars (24 in top opening, ~27 in base, 10 in tall)")
# ---- local loft helper (grid mesh with UVs) ----
def loft(name, rows, uvs, m=None, close_u=True, close_v=False, pole_end=None, pole_uv=None, smooth=True):
    """rows: list of lists of 3-tuples (same length). uvs: same shape list of (u,v).
    close_u: wrap around each row. close_v: connect last row to first. pole_end: point closing the last row."""
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    nr = len(rows); nc = len(rows[0])
    V = [[bm.verts.new(p) for p in r] for r in rows]
    ncu = nc if close_u else nc - 1
    nrv = nr if close_v else nr - 1
    for i in range(nrv):
        i2 = (i + 1) % nr
        for j in range(ncu):
            j2 = (j + 1) % nc
            f = bm.faces.new((V[i][j], V[i][j2], V[i2][j2], V[i2][j]))
            uj2 = uvs[i][j2][0]; uj = uvs[i][j][0]
            if close_u and j2 == 0: uj2 = uvs[i][nc - 1][0] + (uvs[i][nc - 1][0] - uvs[i][nc - 2][0])
            vi2 = uvs[i2][j][1]
            if close_v and i2 == 0: vi2 = uvs[nr - 1][j][1] + (uvs[nr - 1][j][1] - uvs[nr - 2][j][1])
            for lp, uv in zip(f.loops, ((uj, uvs[i][j][1]), (uj2, uvs[i][j2][1]), (uj2, vi2), (uj, vi2))):
                lp[uvl].uv = uv
    if pole_end is not None:
        pv = bm.verts.new(pole_end); last = V[-1]
        for j in range(ncu):
            j2 = (j + 1) % nc
            f = bm.faces.new((last[j], last[j2], pv))
            uj2 = uvs[-1][j2][0] if not (close_u and j2 == 0) else uvs[-1][nc-1][0] + (uvs[-1][nc-1][0] - uvs[-1][nc-2][0])
            for lp, uv in zip(f.loops, ((uvs[-1][j][0], uvs[-1][j][1]), (uj2, uvs[-1][j][1]), ((uvs[-1][j][0] + uj2) / 2, pole_uv))):
                lp[uvl].uv = uv
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m, smooth)

H = 0.26; R_TOP = 0.300; R_BOT = 0.336
NST = 60

def radius_at(z):
    k = z / H
    return R_BOT + (R_TOP - R_BOT) * k + 0.006 * math.sin(math.pi * k)   # slight belly

def rattan_img():
    rng = np.random.default_rng(11)
    W, Hh, NB = 512, 256, 8
    img = np.zeros((Hh, W, 4), np.float32)
    base = np.array([0.62, 0.42, 0.22], np.float32)
    for b in range(NB):
        tone = base * (0.82 + 0.3 * rng.random()) * np.array([1, 0.97 + 0.06 * rng.random(), 0.9 + 0.2 * rng.random()])
        band = np.ones((Hh // NB, W, 3), np.float32) * tone
        # longitudinal fibres + nodes
        fib = rng.random((Hh // NB, 1)) * 0.18
        streak = 1 - fib * (0.5 + 0.5 * np.sin(np.linspace(0, 6 * math.pi, W)[None, :] * (1 + rng.random((Hh // NB, 1)))))
        band *= streak[..., None]
        for _ in range(3):
            x = rng.integers(0, W); band[:, max(0, x - 3):x + 3] *= 0.8
        img[b * (Hh // NB):(b + 1) * (Hh // NB), :, :3] = band
    img[..., :3] *= (0.94 + 0.06 * rng.random((Hh, W)))[..., None]
    img[..., 3] = 1
    return img

def build():
    rat = xk.image_mat("Rattan", rattan_img(), rough=0.5, coat=0.15)
    RIM = 0.0095
    z0, z1 = 2 * RIM, H - 2 * RIM          # woven zone between rims
    # ---- stakes (round reed, 5 mm)
    SR = 0.0025
    rows, uvs = [], []
    sk_bm = None
    for k in range(NST):
        a = 2 * math.pi * k / NST
        nz = 12; rows = []; uvs = []
        for i in range(nz + 1):
            z = RIM + (H - 2 * RIM) * i / nz
            r = radius_at(z)
            c = (r * math.cos(a), r * math.sin(a), z)
            row, uvr = [], []
            for j in range(6):
                t = 2 * math.pi * j / 6
                rr = (math.cos(t) * SR, math.sin(t) * SR)
                row.append((c[0] + rr[0] * math.cos(a) - rr[1] * math.sin(a), c[1] + rr[0] * math.sin(a) + rr[1] * math.cos(a), z))
                uvr.append((z * 4, (k % 8 + 0.2 + 0.6 * j / 6) / 8))
            rows.append(row); uvs.append(uvr)
        loft("Stake %02d" % k, rows, uvs, rat)
    # ---- weavers: flat-oval cane passing in front of / behind alternate stakes, alternating per row
    WH, WT = 0.0043, 0.0015          # half height, half thickness
    AMP = SR + WT
    nrow = int((z1 - z0) / (2 * WH + 0.0004))
    pitch = (z1 - z0) / nrow
    NU = NST * 3
    for i in range(nrow):
        zc = z0 + pitch * (i + 0.5)
        rows, uvs = [], []
        for u in range(NU):
            th = 2 * math.pi * u / NU
            off = AMP * math.cos(NST / 2 * th + math.pi * i)
            r = radius_at(zc) + off
            row, uvr = [], []
            for j in range(8):
                t = 2 * math.pi * j / 8
                dr = WT * math.cos(t); dz = WH * math.sin(t) * (1 - 0.1 * abs(math.cos(t)))
                row.append(((r + dr) * math.cos(th), (r + dr) * math.sin(th), zc + dz))
                uvr.append((th / (2 * math.pi) * 12, ((i * 3) % 8 + 0.15 + 0.7 * j / 8) / 8))
            rows.append(row); uvs.append(uvr)
        # transpose so the ring direction is u (wrapping), cross-section is v (wrapping)
        R2 = [[rows[u][j] for u in range(NU)] for j in range(8)]
        U2 = [[uvs[u][j] for u in range(NU)] for j in range(8)]
        loft("Weaver %02d" % i, R2, U2, rat, close_v=True)
    # ---- rolled rims: thick reed hoop wrapped with a spiral cane binding (ridges modelled)
    for name, zc in (("Bottom rim", RIM), ("Top rim", H - RIM)):
        NU = 480; NC = 14; WR = 150  # wraps around the hoop
        rows, uvs = [], []
        for j in range(NC):
            t = 2 * math.pi * j / NC
            row, uvr = [], []
            for u in range(NU):
                th = 2 * math.pi * u / NU
                ph = WR * th - t
                rr = RIM * (1 + 0.09 * abs(math.sin(ph / 2)) ** 0.5 - 0.045)
                r = radius_at(zc) + rr * math.cos(t)
                row.append((r * math.cos(th), r * math.sin(th), zc + rr * math.sin(t)))
                uvr.append((u / NU * WR * 0.25, (5 + 0.2 + 0.6 * j / NC) / 8))
            rows.append(row); uvs.append(uvr)
        loft(name, rows, uvs, rat, close_v=True)
