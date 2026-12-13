"""Round velvet Christmas tree skirt lying on the floor: 48 in (122 cm) overall, red velveteen with a
5 in centre hole and a back slit, soft radial folds from bunched fabric, white faux-fur trim sewn round the hem.
Reference: common 48 in velveteen tree skirts with faux-fur trim (e.g. Northlight / Kurt Adler)."""
import math, bmesh
import numpy as np
import xk

META = dict(name="Velvet Tree Skirt", category="Tree Decor",
            real_size="125 cm overall diameter (48 in skirt + fur roll), 13 cm centre hole, 7 cm wide fur trim",
            description="Round red velveteen tree skirt laid on the floor with soft folds, a centre opening for "
                        "the trunk, a back slit to wrap it round the stand, and a plush white faux-fur hem.",
            reference="Standard 48 in velveteen Christmas tree skirts with white faux-fur trim (retail examples "
                      "from Northlight, Kurt Adler, National Tree Co.)")

R_IN = 0.065          # centre hole radius
R_OUT = 0.585         # velvet edge (fur centre line)
T = 0.003             # velvet + backing thickness
SLIT = math.radians(90)   # slit at the back (+Y)
GAP0, GAP1 = math.radians(0.6), math.radians(2.2)   # slit opening (inner, outer)

rng = np.random.default_rng(7)
NF = 11
F_ANG = rng.uniform(0, 2 * math.pi, NF)
F_H = rng.uniform(0.012, 0.028, NF)
F_W = rng.uniform(0.035, 0.07, NF)
F_R0 = rng.uniform(0.12, 0.3, NF)

def fold(phi, r):
    """height of the fabric's top above its flat-lying level (array-safe)."""
    z = np.zeros_like(phi * r)
    for a, h, w, r0 in zip(F_ANG, F_H, F_W, F_R0):
        d = np.angle(np.exp(1j * (phi - a)))           # wrapped angular distance
        s = np.clip((r - r0) / (R_OUT - r0), 0, 1)
        s = s * s * (3 - 2 * s)
        wr = w * (0.6 + 0.6 * r / R_OUT) * (R_OUT / np.maximum(r, 0.1)) ** 0.5
        z = z + h * s * np.exp(-(d / wr) ** 2)
    # the skirt rises gently over the hidden stand near the opening
    z = z + 0.012 * np.exp(-((r - R_IN) / 0.09) ** 2)
    # fabric near the slit lies flat
    ds = np.abs(np.angle(np.exp(1j * (phi - SLIT))))
    return z * np.clip(ds / 0.12, 0, 1)

def grid(name, P, UV, m, close_u=False):
    """P: (nv, nu, 3), UV: (nv, nu, 2) -> quad mesh."""
    nv, nu = P.shape[:2]
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    V = [[bm.verts.new(tuple(P[i, j])) for j in range(nu)] for i in range(nv)]
    ncu = nu if close_u else nu - 1
    for i in range(nv - 1):
        for j in range(ncu):
            j2 = (j + 1) % nu
            f = bm.faces.new((V[i][j], V[i][j2], V[i + 1][j2], V[i + 1][j]))
            for lp, (a, b) in zip(f.loops, ((i, j), (i, j2), (i + 1, j2), (i + 1, j))):
                uv = UV[a, b].copy()
                if close_u and j2 == 0 and b == 0: uv[0] = 1.0
                lp[uvl].uv = uv
    return bm, V

def velvet_img():
    W = 1024
    y, x = np.mgrid[0:W, 0:W] / W
    n = np.zeros((W, W), np.float32)
    for k in range(6):       # crushed-nap variation
        f = 3 + k * 4
        n += np.sin(x * f * 6.28 + rng.uniform(0, 6) + 1.3 * np.sin(y * f * 4 + rng.uniform(0, 6))) / (k + 2)
    n = (n - n.min()) / (n.max() - n.min())
    n = n * 0.18 + rng.random((W, W)) * 0.05
    img = np.ones((W, W, 4), np.float32)
    base = np.array([0.31, 0.014, 0.024])
    for c in range(3): img[..., c] = base[c] * (0.85 + n)
    # top-stitched hem line 3 cm inside the edge (gold thread)
    r = np.hypot(x - 0.5, y - 0.5) * 2 * (R_OUT + 0.01)
    ang = np.arctan2(y - 0.5, x - 0.5)
    dash = (np.sin(ang * 1100) > -0.2)
    line = (np.abs(r - (R_OUT - 0.032)) < 0.0013) & dash
    for c, v in enumerate((0.62, 0.45, 0.14)): img[..., c] = np.where(line, v, img[..., c])
    return img

def fur_img():
    W, H = 2048, 128
    img = np.ones((H, W, 4), np.float32)
    n = rng.random((H, W)) * 0.12 + np.repeat(rng.random((H // 4, W // 4)), 4, 0).repeat(4, 1) * 0.08
    for c, v in enumerate((0.86, 0.85, 0.82)): img[..., c] = v * (0.9 + n)
    return img

def build():
    vmat = xk.image_mat("Velveteen red", velvet_img(), rough=0.72)
    b = vmat.node_tree.nodes.get("Principled BSDF")
    b.inputs["Sheen Weight"].default_value = 0.3
    b.inputs["Sheen Tint"].default_value = (0.75, 0.06, 0.08, 1.0)
    b.inputs["Specular IOR Level"].default_value = 0.12
    b.inputs["Sheen Roughness"].default_value = 0.35
    back = xk.mat("Felt backing", (0.2, 0.012, 0.016), rough=0.9)
    fmat = xk.image_mat("Faux fur white", fur_img(), rough=0.95)
    fb = fmat.node_tree.nodes.get("Principled BSDF")
    fb.inputs["Sheen Weight"].default_value = 1.0

    # ---------------- velvet body: open ring from one slit edge to the other ----
    NU, NV = 500, 44
    rr = R_IN + (R_OUT + 0.012 - R_IN) * (np.linspace(0, 1, NV) ** 1.15)
    t = np.linspace(0, 1, NU)
    P = np.zeros((NV, NU, 3)); UV = np.zeros((NV, NU, 2))
    for i, r in enumerate(rr):
        gap = GAP0 + (GAP1 - GAP0) * (r - R_IN) / (R_OUT - R_IN)
        phi = SLIT + gap / 2 + t * (2 * math.pi - gap)
        tuck = np.clip((r - (R_OUT - 0.02)) / 0.025, 0, 1)      # edge tucked up into the fur roll
        z = T + fold(phi, r) + 0.005 * tuck * tuck * (3 - 2 * tuck)
        P[i, :, 0] = r * np.cos(phi); P[i, :, 1] = r * np.sin(phi); P[i, :, 2] = z
        UV[i, :, 0] = 0.5 + P[i, :, 0] / (2 * (R_OUT + 0.01)); UV[i, :, 1] = 0.5 + P[i, :, 1] / (2 * (R_OUT + 0.01))
    bm, V = grid("Skirt", P, UV, vmat)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        if f.normal.z < 0: f.normal_flip()
    sk = xk.from_bmesh("Skirt", bm, vmat)
    sk.data.materials.append(back)
    md = sk.modifiers.new("Solid", 'SOLIDIFY'); md.thickness = T; md.offset = -1
    md.material_offset = 1; md.material_offset_rim = 1; md.use_even_offset = True

    # ---------------- faux-fur hem roll ----
    NF_U, NF_C = 760, 20
    gap = GAP1 + 0.004
    phi = SLIT + gap / 2 + np.linspace(0, 1, NF_U) * (2 * math.pi - gap)
    zb = fold(phi, R_OUT)                      # fabric lift at the hem
    HW, HH = 0.034, 0.0165
    th = np.linspace(0, 2 * math.pi, NF_C, endpoint=False)
    # clumpy pile: low-frequency lumps + fine tufts
    lump = np.zeros((NF_U, NF_C))
    for k in range(5):
        fu, fc = rng.integers(40, 220), rng.integers(2, 6)
        lump += np.sin(np.linspace(0, fu, NF_U)[:, None] * 2 * math.pi / 40 + rng.uniform(0, 6)) * \
                np.sin(th[None, :] * fc + rng.uniform(0, 6)) / (k + 1)
    lump = lump / np.abs(lump).max() * 0.0035 + rng.normal(0, 0.0009, (NF_U, NF_C))
    end_taper = np.clip(np.minimum(np.arange(NF_U), NF_U - 1 - np.arange(NF_U)) / 14.0, 0, 1)
    end_taper = np.sqrt(end_taper) * 0.75 + 0.25
    PF = np.zeros((NF_U, NF_C, 3)); UVF = np.zeros((NF_U, NF_C, 2))
    for i in range(NF_U):
        cr = R_OUT + 0.004
        cz = zb[i] + HH * end_taper[i] + 0.0002
        ro = np.array([math.cos(phi[i]), math.sin(phi[i])])
        for j, a in enumerate(th):
            k = end_taper[i]
            dr = (HW * k + lump[i, j]) * math.cos(a)
            dz = (HH * k + lump[i, j] * 0.8) * math.sin(a)
            if math.sin(a) < 0: dz = max(dz, -cz + 0.0002)      # flat underside on the floor
            PF[i, j] = (ro[0] * (cr + dr), ro[1] * (cr + dr), cz + dz)
            UVF[i, j] = (i / (NF_U - 1), j / NF_C)
    bm, V = grid("Fur", PF, UVF, fmat, close_u=True)
    for row in (0, NF_U - 1):
        c = PF[row].mean(0)
        pv = bm.verts.new(tuple(c))
        for j in range(NF_C):
            bm.faces.new((V[row][j], V[row][(j + 1) % NF_C], pv))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    xk.from_bmesh("FurTrim", bm, fmat)
