"""Sisal bottlebrush Christmas tree on a turned wooden spool base, with white snow flocking on the tips.
Construction: dyed sisal fibres are clamped between two twisted wires, so every fibre radiates from the
spiral wire core; the brush is then sheared into a cone. The wire core runs down into a hole drilled in a
small turned wood base and pokes out of the top."""
import math, bpy
import numpy as np
import xk

META = dict(name="Sisal Bottlebrush Tree", category="Trees & Greenery",
            real_size="30 cm tall, 13 cm wide brush, 7 cm turned base",
            description="Green dyed-sisal bottlebrush tree: thousands of fibres radiating from a twisted wire core, "
                        "trimmed to a cone, white flocked tips, on a turned beech spool base.",
            reference="Vintage/Creative Co-Op style sisal bottle brush trees with wood base (6 in round x 12 in tall class)")


def _vcol_mat(name, rough=0.85, sheen=0.4):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; b = nt.nodes.get("Principled BSDF")
    a = nt.nodes.new("ShaderNodeVertexColor"); a.layer_name = "Color"
    nt.links.new(a.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = rough
    b.inputs["Sheen Weight"].default_value = sheen
    return m


def _mesh(name, verts, faces, m=None, cols=None, uvs=None, smooth=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts.tolist() if hasattr(verts, "tolist") else verts, [], faces)
    me.update()
    if cols is not None:
        ca = me.color_attributes.new("Color", 'FLOAT_COLOR', 'POINT')
        ca.data.foreach_set("color", np.ascontiguousarray(cols, dtype=np.float32).ravel())
    if uvs is not None:
        uv = me.uv_layers.new(name="UVMap")
        li = np.zeros(len(me.loops), dtype=np.int32); me.loops.foreach_get("vertex_index", li)
        uv.data.foreach_set("uv", np.ascontiguousarray(uvs[li], dtype=np.float32).ravel())
    o = xk.link(bpy.data.objects.new(name, me))
    if smooth:
        for p in me.polygons: p.use_smooth = True
    if m: xk.assign(o, m)
    return o


def _lathe_uv(name, prof, m, seg=96):
    """Lathe with UVs (u around, v along profile length) so a wood-grain image wraps correctly.
    Seam column duplicated."""
    prof = np.array(prof, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]; v = d / d[-1]
    verts, uvs = [], []
    for j, (r, z) in enumerate(prof):
        for i in range(seg + 1):
            a = 2 * math.pi * i / seg
            verts.append((r * math.cos(a), r * math.sin(a), z)); uvs.append((i / seg, v[j]))
    faces = []
    W = seg + 1
    for j in range(len(prof) - 1):
        for i in range(seg):
            faces.append((j * W + i, j * W + i + 1, (j + 1) * W + i + 1, (j + 1) * W + i))
    o = _mesh(name, np.array(verts), faces, m, uvs=np.array(uvs))
    # weld seam so normals are smooth
    import bmesh
    bm = bmesh.new(); bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(o.data); bm.free()
    return o


def _wood_tex(w=512, h=256, seed=3):
    """Spindle-turned beech: grain runs along the axis (v), with soft growth streaks and fine pores."""
    rng = np.random.default_rng(seed)
    u = np.linspace(0, 1, w)
    streak = np.zeros(w)
    for f, a in ((7, 0.35), (19, 0.2), (53, 0.12), (131, 0.06)):
        streak += a * np.sin(2 * math.pi * (u * f + rng.random()))
    streak = (streak - streak.min()) / (np.ptp(streak) + 1e-9)
    img = np.zeros((h, w, 4), np.float32)
    base = np.array([0.62, 0.42, 0.24]); dark = np.array([0.45, 0.28, 0.14])
    k = streak[None, :] ** 1.6 + 0.08 * rng.standard_normal((h, w)) * 0.5
    k = np.clip(k, 0, 1)
    img[..., :3] = base * (1 - k[..., None]) + dark * k[..., None]
    pores = rng.random((h, w)) < 0.01
    img[pores, :3] *= 0.75
    img[..., 3] = 1
    return img


def build():
    rng = np.random.default_rng(11)
    # ---------------- turned spool base (beech, clear satin)
    wood = xk.image_mat("Turned beech", _wood_tex(), rough=0.45, coat=0.2)
    BH = 0.055
    prof = [(0.0, 0.0), (0.030, 0.0), (0.0335, 0.0012), (0.035, 0.004), (0.035, 0.009), (0.0335, 0.012),   # foot bead
            (0.026, 0.017), (0.0205, 0.024), (0.0185, 0.031), (0.0195, 0.037),                              # cove waist
            (0.0235, 0.041), (0.0255, 0.0445), (0.0255, 0.048), (0.0235, 0.051), (0.018, 0.053),           # upper bead
            (0.0125, BH), (0.0028, BH), (0.0028, BH - 0.025), (0.0, BH - 0.025)]                          # drilled hole
    _lathe_uv("Base", prof, wood)
    felt = xk.mat("Felt pad", (0.05, 0.12, 0.05), rough=1.0, sheen=0.6)
    xk.prim("cylinder", "Felt", felt, loc=(0, 0, -0.0006), radius=0.03, depth=0.0012, vertices=48)

    # ---------------- twisted double wire core
    wire = xk.mat("Galvanised wire", (0.55, 0.55, 0.52), rough=0.35, metal=1.0)
    z0, z1 = BH - 0.024, 0.300
    for s in (0, math.pi):
        pts = [(0.0011 * math.cos(s + t * 1.6), 0.0011 * math.sin(s + t * 1.6), z0 + (z1 - z0) * t / 90)
               for t in range(0, 91, 3)]
        xk.tube(f"Wire_core{int(s)}", pts, 0.0008, wire, res=2, bevel_res=1)

    # ---------------- sisal fibres radiating from the core, sheared into a cone
    zb, zt = BH + 0.010, z1 - 0.004
    N = 7200
    z = np.sort(zb + (zt - zb) * rng.random(N))
    a = (np.arange(N) * 2.39996 + rng.normal(0, 0.15, N))               # dense helical clamping
    hfrac = (z - zb) / (zt - zb)
    R = 0.064 * (1 - hfrac) ** 1.04 + 0.004                              # sheared cone
    R *= 1 + 0.05 * rng.standard_normal(N)
    R = np.clip(R, 0.003, None)
    elev = rng.normal(-0.05, 0.12, N)                                    # fibres splay a little up/down
    droop = rng.uniform(0.04, 0.12, N)
    fr = 0.00050                                                         # fibre radius (sisal ~0.2-0.4 mm)
    ts = np.array([0.0, 0.45, 0.85])
    nv = 3 * len(ts) + 1
    V = np.zeros((N, nv, 3)); C = np.zeros((N, nv, 4)); C[..., 3] = 1
    dirx, diry = np.cos(a), np.sin(a)
    perp = np.stack([-diry, dirx, np.zeros(N)], 1)
    up = np.array([0, 0, 1.0])
    green = np.array([0.008, 0.050, 0.016]); green2 = np.array([0.018, 0.075, 0.014])
    tone = rng.random(N)
    fcol = green * (1 - tone[:, None]) + green2 * tone[:, None]
    fcol *= rng.uniform(0.75, 1.15, N)[:, None]
    snow = np.array([0.88, 0.89, 0.88])
    flock = (rng.random(N) < 0.42) * rng.uniform(0.7, 1.0, N)            # snow flocking on tips
    flock *= np.clip(0.6 + 0.6 * hfrac + 0.2 * (elev > 0), 0, 1)
    def pos(t):
        rr = 0.0012 + (R - 0.0012) * t
        zz = z + rr * elev - droop * R * t ** 2
        crimp = 0.0012 * np.sin(t * 7 + a * 3) * t
        return np.stack([rr * dirx, rr * diry, zz], 1) + perp * crimp[:, None]
    for k, t in enumerate(ts):
        c = pos(t)
        rad = fr * (1.0 - 0.3 * t)
        for q in range(3):
            ang = 2 * math.pi * q / 3
            off = perp * math.cos(ang) + up * math.sin(ang)
            V[:, 3 * k + q] = c + off * rad
            w = np.clip((t - 0.75) / 0.25, 0, 1)[None] * flock if k == len(ts) - 1 else np.zeros(N)
            C[:, 3 * k + q, :3] = fcol * (1 - w[:, None]) + snow * w[:, None]
    V[:, -1] = pos(np.array(1.0)) if False else pos(1.0)
    C[:, -1, :3] = fcol * (1 - flock[:, None]) + snow * flock[:, None]
    faces = []
    for k in range(len(ts) - 1):
        for q in range(3):
            q2 = (q + 1) % 3
            faces.append((3 * k + q, 3 * k + q2, 3 * (k + 1) + q2, 3 * (k + 1) + q))
    for q in range(3):
        faces.append((3 * (len(ts) - 1) + q, 3 * (len(ts) - 1) + (q + 1) % 3, nv - 1))
    F = np.array(faces, dtype=object)
    allf = []
    for i in range(N):
        o = i * nv
        allf.extend([tuple(x + o for x in f) for f in faces])
    sisal = _vcol_mat("Dyed sisal", rough=0.8, sheen=0.1)
    _mesh("Sisal_brush", V.reshape(-1, 3), allf, sisal, C.reshape(-1, 4))
    # flock clumps clinging to the outer tips (cellulose/glue snow is lumpy)
    snow_m = xk.mat("Flocking snow", (0.9, 0.91, 0.9), rough=0.95, sheen=0.3)
    src = xk.prim("ico_sphere", "_flock", snow_m, subdivisions=1, radius=0.0014)
    idx = rng.choice(np.where(flock > 0.75)[0], 200, replace=False)
    tip = pos(0.97)
    for n, i in enumerate(idx):
        p = tip[i] + np.array([0, 0, 0.0006])
        s = rng.uniform(0.6, 1.3)
        xk.dup(src, loc=tuple(p), scale=(s, s, s * 0.7), rot=tuple(rng.uniform(0, 3, 3)))
    bpy.data.objects.remove(src)
