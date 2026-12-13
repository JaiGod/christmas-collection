"""Filipino parol: five-point star lantern on a split-bamboo frame, covered in papel de Hapon (Japanese tissue paper),
with two fringed paper tails (buntot) hanging from the two lower points.
Reference: traditional bamboo-and-paper parol — two pentagram frames of five split-bamboo sticks each, tied together at the
tips with twine and held apart at the inner crossings by short spacers, giving a faceted 3D star; common home size ~60 cm."""
import math, bmesh
from mathutils import Vector
import xk

R = 0.30                  # centre to tip
RI = R * 0.381966         # inner crossings of a pentagram of straight sticks
D = 0.050                 # half depth at the inner crossings (spacer 10 cm)
TAIL = 0.52               # tail length below the lower tips
ZC = TAIL + R * math.cos(math.radians(36)) + 0.004    # star centre height (tails just touch Z=0)
PAPER = 0.00025

META = dict(name="Parol Star Lantern", category="Christmas Lights",
            real_size="star 57 cm wide x 54 cm tall (30 cm centre to tip), 10 cm deep; 113 cm tall including tails and hanging loop",
            description="Traditional Filipino parol: two five-stick split-bamboo pentagram frames lashed at the tips and spaced apart at the "
                        "crossings, skinned in red and yellow papel de Hapon with a white star appliqué, lit from inside, with two fringed tails.",
            reference="Traditional bamboo-and-Japanese-paper parol (Pampanga/Manila home style, ~60 cm), two buntot tails on the lower points")


def P(x, y, z):
    return Vector((x, y, z))


def tips_and_inner():
    T, I = [], []
    for k in range(5):
        a = math.radians(90 + 72 * k)
        T.append((R * math.cos(a), ZC + R * math.sin(a)))
        b = math.radians(90 + 72 * k + 36)
        I.append((RI * math.cos(b), ZC + RI * math.sin(b)))
    return T, I


def strip(name, a, b, w, t, m):
    """Split-bamboo strip (w wide, t thick) from a to b; width lies in the frame's face."""
    a, b = Vector(a), Vector(b)
    d = b - a; L = d.length
    o = xk.prim("cube", name, m, loc=(a + b) / 2, scale=(L / 2, w / 2, t / 2))
    # orient x along d, y roughly along star plane normal x d
    xa = d.normalized()
    ya = Vector((0, 1, 0)).cross(xa).normalized() if abs(xa.y) < 0.95 else Vector((1, 0, 0))
    za = xa.cross(ya)
    from mathutils import Matrix
    o.rotation_euler = Matrix((xa, ya, za)).transposed().to_euler()
    return o


def ribbon(name, centre_fn, width_fn, w, n, m):
    """Paper strip along centre_fn(t), width w along width_fn(t), t in 0..1."""
    bm = bmesh.new(); prev = None
    for i in range(n + 1):
        t = i / n
        c = centre_fn(t); wd = width_fn(t)
        v0 = bm.verts.new(c - wd * w / 2); v1 = bm.verts.new(c + wd * w / 2)
        if prev: bm.faces.new((prev[0], prev[1], v1, v0))
        prev = (v0, v1)
    o = xk.from_bmesh(name, bm, m)
    sd = o.modifiers.new("Paper", 'SOLIDIFY'); sd.thickness = PAPER; sd.offset = 0
    return o


def build():
    import bpy
    red = xk.mat("Papel de Hapon red", (0.42, 0.008, 0.012), rough=0.92, emit=(0.95, 0.06, 0.04), emit_strength=0.35)
    yellow = xk.mat("Papel de Hapon yellow", (0.85, 0.50, 0.02), rough=0.92, emit=(1.0, 0.62, 0.08), emit_strength=0.3)
    white = xk.mat("Papel de Hapon white", (0.90, 0.88, 0.80), rough=0.92, emit=(1.0, 0.92, 0.75), emit_strength=0.25)
    for m in (red, yellow, white):      # tissue paper: very low specular sheen
        m.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.25
    bamboo = xk.mat("Split bamboo", (0.62, 0.48, 0.26), rough=0.55)
    twine = xk.mat("Abaca twine", (0.55, 0.45, 0.30), rough=0.95)
    T, I = tips_and_inner()
    # ---------------- paper skin: closed faceted star (front, back, 10 side panels)
    bm = bmesh.new()
    tv = [bm.verts.new((x, 0, z)) for x, z in T]
    fv = [bm.verts.new((x, -D, z)) for x, z in I]     # front (toward -Y)
    bv = [bm.verts.new((x, D, z)) for x, z in I]
    faces_pt, faces_pent, faces_side = [], [], []
    for k in range(5):
        km = (k - 1) % 5
        faces_pt.append(bm.faces.new((tv[k], fv[km], fv[k])))
        faces_pt.append(bm.faces.new((tv[k], bv[k], bv[km])))
        faces_side.append(bm.faces.new((tv[k], fv[k], bv[k])))
        faces_side.append(bm.faces.new((tv[(k + 1) % 5], bv[k], fv[k])))
    faces_pent.append(bm.faces.new(fv)); faces_pent.append(bm.faces.new(list(reversed(bv))))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in faces_pent: f.material_index = 1
    for f in faces_side: f.material_index = 1
    me = bpy.data.meshes.new("Parol paper"); bm.to_mesh(me); bm.free()
    skin = xk.link(bpy.data.objects.new("Parol paper", me))
    me.materials.append(red); me.materials.append(yellow)
    sd = skin.modifiers.new("Paper", 'SOLIDIFY'); sd.thickness = PAPER; sd.offset = -1
    # ---------------- white star appliqué on each pentagon face (points toward the pentagon corners)
    for side in (-1, 1):
        bm = bmesh.new(); ring = []
        r0, r1 = 0.088, 0.088 * 0.42
        for j in range(10):
            a = math.radians(90 + 36 + 36 * j)
            rr = r0 if j % 2 == 0 else r1
            ring.append(bm.verts.new((rr * math.cos(a), side * (D + 0.0009), ZC + rr * math.sin(a))))
        bm.faces.new(ring if side < 0 else list(reversed(ring)))
        ap = xk.from_bmesh("Star applique", bm, white, smooth=False)
        s2 = ap.modifiers.new("Paper", 'SOLIDIFY'); s2.thickness = PAPER; s2.offset = 0
    # ---------------- bamboo frame (inside the skin): 5 sticks per face, spacers at the crossings
    inset = 0.0035
    for side in (-1, 1):
        for k in range(5):
            a = T[k]; b = T[(k + 2) % 5]; i1 = I[k]; i2 = I[(k + 1) % 5]
            dirv = Vector((b[0] - a[0], 0, b[1] - a[1])).normalized()
            pa = Vector((a[0], 0, a[1])) - dirv * 0.012          # stick ends overshoot the tie
            pb = Vector((b[0], 0, b[1])) + dirv * 0.012
            yi = side * (D - inset)
            q1 = Vector((i1[0], yi, i1[1])); q2 = Vector((i2[0], yi, i2[1]))
            for s0, s1 in ((pa, q1), (q1, q2), (q2, pb)):
                strip("Bamboo stick", s0, s1, 0.006, 0.0022, bamboo)
    for k in range(5):
        x, z = I[k]
        xk.prim("cylinder", "Spacer", bamboo, loc=(x, 0, z), rot=(math.pi / 2, 0, 0), radius=0.0025,
                depth=2 * (D - inset) - 0.003, vertices=10)
    # ---------------- twine lashing at each tip
    for k in range(5):
        x, z = T[k]
        a = math.radians(90 + 72 * k)
        for j in range(4):
            off = -0.004 + j * 0.0028
            xk.prim("torus", "Twine wrap", twine, loc=(x + math.cos(a) * off, 0, z + math.sin(a) * off),
                    rot=(0, math.pi / 2 - a, 0), major_radius=0.0042, minor_radius=0.0011, major_segments=16, minor_segments=6)
    # hanging loop from the top tip
    x, z = T[0]
    xk.tube("Hanging cord", [(0, 0, z + 0.004), (-0.012, 0, z + 0.03), (0, 0, z + 0.058), (0.012, 0, z + 0.03), (0, 0, z + 0.004)],
            0.0012, twine, res=8)
    # ---------------- light inside: E12 socket and bulb hung from the top (cord runs through the top tip)
    xk.tube("Lamp cord", [(0, 0, z), (0, 0.003, ZC + 0.12), (0, 0, ZC + 0.07)], 0.0018,
            xk.mat("Cord", (0.02, 0.02, 0.02), rough=0.5), res=8)
    xk.prim("cylinder", "Socket", xk.mat("Socket", (0.85, 0.82, 0.75), rough=0.5), loc=(0, 0, ZC + 0.055), radius=0.009, depth=0.03, vertices=16)
    bulb = xk.mat("Bulb", (1.0, 0.85, 0.6), rough=0.2, emit=(1.0, 0.78, 0.45), emit_strength=25.0)
    xk.lathe("Bulb", [(0.0055, ZC + 0.040), (0.009, ZC + 0.03), (0.0115, ZC + 0.018), (0.010, ZC + 0.008), (0.005, ZC + 0.002), (0, ZC + 0.001)],
             bulb, segments=20)
    ld = bpy.data.lights.new("Parol bulb", 'POINT'); ld.energy = 2.0; ld.color = (1.0, 0.8, 0.55); ld.shadow_soft_size = 0.01
    lo = xk.link(bpy.data.objects.new("Parol bulb", ld)); lo.location = (0, 0, ZC + 0.02)
    # ---------------- two buntot tails from the lower tips (red strip, yellow band, fringed ends)
    for k, sx in ((2, -1), (3, 1)):
        tx, tz = T[k]
        L = tz - 0.0
        fr = 0.13 / L                      # fringe fraction of the length
        def centre(t, tx=tx, tz=tz, L=L, sx=sx):
            return Vector((tx + sx * 0.03 * math.sin(t * 1.4) + 0.012 * sx * math.sin(t * 7),
                           0.018 * math.sin(t * 4.2 * sx), tz + 0.006 - t * (L + 0.006)))
        def wdir(t, sx=sx):
            ph = 0.35 * math.sin(t * 5.5 + sx * 0.8)
            return Vector((math.cos(ph), math.sin(ph), 0))
        W = 0.055
        ribbon("Tail", lambda t: centre(t * (1 - fr)), lambda t: wdir(t * (1 - fr)), W, 36, red)
        # glued yellow band where the tail meets the tip, wrapped around the strip
        ribbon("Tail band", lambda t: centre(0.03 + t * 0.05) + Vector((0, -0.0012, 0)), lambda t: wdir(0.03 + t * 0.05), W + 0.004, 4, yellow)
        ribbon("Tail band", lambda t: centre(0.03 + t * 0.05) + Vector((0, 0.0012, 0)), lambda t: wdir(0.03 + t * 0.05), W + 0.004, 4, yellow)
        # fringe: the last 13 cm cut into 7 strips that splay slightly
        nf = 7; fw = W / nf
        for j in range(nf):
            off = (j - (nf - 1) / 2) * fw
            spread = (j - (nf - 1) / 2) / ((nf - 1) / 2)
            def fc(t, off=off, spread=spread):
                tt = (1 - fr) + t * fr
                c = centre(tt); wd = wdir(tt)
                return c + wd * (off * (1 + 0.5 * t)) + Vector((0, 0.006 * spread * t * t, 0))
            ribbon("Tail fringe", fc, lambda t: wdir((1 - fr) + t * fr), fw * 0.78, 6, red)
