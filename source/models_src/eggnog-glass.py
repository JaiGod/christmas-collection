"""Glass of eggnog: heavy-based 9 oz rocks glass (real 3 mm walls, 12 mm base), eggnog with meniscus,
grated-nutmeg dusting and a rolled cinnamon quill leaning on the rim."""
import math, random, bmesh
from mathutils import Matrix, Vector
import xk

META = dict(name="Glass of Eggnog", category="Food & Drink", real_size="80 mm dia x 88 mm glass; 105 mm cinnamon stick",
            description="Heavy-based rocks glass of eggnog with a meniscus, a grated-nutmeg dusting and a Ceylon cinnamon quill.",
            reference="Standard 8-9 oz old-fashioned / rocks glass (~80 mm rim, ~85-90 mm tall, thick sham base); "
                      "Ceylon cinnamon quills ~10 mm dia, rolled multi-layer bark; freshly grated nutmeg specks")

H, RT, RB, WALL, BASE = 0.088, 0.0400, 0.0365, 0.0030, 0.012
FILL = 0.066

def r_out(z): return RB + (RT - RB) * z / H
def r_in(z): return r_out(z) - WALL

def cinnamon_stick(name, length, radius, m, turns=2.3, seed=1):
    """Rolled bark quill: spiral cross-section with real bark thickness, extruded along Z (0..length)."""
    rnd = random.Random(seed)
    t_bark, n, nz = 0.0007, 90, 14
    ridge = [rnd.uniform(0, 6.28) for _ in range(3)]
    outer, inner = [], []
    for i in range(n + 1):
        f = i / n
        th = f * turns * 2 * math.pi
        r = radius * (0.35 + 0.65 * f)          # spiral grows outward to the outermost layer
        r += 0.00012 * math.sin(th * 9 + ridge[0])  # longitudinal fibre ridges
        outer.append((r, th)); inner.append((r - t_bark, th))
    bm = bmesh.new()
    rings = []
    for k in range(nz + 1):
        z = length * k / nz
        wob = 1 + 0.03 * math.sin(z * 90 + ridge[1])
        row = []
        for (r, th) in outer + inner[::-1]:
            row.append(bm.verts.new((r * wob * math.cos(th), r * wob * math.sin(th), z)))
        rings.append(row)
    m_ = len(rings[0])
    for a, b in zip(rings, rings[1:]):
        for i in range(m_):
            j = (i + 1) % m_
            bm.faces.new((a[i], a[j], b[j], b[i]))
    # end caps: quads between outer and inner spiral lines
    for row, flip in ((rings[0], True), (rings[-1], False)):
        for i in range(n):
            q = (row[i], row[i + 1], row[m_ - 2 - i], row[m_ - 1 - i])
            bm.faces.new(q[::-1] if flip else q)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m)

def build():
    glass = xk.mat("Glass clear", (0.97, 0.99, 0.98), rough=0.02, trans=1.0, ior=1.5)
    nog = xk.mat("Eggnog", (0.92, 0.76, 0.44), rough=0.35, sss=0.3)
    nutmeg = xk.mat("Grated nutmeg", (0.22, 0.10, 0.04), rough=0.85)
    bark = xk.mat("Cinnamon bark", (0.15, 0.055, 0.02), rough=0.82)

    # --- glass: outer wall, rounded rim, inner wall, thick sham base with filleted inner corner
    prof = [(0, 0.0005), (RB - 0.0030, 0.0), (RB - 0.0006, 0.0006), (RB, 0.003)]
    prof += [(r_out(z), z) for z in (0.02, 0.05, H - 0.0015)]
    prof += [(RT - 0.0005, H - 0.0002), (RT - WALL / 2, H), (RT - WALL + 0.0005, H - 0.0002), (r_in(H - 0.0015), H - 0.0015)]
    prof += [(r_in(z), z) for z in (0.05, 0.025, BASE + 0.003)]
    rf = r_in(BASE)
    prof += [(rf - 0.0009, BASE + 0.0009), (rf - 0.003, BASE), (0, BASE - 0.0008)]
    xk.lathe("Glass", prof, glass, segments=96)

    # --- eggnog: follows inner wall, meniscus climbs the glass, very slightly domed frothy top
    g = 0.0002
    lp = [(0, BASE - 0.0006), (rf - 0.003, BASE + g), (rf - 0.0009 - g, BASE + 0.0009), (r_in(BASE + 0.003) - g, BASE + 0.003),
          (r_in(FILL) - g, FILL + 0.0012), (r_in(FILL) - 0.0012, FILL + 0.0004), (r_in(FILL) - 0.004, FILL + 0.0002),
          (0.015, FILL + 0.0004), (0, FILL + 0.0006)]
    xk.lathe("Eggnog", lp, nog, segments=96)

    # --- grated nutmeg dusting: irregular flakes, denser toward centre
    rnd = random.Random(7)
    bm = bmesh.new()
    for i in range(420):
        rr = (r_in(FILL) - 0.003) * math.sqrt(rnd.random()) * (0.55 if i < 230 else 1.0)
        a = rnd.uniform(0, 2 * math.pi)
        x, y = rr * math.cos(a) + 0.004, rr * math.sin(a) - 0.003
        if math.hypot(x, y) > r_in(FILL) - 0.003: continue
        s = rnd.uniform(0.00025, 0.0006)
        mtx = (Matrix.Translation((x, y, FILL + 0.0004 + (0.0006 - 0.0004 * min(rr / 0.015, 1))))
               @ Matrix.Rotation(rnd.uniform(0, 6.28), 4, 'Z')
               @ Matrix.Diagonal((s, s * rnd.uniform(0.5, 1.2), s * 0.35, 1)))
        bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0, matrix=mtx)
    xk.from_bmesh("Nutmeg", bm, nutmeg, smooth=False)

    # --- cinnamon quill resting in the nog and leaning on the rim
    L, R = 0.105, 0.0052
    bottom = Vector((-0.012, 0.004, BASE + 0.012))
    rim = Vector((r_in(H) - R - 0.0002, 0.004, H + 0.0004))
    d = (rim - bottom).normalized()
    st = cinnamon_stick("Cinnamon stick", L, R, bark)
    st.rotation_euler = (0, math.atan2(d.x, d.z), 0.0)
    st.location = bottom
