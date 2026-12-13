"""Folded 5 x 7 in Christmas greeting card standing open, next to its A7 envelope lying flap-open.
Reference: standard US 5x7 folded greeting card (127 x 178 mm per panel, ~14 pt / 0.36 mm card stock, scored fold)
and A7 envelope (5.25 x 7.25 in = 133 x 184 mm, ~0.12 mm 24 lb paper) with euro/pointed flap, side + bottom flaps and foil liner."""
import math, bmesh
import numpy as np
import xk
from mathutils import Vector

META = dict(name="Christmas Card & Envelope", category="Paper Goods",
            real_size="Card 127 x 178 mm per panel (5 x 7 in), envelope A7 133 x 184 mm",
            description="Scored, folded 5x7 Christmas card in 0.4 mm card stock standing open (printed tree cover, 'Season's Greetings' inside with a handwritten note) beside its red A7 envelope lying with the pointed flap open, showing side/bottom flap seams, gum strip and a gold-and-green patterned liner.",
            reference="US 5x7 folded greeting card (127 x 178 mm, 14 pt card stock) and A7 envelope 5.25 x 7.25 in with euro flap and liner")

FONT_SERIF_IT = "/usr/share/fonts/truetype/google-fonts/Lora-Italic-Variable.ttf"
FONT_SERIF = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"
FONT_HAND = "/usr/share/fonts/truetype/google-fonts/ofl/gelasio/Gelasio-Italic[wght].ttf"

def to_mat(name, im, rough=0.55):
    a = np.asarray(im.convert("RGB")).astype(np.float32) / 255.0
    a = np.flipud(a)
    h, w = a.shape[:2]
    return xk.image_mat(name, np.concatenate([a, np.ones((h, w, 1), np.float32)], axis=2), rough=rough)

def _font(path, size):
    from PIL import ImageFont
    try: return ImageFont.truetype(path, size)
    except Exception: return ImageFont.truetype(FONT_SERIF, size)

def snowflake(d, cx, cy, r, col, w=3):
    for k in range(6):
        a = k * math.pi / 3
        x1, y1 = cx + r * math.cos(a), cy + r * math.sin(a)
        d.line([cx, cy, x1, y1], fill=col, width=w)
        for f in (0.45, 0.7):
            bx, by = cx + r * f * math.cos(a), cy + r * f * math.sin(a)
            for s in (-1, 1):
                b = a + s * 0.7
                d.line([bx, by, bx + r * 0.25 * math.cos(b), by + r * 0.25 * math.sin(b)], fill=col, width=w)

def card_textures():
    from PIL import Image, ImageDraw
    PW, PH = 730, 1024       # one panel, 127:178
    stock = (244, 238, 224)
    red = (158, 26, 32); green = (28, 78, 50); gold = (196, 156, 72)
    rng = np.random.default_rng(2)
    # ---- outside spread: [back cover | front cover]
    out = Image.new("RGB", (PW * 2, PH), stock)
    d = ImageDraw.Draw(out)
    # front cover illustration
    ox = PW
    d.rectangle([ox + 28, 28, ox + PW - 29, PH - 29], outline=gold, width=5)
    d.rectangle([ox + 40, 40, ox + PW - 41, PH - 41], outline=red, width=2)
    cx = ox + PW // 2
    # stylised tree: 4 tiers
    tiers = [(250, 360, 170), (330, 470, 225), (420, 590, 275), (520, 720, 320)]
    for (ytop, ybot, hw) in tiers:
        d.polygon([(cx, ytop - 90), (cx + hw, ybot), (cx - hw, ybot)], fill=green)
    d.rectangle([cx - 30, 720, cx + 30, 775], fill=(92, 58, 34))
    # garland lines and baubles
    for k, (ytop, ybot, hw) in enumerate(tiers):
        y = ybot - 40
        d.arc([cx - hw * 0.8, y - 60, cx + hw * 0.8, y + 20], 20, 160, fill=gold, width=5)
        for j in range(5):
            bx = cx + (j - 2) * hw * 0.32 + rng.uniform(-8, 8); by = y - 10 + rng.uniform(-30, 5)
            col = [red, gold, (240, 240, 232)][(j + k) % 3]
            d.ellipse([bx - 13, by - 13, bx + 13, by + 13], fill=col)
    # star
    pts = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        rr = 58 if i % 2 == 0 else 24
        pts.append((cx + rr * math.cos(a), 150 + rr * math.sin(a)))
    d.polygon(pts, fill=gold)
    for k in range(14):
        snowflake(d, ox + rng.uniform(70, PW - 70), rng.uniform(80, 760), rng.uniform(10, 22), (170, 190, 205), 2)
    f = _font(FONT_SERIF_IT, 92)
    t = "Merry Christmas"
    bb = d.textbbox((0, 0), t, font=f)
    d.text((cx - (bb[2] - bb[0]) / 2 - bb[0], 840), t, font=f, fill=red)
    # back cover: small centred tree mark + generic line
    bx = PW // 2
    d.polygon([(bx, 800), (bx + 26, 850), (bx - 26, 850)], fill=green)
    d.rectangle([bx - 5, 850, bx + 5, 860], fill=(92, 58, 34))
    f2 = _font(FONT_SERIF, 20)
    t2 = "printed on recycled card"
    bb = d.textbbox((0, 0), t2, font=f2)
    d.text((bx - (bb[2] - bb[0]) / 2, 880), t2, font=f2, fill=(120, 110, 100))
    # fold score line shadow at centre
    d.line([PW, 0, PW, PH], fill=(225, 218, 202), width=3)
    outside = to_mat("Card outside print", out, rough=0.5)
    # ---- inside spread: [inside left | inside right]
    ins = Image.new("RGB", (PW * 2, PH), stock)
    d = ImageDraw.Draw(ins)
    for k in range(9):   # faint snowflake pattern on inside-left
        snowflake(d, rng.uniform(80, PW - 80), rng.uniform(80, PH - 80), rng.uniform(16, 30), (226, 222, 210), 3)
    rx = PW + PW // 2
    f = _font(FONT_SERIF_IT, 70)
    for i, t in enumerate(["Season's", "Greetings"]):
        bb = d.textbbox((0, 0), t, font=f)
        d.text((rx - (bb[2] - bb[0]) / 2 - bb[0], 300 + i * 90), t, font=f, fill=red)
    f = _font(FONT_SERIF, 30)
    for i, t in enumerate(["Wishing you peace, joy", "and warmth this holiday season"]):
        bb = d.textbbox((0, 0), t, font=f)
        d.text((rx - (bb[2] - bb[0]) / 2 - bb[0], 520 + i * 44), t, font=f, fill=(70, 62, 55))
    # holly sprig
    hx, hy = rx, 200
    for s in (-1, 1):
        d.polygon([(hx, hy), (hx + s * 70, hy - 30), (hx + s * 95, hy - 5), (hx + s * 60, hy + 18)], fill=green)
    for k, (dx, dy) in enumerate(((-12, 4), (10, 6), (0, 18))):
        d.ellipse([hx + dx - 12, hy + dy - 12, hx + dx + 12, hy + dy + 12], fill=red)
    # handwritten note in blue ink
    fh = _font(FONT_HAND, 46)
    ink = (34, 52, 120)
    for i, t in enumerate(["Hope to see you", "in the new year!", "With love x"]):
        d.text((PW + 120 + i * 18, 700 + i * 70), t, font=fh, fill=ink)
    d.line([0, 0, 0, 0], fill=stock)
    d.line([PW, 0, PW, PH], fill=(230, 224, 210), width=3)
    inside = to_mat("Card inside print", ins, rough=0.5)
    return outside, inside

def envelope_textures():
    from PIL import Image, ImageDraw
    S = 1024
    # liner: gold ground with dark green diamond lattice and small stars
    im = Image.new("RGB", (S, S), (22, 66, 42))
    d = ImageDraw.Draw(im)
    step = 64
    for i in range(-S, 2 * S, step):
        d.line([i, 0, i + S, S], fill=(204, 164, 84), width=6)
        d.line([i, S, i + S, 0], fill=(204, 164, 84), width=6)
    for y in range(0, S, step):
        for x in range(0, S, step):
            cx, cy = x + step / 2 if (y // step) % 2 else x, y + step / 2
            d.regular_polygon((cx, cy, 11), 4, fill=(170, 30, 40))
    liner = to_mat("Envelope liner", im, rough=0.65)
    # red laid paper with subtle fibres
    rng = np.random.default_rng(5)
    base = np.array([0.27, 0.018, 0.03], np.float32)
    n = rng.normal(0, 1, (S, S)).astype(np.float32)
    n = (n + np.roll(n, 1, 1) + np.roll(n, 2, 1) + np.roll(n, 3, 1)) / 4
    a = np.clip(base[None, None] * (1 + 0.06 * n[..., None]), 0, 1)
    a = a * (1 + 0.025 * np.sin(np.arange(S)[:, None, None] * 2 * math.pi / 9))  # laid lines
    paper = xk.image_mat("Envelope red paper", np.concatenate([np.clip(a, 0, 1), np.ones((S, S, 1), np.float32)], axis=2), rough=0.75)
    return paper, liner

# ---------------------------------------------------------------- geometry
def slab(name, poly, z0, z1, mats, uvbox, top_i=0, bot_i=1, side_i=0):
    """Thin extruded polygon (x,y) between z0..z1 with planar UVs mapped over uvbox=(x0,y0,x1,y1)."""
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new()
    a = [bm.verts.new((x, y, z0)) for x, y in poly]
    b = [bm.verts.new((x, y, z1)) for x, y in poly]
    n = len(poly)
    fb = bm.faces.new(a[::-1]); ft = bm.faces.new(b)
    sides = [bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i])) for i in range(n)]
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ft.material_index = top_i; fb.material_index = bot_i
    for f in sides: f.material_index = side_i
    x0, y0, x1, y1 = uvbox
    for f in bm.faces:
        for l in f.loops:
            p = l.vert.co
            l[uvl].uv = ((p.x - x0) / (x1 - x0), (p.y - y0) / (y1 - y0))
    me = __import__("bpy").data.meshes.new(name); bm.to_mesh(me); bm.free()
    o = xk.link(__import__("bpy").data.objects.new(name, me))
    for m in mats: o.data.materials.append(m)
    return o

def rounded_tip(p_left, tip, p_right, r=0.008, n=6):
    """Replace a sharp tip with a small arc (die-cut envelope flaps have rounded points)."""
    tip = Vector(tip); a = (Vector(p_left) - tip).normalized(); b = (Vector(p_right) - tip).normalized()
    pa = tip + a * r; pb = tip + b * r
    out = []
    for i in range(n + 1):
        t = i / n
        q = (1 - t) ** 2 * pa + 2 * (1 - t) * t * tip + t * t * pb
        out.append((q.x, q.y))
    return out

def build():
    import bpy
    outside, inside = card_textures()
    paper, liner = envelope_textures()
    edge = xk.mat("Card stock core", (0.90, 0.88, 0.82), rough=0.8)
    gum = xk.mat("Envelope gum strip", (0.62, 0.48, 0.24), rough=0.3)

    # ================= CARD (standing open) =================
    W, H, T = 0.127, 0.178, 0.0004
    spine = Vector((-0.115, 0.035))
    angC, angB = math.radians(-24), math.radians(68)
    dC = Vector((math.cos(angC), math.sin(angC))); dB = Vector((math.cos(angB), math.sin(angB)))
    rf = 0.0025   # fold radius region
    cl = []
    for d in np.linspace(W, rf, 10): cl.append(spine + dC * d)
    pa, pb = spine + dC * rf, spine + dB * rf
    for i in range(1, 8):
        t = i / 8
        cl.append((1 - t) ** 2 * pa + 2 * (1 - t) * t * spine + t * t * pb)
    for d in np.linspace(rf, W, 10): cl.append(spine + dB * d)
    S = [0.0]
    for i in range(1, len(cl)): S.append(S[-1] + (cl[i] - cl[i - 1]).length)
    Stot = S[-1]
    bis = (dC + dB).normalized()
    outer, inner = [], []
    for i, p in enumerate(cl):
        tg = (cl[min(i + 1, len(cl) - 1)] - cl[max(i - 1, 0)]).normalized()
        nrm = Vector((-tg.y, tg.x))
        if nrm.dot(bis) > 0: nrm = -nrm
        outer.append(p + nrm * T / 2); inner.append(p - nrm * T / 2)
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new()
    def col(p2, z): return bm.verts.new((p2.x, p2.y, z))
    ob = [col(p, 0.0) for p in outer]; ot = [col(p, H) for p in outer]
    ib = [col(p, 0.0) for p in inner]; it = [col(p, H) for p in inner]
    N = len(cl)
    faces = []
    for i in range(N - 1):
        f = bm.faces.new((ob[i], ob[i + 1], ot[i + 1], ot[i])); f.material_index = 0
        for l, (s, v) in zip(f.loops, ((S[i], 0), (S[i + 1], 0), (S[i + 1], 1), (S[i], 1))):
            l[uvl].uv = (1 - s / Stot, v)
        f = bm.faces.new((ib[i], it[i], it[i + 1], ib[i + 1])); f.material_index = 1
        for l, (s, v) in zip(f.loops, ((S[i], 0), (S[i], 1), (S[i + 1], 1), (S[i + 1], 0))):
            l[uvl].uv = (s / Stot, v)
        for (a0, a1, b0, b1) in ((ob[i], ob[i + 1], ib[i], ib[i + 1]), (ot[i], ot[i + 1], it[i], it[i + 1])):
            f = bm.faces.new((a0, a1, b1, b0)); f.material_index = 2
    for k in (0, N - 1):
        f = bm.faces.new((ob[k], ot[k], it[k], ib[k])); f.material_index = 2
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("Card"); bm.to_mesh(me); bm.free()
    card = xk.link(bpy.data.objects.new("Greeting card", me))
    for m in (outside, inside, edge): card.data.materials.append(m)
    for p in card.data.polygons: p.use_smooth = p.material_index != 2

    # ================= ENVELOPE (A7, lying flat, back side up, flap open) =================
    EW, EH = 0.184, 0.133
    pt = 0.00012                         # paper thickness
    ex0, ey0 = -EW / 2, -EH / 2
    box_uv = (ex0, ey0, ex0 + EW, ey0 + EH + 0.07)
    env = []
    # front panel (we see its inside face, which carries the liner, through the mouth)
    env.append(slab("Env front panel", [(ex0, ey0), (ex0 + EW, ey0), (ex0 + EW, ey0 + EH), (ex0, ey0 + EH)], 0, pt, [liner, paper], box_uv))
    # side flaps (folded in, glued under the bottom flap): trapezoids with rounded inner corners
    for s in (-1, 1):
        xe = s * EW / 2; xi = s * (EW / 2 - 0.048)
        poly = [(xe, ey0 + 0.0005), (xi, ey0 + 0.022), (xi, ey0 + EH - 0.016), (xe, ey0 + EH - 0.0005)]
        if s > 0: poly = poly[::-1]
        env.append(slab(f"Env side flap {s}", poly, pt + 0.00004, 2 * pt + 0.00004, [paper], box_uv, 0, 0, 0))
    # bottom flap with angled shoulders (overlaps side flaps — the classic diamond-seam envelope back)
    bot = [(ex0, ey0), (ex0 + EW, ey0), (ex0 + EW - 0.004, ey0 + 0.012), (ex0 + EW - 0.050, ey0 + 0.082),
           (ex0 + 0.050, ey0 + 0.082), (ex0 + 0.004, ey0 + 0.012)]
    env.append(slab("Env bottom flap", bot, 2 * pt + 0.00008, 3 * pt + 0.00008, [paper], box_uv, 0, 0, 0))
    # open pointed (euro) flap, hinged on the top edge, lifted ~12 degrees off the table
    FL = 0.066
    arc = rounded_tip((ex0 + EW - 0.010, 0.010), (0.0, FL), (ex0 + 0.010, 0.010), r=0.012)
    flap_poly = [(ex0, 0.0), (ex0 + EW, 0.0), (ex0 + EW - 0.010, 0.010)] + arc + [(ex0 + 0.010, 0.010)]
    flap = slab("Env top flap (open)", flap_poly, 0, pt, [liner, paper], (ex0, 0, ex0 + EW, FL))
    # gum strip on the inside of the flap, parallel to the two V edges
    gum_strips = []
    for s in (-1, 1):
        p_sh = Vector((s * (EW / 2 - 0.020), 0.012)); p_tp = Vector((s * 0.010, FL - 0.012))
        dv = (p_tp - p_sh); nv = Vector((-dv.y, dv.x)).normalized() * 0.003
        if (p_sh + nv - Vector((0, FL / 3))).length > (p_sh - Vector((0, FL / 3))).length: nv = -nv
        poly = [(q.x, q.y) for q in (p_sh, p_tp, p_tp + nv, p_sh + nv)]
        gum_strips.append(slab(f"Env gum {s}", poly, pt + 0.00002, pt + 0.00006, [gum], (0, 0, 1, 1), 0, 0, 0))
    hinge = bpy.data.objects.new("Flap hinge", None); xk.link(hinge)
    hinge.location = (0, ey0 + EH, 3 * pt * 0)
    flap.parent = hinge
    for g in gum_strips: g.parent = hinge
    hinge.rotation_euler = (math.radians(12), 0, 0)
    # group envelope, place it beside the card
    env_root = bpy.data.objects.new("Envelope", None); xk.link(env_root)
    for o in env + [hinge]: o.parent = env_root
    env_root.location = (0.085, -0.045, 0)
    env_root.rotation_euler = (0, 0, math.radians(-10))

    # recentre whole composition on X/Y
    bpy.context.view_layer.update()
    mn = Vector((1e9, 1e9)); mx = Vector((-1e9, -1e9))
    for o in bpy.context.scene.objects:
        if o.type != 'MESH': continue
        for v in o.data.vertices:
            w = o.matrix_world @ v.co
            mn.x = min(mn.x, w.x); mn.y = min(mn.y, w.y); mx.x = max(mx.x, w.x); mx.y = max(mx.y, w.y)
    c = (mn + mx) / 2
    for o in (card, env_root):
        o.location.x -= c.x; o.location.y -= c.y
