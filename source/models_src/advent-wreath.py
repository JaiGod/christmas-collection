"""Table Advent wreath: brass taper-candle ring with four cups, four 10 in x 7/8 in tapers
(three violet, one rose), dressed with fir sprigs and small pine cones.
Shown on Gaudete Sunday (3rd week): two violet + the rose candle lit and burned down a little,
the fourth violet candle still new with its factory-pointed tip and white wick."""
import math, random, os, importlib.util
from mathutils import Vector
import xk

_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evergreen-wreath.py")
_s = importlib.util.spec_from_file_location("evergreen_wreath_helpers", _p)
H = importlib.util.module_from_spec(_s); _s.loader.exec_module(H)
V = H.V

META = dict(name="Advent Wreath", category="Wreaths & Garlands",
            real_size="~40 cm diameter, ~29 cm tall (10 in x 7/8 in taper candles)",
            description="Table Advent wreath: brass four-cup taper ring with three violet and one rose taper, "
                        "fir greenery and small pine cones; three candles lit as on the third Sunday of Advent.",
            reference="Traditional Advent wreath ring (metal taper-candle ring, ~12 in) with standard "
                      "10 in x 7/8 in liturgical Advent tapers, 3 purple + 1 rose")

R_RING = 0.13

def taper(name, x, y, z0, col, lit, burn, rng):
    """Dipped taper: 7/8 in (22 mm) body narrowing slightly to the top, tapered butt for the cup."""
    L = 0.254 - burn
    prof = [(0.0, 0.0), (0.0088, 0.0), (0.0098, 0.006), (0.0111, 0.016), (0.0111, 0.03)]
    for t in (0.3, 0.6, 0.85):
        prof.append((0.0111 - 0.0012 * t, 0.03 + (L - 0.045) * t))
    if lit:   # burning candle: rim, shallow liquid melt pool
        prof += [(0.0098, L - 0.004), (0.0095, L), (0.0082, L + 0.0004), (0.006, L - 0.0018), (0.0, L - 0.0022)]
    else:     # new candle: rounded shoulder up to a dipped point
        prof += [(0.0098, L - 0.012), (0.0085, L - 0.005), (0.006, L - 0.0015), (0.003, L), (0.0, L + 0.0004)]
    wax = xk.mat(name + " wax", col, rough=0.42, sss=0.25)
    c = xk.lathe(name, prof, wax, segments=40); c.location = (x, y, z0)
    wick_mat = xk.mat("Wick burnt" if lit else "Wick cotton", (0.02, 0.018, 0.015) if lit else (0.85, 0.82, 0.75), rough=0.9)
    top = z0 + (L - 0.0022 if lit else L + 0.0002)
    wl = 0.011 if lit else 0.008
    curl = V(0.0015, 0, 0) if lit else V(0, 0, 0)
    w = xk.tube(name + " wick", [V(x, y, top - 0.002), V(x, y, top + wl * 0.6), V(x, y, top + wl) + curl], 0.0006, wick_mat, res=4, bevel_res=1)
    if lit:
        glow = xk.mat("Wick ember", (0.6, 0.15, 0.02), emit=(1.0, 0.25, 0.03), emit_strength=6)
        xk.prim("uv_sphere", name + " ember", glow, loc=(x + 0.0015, y, top + wl), radius=0.0007, segments=8, ring_count=6)
        # flame: teardrop, ~25 mm tall, blue-ish base hidden in the core, bright envelope
        fz = top + 0.002
        fp = [(0.0, 0.0), (0.0025, 0.0015), (0.0042, 0.006), (0.0045, 0.010), (0.0036, 0.016), (0.002, 0.022), (0.0006, 0.026), (0.0, 0.0275)]
        fm = xk.mat("Flame", (1.0, 0.7, 0.3), emit=(1.0, 0.62, 0.22), emit_strength=18, alpha=0.85)
        f = xk.lathe(name + " flame", fp, fm, segments=24); f.location = (x, y, fz)
        cp = [(0.0, 0.0), (0.0016, 0.002), (0.002, 0.006), (0.0012, 0.011), (0.0, 0.013)]
        cm = xk.mat("Flame core", (1.0, 0.95, 0.8), emit=(1.0, 0.9, 0.65), emit_strength=30)
        cc = xk.lathe(name + " flame core", cp, cm, segments=16); cc.location = (x, y, fz + 0.0015)
    return c

def build():
    rng = random.Random(4)
    brass = xk.mat("Brass", (0.80, 0.60, 0.30), rough=0.28, metal=1.0)
    # --- ring: flat brass band on edge + 4 candle cups with drip pans, 4 small ball feet
    ring = xk.lathe("Ring band", [(R_RING - 0.004, 0.006), (R_RING + 0.004, 0.006), (R_RING + 0.004, 0.018),
                                  (R_RING - 0.004, 0.018), (R_RING - 0.004, 0.006)], brass, segments=96, smooth=False, cap=False)
    xk.bevel(ring, 0.0008, 2)
    cups = []
    for i in range(4):
        a = math.radians(45 + 90 * i)
        x, y = R_RING * math.cos(a), R_RING * math.sin(a)
        prof = [(0.0, 0.018), (0.030, 0.018), (0.032, 0.0205), (0.031, 0.022), (0.016, 0.023), (0.0135, 0.026),
                (0.0135, 0.045), (0.0145, 0.047), (0.0125, 0.047), (0.0118, 0.030), (0.0, 0.030)]
        cup = xk.lathe("Candle cup %d" % i, prof, brass, segments=48)
        cup.location = (x, y, 0)
        cups.append((x, y))
        foot = xk.prim("uv_sphere", "Foot %d" % i, brass, loc=(x, y, 0.006), radius=0.006, segments=16, ring_count=10)
        # support collar joining cup base to the band
        xk.prim("cylinder", "Collar %d" % i, brass, loc=(x, y, 0.012), radius=0.009, depth=0.012, vertices=24)

    # --- candles (week 3 / Gaudete: violet 1, violet 2, rose lit; violet 4 still new)
    violet = (0.11, 0.012, 0.22); rose = (0.85, 0.36, 0.50)
    spec = [("Candle violet 1", violet, True, 0.050), ("Candle violet 2", violet, True, 0.032),
            ("Candle rose", rose, True, 0.014), ("Candle violet 4", violet, False, 0.0)]
    for (x, y), (nm, col, lit, burn) in zip(cups, spec):
        taper(nm, x, y, 0.030, col, lit, burn, rng)

    # --- greenery: fir sprigs lying on the table around the ring, tucked under the cups
    gm = H.greens_mats(); g = H.MeshBatch()
    n = 34
    for j in range(n):
        th0 = 2 * math.pi * j / n
        for kind in ("out", "in", "top", "top"):
            th = th0 + rng.uniform(-0.05, 0.05)
            T = V(-math.sin(th), math.cos(th), 0); R = V(math.cos(th), math.sin(th), 0); Z = V(0, 0, 1)
            if kind == "out":
                base = R * (R_RING + 0.02) + Z * 0.014; D = T * 0.8 + R * rng.uniform(0.35, 0.55) + Z * 0.05; L = rng.uniform(0.09, 0.11); Nn = Z + R * 0.3
            elif kind == "in":
                base = R * (R_RING - 0.02) + Z * 0.016; D = T * 0.8 - R * rng.uniform(0.35, 0.5) + Z * 0.08; L = rng.uniform(0.08, 0.10); Nn = Z - R * 0.3
            else:
                base = R * (R_RING + rng.uniform(-0.015, 0.015)) + Z * rng.uniform(0.025, 0.04); D = T * 0.85 + R * rng.uniform(-0.3, 0.3) + Z * rng.uniform(0.15, 0.35); L = rng.uniform(0.08, 0.10); Nn = Z * 0.6 - T * 0.5 + R * rng.uniform(-0.4, 0.4)
            H.fir_sprig(g, rng, base, D, Nn, L, 0, [1, 2, 3], branchlets=2)
    g.build("Fir greens", gm)

    # --- small pine cones between the candles, lying on the greens
    cm = H.cone_mats(); c = H.MeshBatch()
    for i in range(4):
        for off in (-0.2, 0.2):
            th = math.radians(90 * i) + off
            T = V(-math.sin(th), math.cos(th), 0); R = V(math.cos(th), math.sin(th), 0)
            ax = (T * (1 if off > 0 else -1) + R * 0.6 + V(0, 0, 0.15)).normalized()
            H.pine_cone(c, rng, R * (R_RING + 0.012) + V(0, 0, 0.055) - ax * 0.022, ax, 0.05, 0.036, [0, 1], 2, n_scales=60)
    c.build("Pine cones", cm)
