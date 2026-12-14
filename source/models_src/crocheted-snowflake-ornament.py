"""Starched crocheted lace snowflake ornament with a thread hanging loop.
Reference: classic thread-crochet snowflakes (Aunt Lydia's / Ravelry snowflake patterns) worked in size 10
mercerised cotton with a ~1.75 mm hook, blocked and starched flat to ~3-3.5 in (80-90 mm): a magic ring of
12 double crochets, chain-space scallops joining the six arms, chain spines with side branches ending in
3-chain picots, a picot cluster at each tip, and a twisted-thread hanging loop knotted to one tip.
Every strand is real swept thread geometry (~0.9 mm thread)."""
import math, bmesh
from mathutils import Vector
import bpy
import xk

META = dict(name="Crocheted Snowflake Ornament", category="Tree Ornaments",
            real_size="~83 mm point to point (3.3 in), 72 mm flat to flat, ~2 mm thick; hanging loop adds ~55 mm (138 mm overall)",
            description="Six-armed thread-crochet lace snowflake in starched white size-10 cotton: 12-dc centre ring, "
                        "chain scallops, chain spines with picot-tipped side branches and tip picot clusters, "
                        "plus a twisted cotton hanging loop. All stitches are modelled as actual thread.",
            reference="Size-10 cotton thread-crochet snowflake patterns (Aunt Lydia's, Ravelry), blocked and starched")

TR = 0.00045        # thread radius (size 10 crochet cotton ~0.9 mm)
MM = 0.001
Z = Vector((0, 0, 1))

class Sweeper:
    def __init__(self, seg=7):
        self.bm = bmesh.new(); self.seg = seg
    def tube(self, pts, r=TR, closed=False):
        pts = [Vector(p) for p in pts]
        n = len(pts); rings = []
        for i, p in enumerate(pts):
            if closed:
                a, b = pts[(i - 1) % n], pts[(i + 1) % n]
            else:
                a, b = pts[max(i - 1, 0)], pts[min(i + 1, n - 1)]
            T = (b - a).normalized()
            N1 = T.cross(Z)
            if N1.length < 1e-6: N1 = T.cross(Vector((1, 0, 0)))
            N1.normalize(); N2 = N1.cross(T).normalized()
            rings.append([self.bm.verts.new(p + (N1 * math.cos(2 * math.pi * k / self.seg) + N2 * math.sin(2 * math.pi * k / self.seg)) * r)
                          for k in range(self.seg)])
        pairs = list(zip(rings, rings[1:])) + ([(rings[-1], rings[0])] if closed else [])
        s = self.seg
        for r0, r1 in pairs:
            for k in range(s):
                self.bm.faces.new((r0[k], r0[(k + 1) % s], r1[(k + 1) % s], r1[k]))
        if not closed:
            self.bm.faces.new(list(reversed(rings[0]))); self.bm.faces.new(rings[-1])

def polar(r, th, z=0.0):
    return Vector((r * MM * math.cos(th), r * MM * math.sin(th), z))

def resample(path, s):
    """point + tangent at arc length s along polyline."""
    acc = 0.0
    for a, b in zip(path, path[1:]):
        L = (b - a).length
        if acc + L >= s or b is path[-1]:
            t = min(max((s - acc) / L, 0), 1)
            return a.lerp(b, t), (b - a).normalized()
        acc += L

def plen(path):
    return sum((b - a).length for a, b in zip(path, path[1:]))

def chain(sw, path, link=2.2 * MM, tilt=0.38):
    """Crochet chain: interlocked oval loops along a polyline, alternately tilted about the path."""
    path = [Vector(p) for p in path]
    L = plen(path); n = max(1, round(L / link)); l = L / n
    for i in range(n):
        c, d = resample(path, (i + 0.5) * l)
        perp = Z.cross(d).normalized()
        tl = tilt if i % 2 else -tilt
        a, b = 0.64 * l, 0.36 * l
        side = perp * math.cos(tl) + Z * math.sin(tl)
        pts = [c + d * a * math.cos(2 * math.pi * j / 12) + side * b * math.sin(2 * math.pi * j / 12) + Z * TR * 0.6
               for j in range(12)]
        sw.tube(pts, closed=True)

def picot(sw, p, d, rad=1.25 * MM):
    """3-chain picot: small closed thread loop pointing along d, closed back at its base."""
    d = d.normalized(); perp = Z.cross(d)
    c = p + d * rad
    pts = [c + (d * math.cos(t) + perp * math.sin(t)) * rad + Z * (TR * 0.6 + 0.0002 * math.sin(2 * t))
           for t in [math.pi + 2 * math.pi * j / 14 for j in range(14)]]
    sw.tube(pts, closed=True)

def dc(sw, A, B):
    """Double crochet post: two parallel strands, a diagonal wrap across the middle and a top V loop."""
    d = (B - A).normalized(); perp = Z.cross(d); w = 0.42 * MM
    zb = Z * TR * 0.6
    for s in (-1, 1):
        sw.tube([A + perp * s * w * 0.6 + zb, (A + B) / 2 + perp * s * w + zb, B + perp * s * w * 0.8 + zb])
    m1 = A.lerp(B, 0.3); m2 = A.lerp(B, 0.62)
    sw.tube([m1 - perp * w * 1.3 + zb, (m1 + m2) / 2 + zb + Z * TR * 1.6, m2 + perp * w * 1.3 + zb])
    c = B + d * 0.35 * MM
    sw.tube([c + (perp * 1.05 * MM * math.cos(2 * math.pi * j / 12) + d * 0.5 * MM * math.sin(2 * math.pi * j / 12)) + zb + Z * TR * 0.5
             for j in range(12)], closed=True)

def build():
    cotton = xk.mat("Starched cotton", (0.9, 0.9, 0.87), rough=0.72, sheen=0.4, coat=0.15)
    sw = Sweeper(7)
    # magic ring, two passes of thread
    for rr, ph in ((2.0, 0.0), (2.35, 0.3)):
        sw.tube([polar(rr, ph + 2 * math.pi * j / 28, TR * 0.6) for j in range(28)], closed=True)
    # round 1: 12 double crochets
    for k in range(12):
        th = 2 * math.pi * k / 12 + math.pi / 12
        dc(sw, polar(2.2, th), polar(5.6, th))
    for k in range(6):
        th = math.pi / 2 + 2 * math.pi * k / 6      # arm 0 points +Y (hanging tip)
        # round 2: two dc leaning into the spine
        for s in (-1, 1):
            dc(sw, polar(6.6, th + s * 0.28), polar(11.0, th + s * 0.07))
        # chain-space scallop to the next arm with a centre picot
        th2 = th + 2 * math.pi / 6
        arc = [polar(12.0 + 5.5 * math.sin(math.pi * t / 10), th + (th2 - th) * t / 10) for t in range(11)]
        chain(sw, arc)
        mid = polar(17.5, (th + th2) / 2) + Z * TR * 0.6
        picot(sw, mid, polar(1, (th + th2) / 2))
        # spine chain
        spine = [polar(11.8, th), polar(38.5, th)]
        chain(sw, spine)
        # side branches with picots
        for (r0, ln) in ((19.0, 7.5), (29.0, 5.5)):
            for s in (-1, 1):
                a = th + s * math.radians(48)
                p0 = polar(r0, th); p1 = p0 + Vector((math.cos(a), math.sin(a), 0)) * ln * MM
                chain(sw, [p0, p1])
                picot(sw, p1 + Z * TR * 0.6, Vector((math.cos(a), math.sin(a), 0)))
        # tip picot cluster
        tip = polar(38.5, th) + Z * TR * 0.6
        for da in (-0.9, 0.0, 0.9):
            picot(sw, tip, Vector((math.cos(th + da), math.sin(th + da), 0)))
    # twisted two-ply hanging loop tied to the top tip (lies flat)
    tipy = 38.5 * MM + 2.5 * MM
    loop = []
    for j in range(61):
        t = j / 60
        ang = 2 * math.pi * t
        # teardrop loop: narrow at the knot, ~16 mm wide, 55 mm long
        x = 8.0 * MM * math.sin(ang) * (math.sin(ang / 2) ** 0.6)
        y = tipy + 55 * MM * math.sin(ang / 2) ** 1.4
        loop.append(Vector((x, y, 0)))
    for ply in (0, math.pi):
        pts = []
        for j in range(240):
            s = j / 239
            c, d = resample(loop, s * plen(loop) * 0.999)
            perp = Z.cross(d).normalized()
            tw = ply + s * 2 * math.pi * 70
            pts.append(c + (perp * math.cos(tw) + Z * math.sin(tw)) * 0.28 * MM + Z * 0.5 * MM)
        sw.tube(pts, r=0.30 * MM)
    # knot binding the loop to the tip
    for k in range(3):
        c = Vector((0, tipy + 0.6 * MM + k * 0.5 * MM, 0.55 * MM))
        sw.tube([c + Vector((1.0 * MM * math.cos(2 * math.pi * j / 12), 0.3 * MM * math.sin(2 * math.pi * j / 12) , 0.45 * MM * math.sin(2 * math.pi * j / 12)))
                 for j in range(12)], r=0.32 * MM, closed=True)
    bmesh.ops.recalc_face_normals(sw.bm, faces=sw.bm.faces)
    o = xk.from_bmesh("CrochetThread", sw.bm, cotton, smooth=True)
    # rest on Z=0 and centre on X/Y
    mn, mx = xk._bounds()
    o.location -= Vector(((mn.x + mx.x) / 2, (mn.y + mx.y) / 2, mn.z))
