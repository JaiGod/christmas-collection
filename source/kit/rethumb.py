"""Re-render full-quality thumbnails from saved .blend files: python3 kit/rethumb.py [slug ...]"""
import sys, os, glob, bpy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xk
os.environ.pop("XK_PREVIEW", None)
slugs = sys.argv[1:] or sorted(os.path.basename(p)[:-6] for p in glob.glob(os.path.join(xk.OUT, "blend", "*.blend")))
os.makedirs(os.path.join(xk.OUT, "thumbs_hq"), exist_ok=True)
for s in slugs:
    dst = os.path.join(xk.OUT, "thumbs_hq", s + ".jpg")
    if os.path.exists(dst): continue
    try:
        bpy.ops.wm.open_mainfile(filepath=os.path.join(xk.OUT, "blend", s + ".blend"))
        xk._mats.clear()
        mn, mx = xk._bounds()
        xk.studio(bpy.context.scene, mn, mx)
        xk.render_thumb(dst, res=640, samples=40)
        print("OK", s, flush=True)
    except Exception as e:
        print("FAIL", s, e, flush=True)
