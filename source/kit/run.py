import sys, os, importlib.util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xk

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    nothumb = "--nothumb" in sys.argv
    slug = args[0]
    path = os.path.join(xk.ROOT, "models_src", slug + ".py")
    spec = importlib.util.spec_from_file_location(slug.replace("-", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    xk.reset(); xk._mats.clear()
    spec.loader.exec_module(mod)
    mod.build()
    xk.finish(slug, mod.META, thumb=not nothumb)

main()
