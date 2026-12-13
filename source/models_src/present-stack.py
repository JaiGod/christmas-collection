"""Stack of three wrapped presents: large tartan box with red satin ribbon, mid-size candy-stripe box with
a single green band, small navy snowflake box with crossed red ribbon and a bow. Each box uses the same
real wrapping construction (folded/taped ends, back seam) from wrapped-gift-box."""
import os, math, importlib.util
import xk

META = dict(name="Stack of Presents", category="Gifts & Wrapping",
            real_size="Bottom 32 x 24 x 12 cm, middle 22 x 17 x 10 cm, top 13 x 13 x 11 cm; stack ~36 cm tall",
            description="Three wrapped presents of different sizes stacked and turned at slight angles: tartan paper with "
                        "1 in red satin ribbon, candy-stripe paper with a 5/8 in green band, navy snowflake paper with "
                        "5/8 in red ribbon and a tied bow. Real folded ends, back seams, tape.",
            reference="Common gift-box sizes (shirt/sweater box, mid box, small cube box), standard hand gift-wrap folds, "
                      "1 in and 5/8 in double-face satin ribbon")

def _wg():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wrapped-gift-box.py")
    spec = importlib.util.spec_from_file_location("wrapped_gift_box_helpers", p)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def build():
    wg = _wg()
    plaid = xk.image_mat("Wrapping paper - tartan", wg.paper_plaid(), rough=0.55)
    stripe = xk.image_mat("Wrapping paper - candy stripe", wg.paper_stripes(), rough=0.4, coat=0.2)
    navy = xk.image_mat("Wrapping paper - navy snowflake", wg.paper_navy_dots(), rough=0.45, coat=0.15)
    red = wg.satin("Satin ribbon - red", (0.36, 0.008, 0.015))
    green = wg.satin("Satin ribbon - green", (0.03, 0.20, 0.07))
    red2 = wg.satin("Satin ribbon - red (top)", (0.38, 0.01, 0.018))

    _, z1 = wg.wrapped_box("Bottom_", 0.32, 0.24, 0.12, plaid, red, w=0.025, tile=0.12, loc=(0, 0, 0), rotz=0.0)
    _, z2 = wg.wrapped_box("Middle_", 0.22, 0.17, 0.10, stripe, green, w=0.016, bands=("y",), band_shift=(0.05, 0.0),
                           tile=0.07, loc=(0.008, -0.006, z1 - 0.0001), rotz=math.radians(14))
    wg.wrapped_box("Top_", 0.13, 0.13, 0.11, navy, red2, w=0.016, tile=0.06, loc=(-0.006, -0.004, z2 - 0.0001),
                   rotz=math.radians(-22),
                   bow_kw=dict(loop_len=0.05, loop_h=0.024, loops=((0, 34), (180, 34), (90, 20), (270, 20)),
                               tails=((-55, 0.075), (-130, 0.068))))
