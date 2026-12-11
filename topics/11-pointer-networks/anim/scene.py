"""
Manim scene for Module 11 — Pointer Networks (Vinyals, Fortunato & Jaitly 2015).

One story in five beats:
  1. Fixed-vocab wall vs Attention-as-a-Pointer: deleting c_i and W_o makes the
     output vocabulary dynamically equal to {0..n-1} with zero parameters depending on n.
  2. -inf Feasibility Masking (Example 1): unmasked softmax leaks 93.2% onto
     already-visited cities; -inf masking zeros them out identically.
  3. Real combinatorial geometry from pointer_assets.json: a real zero-shot
     n = 12 Euclidean TSP tour (trained ONLY on n in {4, 5, 6}!) alongside an
     exact 2D Convex Hull pointer sequence.
  4. Zero-shot size generalisation curve (n = 5, 8, 12, 16): Random vs PointerNet
     vs Nearest-Neighbour Teacher, with the Fixed-Vocab V = 6 wall marked.
  5. Next: Order Matters — making the encoder permutation-invariant (Module 12).

Data comes from pointer_assets.json written by python/pointer.py export_assets().
No LaTeX required — all labels use Text (Pango), not MathTex.

Render (from repo root):
    python -m manim -qm --media_dir topics/11-pointer-networks/anim/media \
      topics/11-pointer-networks/anim/scene.py PointerStory
"""

import json
import math
import os

from manim import (
    DOWN,
    GREY,
    LEFT,
    RIGHT,
    UP,
    WHITE,
    Arrow,
    Axes,
    Create,
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    Line,
    Rectangle,
    RoundedRectangle,
    Scene,
    Text,
    VGroup,
)

C_PTR = "#10b981"       # emerald: PointerNet winner
C_REF = "#3b82f6"       # royal blue: NN TSP teacher / encoder
C_FIX = "#ef4444"       # red: fixed-vocab wall / illegal repeat
C_AMBER = "#f59e0b"     # amber: convex hull / attention pointer
C_SKY = "#38bdf8"       # sky: highlights
C_BOX = "#1e293b"

_HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.environ.get("POINTER_ASSETS", os.path.join(_HERE, "pointer_assets.json"))
MONO = "Courier New"


def _load_assets():
    with open(ASSETS, encoding="utf-8") as fh:
        return json.load(fh)


def _label(text, size=20, color=WHITE, font=None):
    kw = {"font": font} if font else {}
    return Text(text, font_size=size, color=color, **kw)


def _title(text, sub=None):
    t = _label(text, size=30, color=WHITE).to_edge(UP, buff=0.35)
    if sub is None:
        return VGroup(t)
    s = _label(sub, size=17, color=GREY).next_to(t, DOWN, buff=0.14)
    return VGroup(t, s)


class PointerStory(Scene):
    def construct(self):
        assets = _load_assets()
        self._beat_vocab_wall()
        self._beat_masking()
        self._beat_geometry(assets["pointer"]["sweep"][2], assets["hull_demo"])
        self._beat_scaling(assets["fixed"], assets["pointer"])
        self._beat_outro()

    def _beat_vocab_wall(self):
        hdr = _title(
            "Module 11: Pointer Networks (Vinyals et al. 2015)",
            "Delete the static V-way softmax W_o: point directly at variable-length input indices {0..n-1}",
        )

        # Left: Fixed-vocab Seq2Seq wall
        l_hdr = _label("Module 10: Fixed Softmax W_o (V = 6)", size=18, color=C_FIX).move_to([-3.35, 1.65, 0])
        l_box = RoundedRectangle(corner_radius=0.12, width=4.8, height=2.55,
                                 stroke_color=C_FIX, stroke_width=2.4,
                                 fill_color=C_BOX, fill_opacity=0.9).move_to([-3.35, -0.05, 0])
        l_txt = VGroup(
            _label("c_i = sum_j alpha_ij e_j", size=15, color=GREY, font=MONO),
            _label("logits = W_o * [d_i; c_i]  in R^6", size=15, color=WHITE, font=MONO),
            _label("n = 5  -> OK (5 <= 6)", size=15, color=C_AMBER, font=MONO),
            _label("n = 12 -> IMPOSSIBLE!", size=16, color=C_FIX, font=MONO),
            _label("Cannot emit index 6..11", size=14, color=GREY),
        ).arrange(DOWN, buff=0.16).move_to(l_box)

        div = Line([0.0, 1.9, 0], [0.0, -2.0, 0], color=GREY, stroke_opacity=0.35)

        # Right: Pointer Network
        r_hdr = _label("Module 11: PointerHead (0 params depend on n!)", size=18, color=C_PTR).move_to([3.35, 1.65, 0])
        r_box = RoundedRectangle(corner_radius=0.12, width=4.9, height=2.55,
                                 stroke_color=C_PTR, stroke_width=2.6,
                                 fill_color=C_BOX, fill_opacity=0.9).move_to([3.35, -0.05, 0])
        r_txt = VGroup(
            _label("u_j^i = v^T tanh(W_1 e_j + W_2 d_i)", size=15, color=WHITE, font=MONO),
            _label("P(C_i = j) = softmax(mask(u^i))_j", size=15, color=C_PTR, font=MONO),
            _label("Params: d_a*(2H + 1) = O(1) in n", size=15, color=C_SKY, font=MONO),
            _label("Train n=4..6 -> Test n=8, 12, 16!", size=15, color=C_AMBER, font=MONO),
            _label("Zero-shot size generalisation", size=14, color=GREY),
        ).arrange(DOWN, buff=0.16).move_to(r_box)

        foot = _label("Attention weights ARE the output distribution over {P_0 .. P_{n-1}}", size=18, color=C_AMBER).to_edge(DOWN, buff=0.45)
        self.play(FadeIn(hdr), FadeIn(l_hdr), FadeIn(l_box), FadeIn(l_txt), Create(div))
        self.wait(0.8)
        self.play(FadeIn(r_hdr), FadeIn(r_box), FadeIn(r_txt), FadeIn(foot))
        self.wait(2.5)
        self.play(FadeOut(hdr), FadeOut(l_hdr), FadeOut(l_box), FadeOut(l_txt), FadeOut(div),
                  FadeOut(r_hdr), FadeOut(r_box), FadeOut(r_txt), FadeOut(foot))

    def _beat_masking(self):
        hdr = _title(
            "Enforcing Valid Permutations With -inf Logit Masking",
            "Raw logits u = [5.0, 2.0, 1.0, 4.5, 2.0] with cities P1 & P4 already visited",
        )
        names = ["P1 (vis)", "P2", "P3", "P4 (vis)", "P5"]
        u = [5.0, 2.0, 1.0, 4.5, 2.0]
        ex_un = [math.exp(v - 5.0) for v in u]
        p_un = [v / sum(ex_un) for v in ex_un]
        ex_mk = [0.0, math.exp(0.0), math.exp(-1.0), 0.0, math.exp(0.0)]
        p_mk = [v / sum(ex_mk) for v in ex_mk]

        def build_bars(probs, title_s, title_c, ox, visited_red):
            grp = VGroup(_label(title_s, size=18, color=title_c).move_to([ox, 1.75, 0]))
            base_y = -1.55
            grp.add(Line([ox - 2.3, base_y, 0], [ox + 2.3, base_y, 0], color=GREY, stroke_width=1.8))
            for j, (nm, pr) in enumerate(zip(names, probs)):
                cx = ox - 1.8 + j * 0.90
                h = max(0.04, 2.9 * pr)
                is_vis = j in (0, 3)
                col = C_FIX if (is_vis and visited_red) else (GREY if is_vis else C_PTR)
                rect = Rectangle(width=0.58, height=h, fill_color=col, fill_opacity=0.88, stroke_width=0).move_to([cx, base_y + h / 2.0, 0])
                lbl = _label(nm.split()[0], size=14, color=C_FIX if is_vis else WHITE, font=MONO).move_to([cx, base_y - 0.28, 0])
                val = _label(f"{pr*100:.1f}%", size=13, color=WHITE if pr > 0 else GREY, font=MONO).next_to(rect, UP, buff=0.08)
                grp.add(rect, lbl, val)
            return grp

        g_left = build_bars(p_un, "Unmasked: 93.2% illegal repeat!", C_FIX, -3.25, True)
        g_right = build_bars(p_mk, "Masked (-inf): 0.0% repeat, sum = 1", C_PTR, 3.25, False)
        arr = Arrow([-0.65, 0.0, 0], [0.65, 0.0, 0], buff=0, color=C_AMBER, stroke_width=3.5)
        arr_lbl = _label("u_vis = -inf", size=14, color=C_AMBER, font=MONO).next_to(arr, UP, buff=0.12)
        foot = _label("On 2D TSP (n=5): Unmasked valid tours = 0.0%   ->   Masked (-inf) valid tours = 100.0%", size=17, color=C_SKY).to_edge(DOWN, buff=0.38)

        self.play(FadeIn(hdr), FadeIn(g_left))
        self.wait(0.9)
        self.play(Create(arr), FadeIn(arr_lbl), FadeIn(g_right), FadeIn(foot))
        self.wait(2.5)
        self.play(FadeOut(hdr), FadeOut(g_left), FadeOut(arr), FadeOut(arr_lbl), FadeOut(g_right), FadeOut(foot))

    def _beat_geometry(self, row12, hull_demo):
        hdr = _title(
            "Combinatorial Geometry as Pointer Sequences",
            "Left: REAL zero-shot n=12 TSP tour (trained ONLY on n=4..6)  |  Right: 2D Convex Hull",
        )

        # Helper to map [0,1]^2 into box centered at (ox, oy) with side S
        def map_pt(p, ox, oy, side):
            return [ox + (p[0] - 0.5) * side, oy + (p[1] - 0.5) * side, 0]

        side = 3.65
        # Left panel: zero-shot n=12 TSP tour
        lx, ly = -3.35, -0.30
        l_frame = RoundedRectangle(corner_radius=0.1, width=side + 0.55, height=side + 0.55,
                                   stroke_color=C_PTR, stroke_width=2.0, fill_color=C_BOX, fill_opacity=0.6).move_to([lx, ly, 0])
        l_cap = _label(f"Zero-Shot TSP (n=12, gap={row12['gap_pct']:+.1f}%)", size=16, color=C_PTR).next_to(l_frame, UP, buff=0.14)
        pts12 = row12["sample_pts"]
        ord12 = row12["sample_pred"]
        tsp_dots = VGroup()
        for j, p in enumerate(pts12):
            pos = map_pt(p, lx, ly, side)
            tsp_dots.add(Dot(pos, radius=0.07, color=WHITE))
            tsp_dots.add(_label(str(j), size=12, color=C_SKY, font=MONO).move_to([pos[0] + 0.16, pos[1] + 0.14, 0]))
        tsp_edges = VGroup()
        for t in range(len(ord12)):
            a = map_pt(pts12[ord12[t]], lx, ly, side)
            b = map_pt(pts12[ord12[(t + 1) % len(ord12)]], lx, ly, side)
            tsp_edges.add(Line(a, b, color=C_PTR, stroke_width=2.8))

        # Right panel: 2D Convex Hull
        rx, ry = 3.35, -0.30
        r_frame = RoundedRectangle(corner_radius=0.1, width=side + 0.55, height=side + 0.55,
                                   stroke_color=C_AMBER, stroke_width=2.0, fill_color=C_BOX, fill_opacity=0.6).move_to([rx, ry, 0])
        hpts = hull_demo["points"]
        hidx = hull_demo["hull"]
        hset = set(hidx)
        r_cap = _label(f"2D Convex Hull ({len(hidx)}/{len(hpts)} hull vertices)", size=16, color=C_AMBER).next_to(r_frame, UP, buff=0.14)
        hull_dots = VGroup()
        for j, p in enumerate(hpts):
            pos = map_pt(p, rx, ry, side)
            col = C_AMBER if j in hset else GREY
            hull_dots.add(Dot(pos, radius=0.075 if j in hset else 0.055, color=col))
            hull_dots.add(_label(f"P{j}", size=11, color=col, font=MONO).move_to([pos[0] + 0.18, pos[1] + 0.14, 0]))
        hull_edges = VGroup()
        for t in range(len(hidx)):
            a = map_pt(hpts[hidx[t]], rx, ry, side)
            b = map_pt(hpts[hidx[(t + 1) % len(hidx)]], rx, ry, side)
            hull_edges.add(Line(a, b, color=C_AMBER, stroke_width=3.0))

        self.play(FadeIn(hdr), FadeIn(l_frame), FadeIn(l_cap), FadeIn(tsp_dots),
                  FadeIn(r_frame), FadeIn(r_cap), FadeIn(hull_dots))
        self.play(Create(tsp_edges), Create(hull_edges), run_time=1.8)
        self.wait(2.4)
        self.play(FadeOut(hdr), FadeOut(l_frame), FadeOut(l_cap), FadeOut(tsp_dots), FadeOut(tsp_edges),
                  FadeOut(r_frame), FadeOut(r_cap), FadeOut(hull_dots), FadeOut(hull_edges))

    def _beat_scaling(self, fixed, ptr):
        hdr = _title(
            "Zero-Shot Size Generalisation Across n = 5, 8, 12, 16",
            "Trained ONLY on n in {4, 5, 6}: PointerNet slashes tour length 30%-48% below random at unseen n",
        )
        sweep = ptr["sweep"]
        ns = [r["n"] for r in sweep]
        y_rnd = [r["rand_len"] for r in sweep]
        y_ptr = [r["mean_len"] for r in sweep]
        y_ref = [r["ref_len"] for r in sweep]

        ax = Axes(
            x_range=[4, 17, 2], y_range=[0.0, 9.2, 2.0],
            x_length=9.2, y_length=4.0, tips=False,
            axis_config={"color": GREY, "include_ticks": True, "include_numbers": False},
        ).shift(DOWN * 0.35)
        ticks = VGroup()
        for xv in ns:
            ticks.add(_label(f"n={xv}", size=14, color=GREY, font=MONO).next_to(ax.c2p(xv, 0), DOWN, buff=0.14))
        for yv in (0, 2, 4, 6, 8):
            ticks.add(_label(str(yv), size=14, color=GREY, font=MONO).next_to(ax.c2p(4, yv), LEFT, buff=0.14))
        ylab = _label("Mean closed tour length", size=17, color=GREY).rotate(1.5708).next_to(ax, LEFT, buff=0.62)

        wall = DashedLine(ax.c2p(6.5, 0), ax.c2p(6.5, 9.0), color=C_FIX, stroke_width=2.4)
        wall_lbl = _label("Fixed V=6 wall -> zero-shot", size=14, color=C_FIX).next_to(ax.c2p(6.5, 8.6), RIGHT, buff=0.12)

        g_rnd = ax.plot_line_graph(ns, y_rnd, line_color=GREY, stroke_width=3.2, vertex_dot_radius=0.06)
        g_ptr = ax.plot_line_graph(ns, y_ptr, line_color=C_PTR, stroke_width=4.0, vertex_dot_radius=0.07)
        g_ref = ax.plot_line_graph(ns, y_ref, line_color=C_REF, stroke_width=3.2, vertex_dot_radius=0.06)
        fx_dot = Dot(ax.c2p(5, fixed["len_n5"]), radius=0.09, color=C_FIX)

        leg = VGroup(
            _label("Random permutation", size=16, color=GREY),
            _label("Fixed-vocab V=6 (n<=6 only)", size=16, color=C_FIX),
            _label("PointerNet zero-shot (100% valid)", size=16, color=C_PTR),
            _label("Nearest-neighbour TSP teacher", size=16, color=C_REF),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([-1.8, 0.85, 0])

        self.play(FadeIn(hdr), Create(ax), FadeIn(ticks), FadeIn(ylab), Create(wall), FadeIn(wall_lbl))
        self.play(Create(g_rnd), Create(g_ptr), Create(g_ref), FadeIn(fx_dot), FadeIn(leg))
        self.wait(2.8)
        self.play(FadeOut(hdr), FadeOut(ax), FadeOut(ticks), FadeOut(ylab), FadeOut(wall), FadeOut(wall_lbl),
                  FadeOut(g_rnd), FadeOut(g_ptr), FadeOut(g_ref), FadeOut(fx_dot), FadeOut(leg))

    def _beat_outro(self):
        t1 = _label("Attention as an output pointer conquers variable vocabularies,", size=24, color=WHITE)
        t2 = _label("yet the RNN encoder still depends on the order of input points!", size=24, color=C_AMBER)
        t3 = _label("Next: Order Matters — Permutation-Invariant Set Encoders (Module 12)", size=21, color=C_SKY)
        grp = VGroup(t1, t2, t3).arrange(DOWN, buff=0.38)
        self.play(FadeIn(grp))
        self.wait(2.0)
        self.play(FadeOut(grp))
