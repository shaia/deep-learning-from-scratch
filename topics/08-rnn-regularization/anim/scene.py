"""
Manim scene for Module 08 — RNN Regularization.

One story in six beats:
  1. Two kinds of arrows: unroll a 2-layer stacked LSTM through depth and time;
     vertical arrows carry activations up between layers, horizontal arrows
     carry memory forward in time.
  2. Naive per-step dropout: masking horizontal arrows fresh every step punches
     a new hole in memory every tick, collapsing survival as (1 - p)^dt and
     crossing L + T masks.
  3. Zaremba (2014) vs Variational (2016): Zaremba masks vertical arrows only
     (100% horizontal highway, L + 1 masks); Gal & Ghahramani lock one mask
     across all steps (flat 1 - p survival).
  4. Survival curves: measured Monte Carlo retention vs analytical formulas at
     p = 0.5 over lags dt = 0..15.
  5. 2-layer stacked LSTM results (from rnn_reg_assets.json): unregularized
     overfitting (val PPL ~7.1) vs naive memory collapse (0% closing-tag
     recall) vs Zaremba (val PPL ~2.7, 98% recall) & Variational (val PPL ~2.7),
     plus the dropout-rate U-curve.
  6. Next: encoder-decoder Seq2Seq (Module 09).

Data comes from rnn_reg_assets.json written by python/rnn_reg.py export_assets().
No LaTeX required — all labels use Text (Pango), not MathTex.

Render (from repo root):
    python -m manim -qm --media_dir topics/08-rnn-regularization/anim/media \
      topics/08-rnn-regularization/anim/scene.py RNNRegStory
"""

import json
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

C_ZAREMBA = "#009e73"   # green: clean horizontal highway
C_NAIVE = "#d81b60"     # crimson: naive per-step corruption
C_VAR = "#6d4aff"       # purple: variational locked mask
C_NONE = "#e69f00"      # amber: unregularized overfitting
C_BOX = "#2b3648"
C_INPUT = "#0072b2"

_HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.environ.get("RNN_REG_ASSETS", os.path.join(_HERE, "rnn_reg_assets.json"))
MONO = "Courier New"


def _load_assets():
    with open(ASSETS, encoding="utf-8") as fh:
        return json.load(fh)


def _label(text, size=20, color=WHITE, font=None):
    kw = {"font": font} if font else {}
    return Text(text, font_size=size, color=color, **kw)


def _title(text, sub=None):
    t = _label(text, size=32, color=WHITE).to_edge(UP, buff=0.38)
    if sub is None:
        return VGroup(t)
    s = _label(sub, size=19, color=GREY).next_to(t, DOWN, buff=0.14)
    return VGroup(t, s)


class RNNRegStory(Scene):
    def construct(self):
        assets = _load_assets()
        self._beat_unrolled_and_regimes()
        self._beat_survival(assets["survival"])
        self._beat_twins(assets["twins"])
        self._beat_sweep(assets["sweep"])
        self._beat_outro()

    def _build_grid(self, mode="clean"):
        """Return (boxes, v_edges, h_edges, io_labels) for an L=2 x T=5 grid."""
        T, L = 5, 2
        dx, dy = 2.05, 1.45
        x0 = -dx * (T - 1) / 2.0
        y_base = -1.2

        boxes = VGroup()
        centers = {}
        for l in range(L):
            for t in range(T):
                cx = x0 + t * dx
                cy = y_base + l * dy
                centers[(l, t)] = (cx, cy)
                box = RoundedRectangle(
                    corner_radius=0.12, width=1.15, height=0.68,
                    stroke_color=WHITE, stroke_width=1.8,
                    fill_color=C_BOX, fill_opacity=0.85,
                ).move_to([cx, cy, 0])
                lbl = _label(f"h{l+1}[{t}]", size=16, color=WHITE, font=MONO).move_to(box)
                boxes.add(VGroup(box, lbl))

        io_labels = VGroup()
        v_edges = VGroup()
        h_edges = VGroup()

        v_color = C_INPUT if mode == "clean" else (C_VAR if mode == "variational" else C_NAIVE)
        v_dashed = mode != "clean"

        for t in range(T):
            cx, y0 = centers[(0, t)]
            _, y1 = centers[(1, t)]
            xin = _label(f"x[{t}]", size=17, color=C_INPUT, font=MONO).move_to([cx, y0 - 1.05, 0])
            yout = _label(f"y[{t}]", size=17, color=WHITE, font=MONO).move_to([cx, y1 + 1.05, 0])
            io_labels.add(xin, yout)

            # Vertical arrows: x -> h1, h1 -> h2, h2 -> y
            segs = [
                ([cx, y0 - 0.80, 0], [cx, y0 - 0.36, 0]),
                ([cx, y0 + 0.36, 0], [cx, y1 - 0.36, 0]),
                ([cx, y1 + 0.36, 0], [cx, y1 + 0.80, 0]),
            ]
            for a, b in segs:
                if v_dashed:
                    v_edges.add(DashedLine(a, b, color=v_color, stroke_width=3.2, dash_length=0.10))
                else:
                    v_edges.add(Arrow(a, b, buff=0, color=v_color, stroke_width=3.0, max_tip_length_to_length_ratio=0.28))

        for l in range(L):
            for t in range(T - 1):
                cx0, cy = centers[(l, t)]
                cx1, _ = centers[(l, t + 1)]
                a, b = [cx0 + 0.60, cy, 0], [cx1 - 0.60, cy, 0]
                if mode in ("clean", "zaremba"):
                    h_edges.add(Arrow(a, b, buff=0, color=C_ZAREMBA, stroke_width=3.6, max_tip_length_to_length_ratio=0.22))
                elif mode == "naive":
                    h_edges.add(DashedLine(a, b, color=C_NAIVE, stroke_width=3.4, dash_length=0.10))
                else:  # variational
                    h_edges.add(DashedLine(a, b, color=C_VAR, stroke_width=3.4, dash_length=0.16))

        return VGroup(boxes, io_labels), v_edges, h_edges

    def _beat_unrolled_and_regimes(self):
        # Beat 1: Two kinds of arrows
        hdr = _title(
            "Module 08: RNN Regularization",
            "Unroll a 2-layer stacked LSTM: vertical (depth) vs horizontal (time)",
        )
        base, v_clean, h_clean = self._build_grid("clean")
        note = _label(
            "Vertical arrows: inter-layer   |   Horizontal arrows: recurrent memory highway",
            size=19, color=GREY,
        ).to_edge(DOWN, buff=0.45)

        self.play(FadeIn(hdr), FadeIn(base), Create(v_clean), Create(h_clean), FadeIn(note))
        self.wait(1.6)

        # Beat 2: Naive per-step dropout
        hdr2 = _title(
            "Naive Per-Step Dropout Breaks Memory",
            "Fresh mask on horizontal arrows every tick -> survival = (1 - p)^dt -> 0",
        )
        _, v_naive, h_naive = self._build_grid("naive")
        note2 = _label(
            "Path x[0] -> y[4] crosses L + T = 7 independent masks (at T = 35: 37 masks!)",
            size=19, color=C_NAIVE,
        ).to_edge(DOWN, buff=0.45)
        self.play(
            FadeOut(hdr), FadeIn(hdr2),
            FadeOut(v_clean), FadeIn(v_naive),
            FadeOut(h_clean), FadeIn(h_naive),
            FadeOut(note), FadeIn(note2),
        )
        self.wait(2.0)

        # Beat 3a: Zaremba et al. (2014)
        hdr3 = _title(
            "Zaremba, Sutskever & Vinyals (2014)",
            "Apply dropout ONLY to vertical non-recurrent arrows — horizontal highway stays 100% clean",
        )
        _, v_zar, h_zar = self._build_grid("zaremba")
        note3 = _label(
            "Path x[0] -> y[T-1] always crosses only L + 1 = 3 vertical masks, for ANY length T",
            size=19, color=C_ZAREMBA,
        ).to_edge(DOWN, buff=0.45)
        self.play(
            FadeOut(hdr2), FadeIn(hdr3),
            FadeOut(v_naive), FadeIn(v_zar),
            FadeOut(h_naive), FadeIn(h_zar),
            FadeOut(note2), FadeIn(note3),
        )
        self.wait(2.0)

        # Beat 3b: Gal & Ghahramani (2016)
        hdr4 = _title(
            "Gal & Ghahramani (2016): Variational Dropout",
            "Sample ONE locked mask per sequence and reuse it at every step t = 0..T-1",
        )
        _, v_var, h_var = self._build_grid("variational")
        note4 = _label(
            "Regularizes recurrent weights Wh too, while holding survival flat at 1 - p",
            size=19, color=C_VAR,
        ).to_edge(DOWN, buff=0.45)
        self.play(
            FadeOut(hdr3), FadeIn(hdr4),
            FadeOut(v_zar), FadeIn(v_var),
            FadeOut(h_zar), FadeIn(h_var),
            FadeOut(note3), FadeIn(note4),
        )
        self.wait(2.0)
        self.play(FadeOut(hdr4), FadeOut(base), FadeOut(v_var), FadeOut(h_var), FadeOut(note4))

    def _beat_survival(self, surv):
        hdr = _title(
            "Memory Survival Across Time Lag (p = 0.50)",
            "Analytical survival curves + 2,000-unit Monte Carlo retention",
        )
        dts = surv["dts"]
        ax = Axes(
            x_range=[0, max(dts), 3], y_range=[0, 1.08, 0.25],
            x_length=9.6, y_length=4.2,
            tips=False,
            axis_config={"color": GREY, "include_ticks": True, "include_numbers": False},
        ).shift(DOWN * 0.35)
        ticks = VGroup()
        for xv in range(0, max(dts) + 1, 3):
            ticks.add(_label(str(xv), size=14, color=GREY, font=MONO).next_to(ax.c2p(xv, 0), DOWN, buff=0.14))
        for yv in (0.0, 0.25, 0.5, 0.75, 1.0):
            ticks.add(_label(f"{int(yv * 100)}%", size=14, color=GREY, font=MONO).next_to(ax.c2p(0, yv), LEFT, buff=0.14))
        xlab = _label("Time lag dt (steps)", size=18, color=GREY).next_to(ax, DOWN, buff=0.45)
        ylab = _label("Survival fraction", size=18, color=GREY).rotate(1.5708).next_to(ax, LEFT, buff=0.68)

        c_zar = ax.plot_line_graph(dts, surv["zaremba_theory"], line_color=C_ZAREMBA, add_vertex_dots=False, stroke_width=4)
        c_var = ax.plot_line_graph(dts, surv["variational_theory"], line_color=C_VAR, add_vertex_dots=False, stroke_width=4)
        c_nai = ax.plot_line_graph(dts, surv["naive_theory"], line_color=C_NAIVE, add_vertex_dots=False, stroke_width=4)

        dots = VGroup()
        for dt, mv, mn in zip(dts, surv["variational_mc"], surv["naive_mc"]):
            dots.add(Dot(ax.c2p(dt, mv), radius=0.055, color=C_VAR))
            dots.add(Dot(ax.c2p(dt, mn), radius=0.055, color=C_NAIVE))

        leg = VGroup(
            _label("Zaremba: 100% (horizontal clean)", size=18, color=C_ZAREMBA),
            _label("Variational: 1 - p = 50% (locked)", size=18, color=C_VAR),
            _label("Naive: (1 - p)^dt -> 0.003%", size=18, color=C_NAIVE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([2.6, 0.85, 0])

        self.play(FadeIn(hdr), Create(ax), FadeIn(ticks), FadeIn(xlab), FadeIn(ylab))
        self.play(Create(c_zar), Create(c_var), Create(c_nai), FadeIn(dots), FadeIn(leg))
        self.wait(2.4)
        self.play(FadeOut(hdr), FadeOut(ax), FadeOut(ticks), FadeOut(xlab), FadeOut(ylab),
                  FadeOut(c_zar), FadeOut(c_var), FadeOut(c_nai), FadeOut(dots), FadeOut(leg))

    def _beat_twins(self, twins):
        hdr = _title(
            "2-Layer Stacked LSTM: Four Twins From Identical Weights",
            "Bracket-agreement grammar (48 train seqs, 128 val seqs, T = 11, H = 24)",
        )
        # Left panel: Val PPL bars; Right panel: Closing-tag recall (%)
        order = [
            ("none", "None (p=0)", C_NONE),
            ("naive", "Naive (p=0.5)", C_NAIVE),
            ("zaremba", "Zaremba (p=0.5)", C_ZAREMBA),
            ("variational", "Variational (p=0.35)", C_VAR),
        ]
        left_title = _label("Validation Perplexity (lower is better)", size=20, color=WHITE).move_to([-3.2, 1.85, 0])
        right_title = _label("Long-Range Closing-Tag Recall (%)", size=20, color=WHITE).move_to([3.2, 1.85, 0])

        max_ppl = max(twins[k]["va_ppl"] for k, _, _ in order)
        bars_l = VGroup()
        bars_r = VGroup()
        y_top = 1.1
        row_h = 0.92
        for idx, (key, name, col) in enumerate(order):
            y = y_top - idx * row_h
            t = twins[key]
            # Left bar (Val PPL)
            w_ppl = max(0.25, 3.6 * (t["va_ppl"] / max_ppl))
            r_ppl = Rectangle(width=w_ppl, height=0.42, fill_color=col, fill_opacity=0.85, stroke_width=0)
            r_ppl.move_to([-4.2 + w_ppl / 2.0, y, 0])
            lbl_l = _label(name, size=16, color=GREY).next_to([-4.3, y, 0], LEFT, buff=0.12)
            val_l = _label(f"{t['va_ppl']:.2f} (tr {t['tr_ppl']:.2f})", size=16, color=WHITE, font=MONO).next_to(r_ppl, RIGHT, buff=0.14)
            bars_l.add(lbl_l, r_ppl, val_l)

            # Right bar (Closing-tag accuracy)
            acc = t["va_close"]
            w_acc = max(0.08, 3.6 * acc)
            r_acc = Rectangle(width=w_acc, height=0.42, fill_color=col, fill_opacity=0.85, stroke_width=0)
            r_acc.move_to([1.3 + w_acc / 2.0, y, 0])
            val_r = _label(f"{acc*100:.1f}%", size=17, color=WHITE, font=MONO).next_to(r_acc, RIGHT, buff=0.14)
            bars_r.add(r_acc, val_r)

        caption = _label(
            "None overfits (PPL 7.1)  |  Naive kills memory (0%)  |  Zaremba & Variational win (PPL ~2.7)",
            size=18, color=GREY,
        ).to_edge(DOWN, buff=0.45)

        self.play(FadeIn(hdr), FadeIn(left_title), FadeIn(right_title))
        self.play(FadeIn(bars_l), FadeIn(bars_r), FadeIn(caption))
        self.wait(2.8)
        self.play(FadeOut(hdr), FadeOut(left_title), FadeOut(right_title),
                  FadeOut(bars_l), FadeOut(bars_r), FadeOut(caption))

    def _beat_sweep(self, sweep):
        hdr = _title(
            "Dropout Rate Sweep: Overfitting -> Sweet Spot -> Underfitting",
            "Validation perplexity across p = 0.0 .. 0.8 (measured on our 2-layer stacked LSTM)",
        )
        ps = sweep["ps"]
        y_zar = [r["va_ppl"] for r in sweep["zaremba"]]
        y_var = [r["va_ppl"] for r in sweep["variational"]]
        y_nai = [r["va_ppl"] for r in sweep["naive"]]
        ymax = max(max(y_zar), max(y_var), max(y_nai)) * 1.1

        y_top = int(ymax + 1.0)
        ax = Axes(
            x_range=[0.0, 0.85, 0.2], y_range=[2.0, y_top, 1.5],
            x_length=9.2, y_length=4.1,
            tips=False,
            axis_config={"color": GREY, "include_ticks": True, "include_numbers": False},
        ).shift(DOWN * 0.35)
        ticks = VGroup()
        for xv in (0.0, 0.2, 0.4, 0.6, 0.8):
            ticks.add(_label(f"{xv:.1f}", size=14, color=GREY, font=MONO).next_to(ax.c2p(xv, 2.0), DOWN, buff=0.14))
        for yv in (2.0, 3.5, 5.0, 6.5, 8.0):
            if yv <= y_top:
                ticks.add(_label(f"{yv:.1f}", size=14, color=GREY, font=MONO).next_to(ax.c2p(0.0, yv), LEFT, buff=0.14))
        xlab = _label("Dropout probability p", size=18, color=GREY).next_to(ax, DOWN, buff=0.45)
        ylab = _label("Validation PPL", size=18, color=GREY).rotate(1.5708).next_to(ax, LEFT, buff=0.65)

        g_zar = ax.plot_line_graph(ps, y_zar, line_color=C_ZAREMBA, stroke_width=4, vertex_dot_radius=0.06)
        g_var = ax.plot_line_graph(ps, y_var, line_color=C_VAR, stroke_width=4, vertex_dot_radius=0.06)
        g_nai = ax.plot_line_graph(ps, y_nai, line_color=C_NAIVE, stroke_width=3.5, vertex_dot_radius=0.06)

        leg = VGroup(
            _label("Zaremba (vertical only)", size=18, color=C_ZAREMBA),
            _label("Variational (locked mask)", size=18, color=C_VAR),
            _label("Naive (all edges)", size=18, color=C_NAIVE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([2.8, 1.0, 0])

        self.play(FadeIn(hdr), Create(ax), FadeIn(ticks), FadeIn(xlab), FadeIn(ylab))
        self.play(Create(g_zar), Create(g_var), Create(g_nai), FadeIn(leg))
        self.wait(2.4)
        self.play(FadeOut(hdr), FadeOut(ax), FadeOut(ticks), FadeOut(xlab), FadeOut(ylab),
                  FadeOut(g_zar), FadeOut(g_var), FadeOut(g_nai), FadeOut(leg))

    def _beat_outro(self):
        t1 = _label("Keep the horizontal highway clean (Zaremba 2014)", size=28, color=C_ZAREMBA)
        t2 = _label("or lock one mask across time (Gal & Ghahramani 2016).", size=28, color=C_VAR)
        t3 = _label("Next: Encoder-Decoder Seq2Seq (Module 09)", size=22, color=GREY)
        grp = VGroup(t1, t2, t3).arrange(DOWN, buff=0.4)
        self.play(FadeIn(grp))
        self.wait(2.0)
        self.play(FadeOut(grp))
