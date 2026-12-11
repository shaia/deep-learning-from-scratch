"""
Manim scene for Module 09 — Seq2Seq (Encoder-Decoder, Thought Vectors,
Source Reversal, Exposure Bias, and Beam Search).

One story in six beats:
  1. Encoder-Decoder architecture: Encoder LSTM reads x_0..x_5 into a single
     fixed-size thought vector v = (h_T, c_T), which initializes the Decoder
     emitting y_0..y_5 + <eos>.
  2. Source Reversal magic (Sutskever, Vinyals & Le 2014): show the aligned
     arc x_0 -> y_0 collapsing from lag T = 6 down to lag 1 while the average
     lag stays identically T = 6.
  3. Measured learning curves & results (from seq2seq_assets.json): Forward vs
     Reversed on our monotonic Caesar-shift Seq2Seq LSTM (T = 8, H = 40),
     showing both the Reversal lift AND the Teacher-Forced vs Autoregressive
     exposure-bias gap.
  4. The Fixed-Vector Information Bottleneck: exact-sequence accuracy across
     source lengths T = 4..12 at fixed H = 40 for Forward vs Reversed.
  5. Greedy Trap vs Beam Search (B = 2): A->B (0.24) vs B->C (0.36).
  6. Next: Bahdanau Attention breaks the bottleneck (Module 10).

Data comes from seq2seq_assets.json written by python/seq2seq.py export_assets().
No LaTeX required — all labels use Text (Pango), not MathTex.

Render (from repo root):
    python -m manim -qm --media_dir topics/09-seq2seq/anim/media \
      topics/09-seq2seq/anim/scene.py Seq2SeqStory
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
    Circle,
    Create,
    CurvedArrow,
    FadeIn,
    FadeOut,
    Line,
    Rectangle,
    RoundedRectangle,
    Scene,
    Text,
    VGroup,
)

C_ENC = "#0072b2"       # blue: encoder
C_DEC = "#009e73"       # green: decoder / reversed winner
C_THOUGHT = "#6d4aff"   # purple: thought vector v
C_FWD = "#d81b60"       # crimson: forward source / greedy trap
C_AMBER = "#e69f00"     # amber: teacher forcing / exposure bias
C_BOX = "#243042"

_HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.environ.get("SEQ2SEQ_ASSETS", os.path.join(_HERE, "seq2seq_assets.json"))
MONO = "Courier New"


def _load_assets():
    with open(ASSETS, encoding="utf-8") as fh:
        return json.load(fh)


def _label(text, size=20, color=WHITE, font=None):
    kw = {"font": font} if font else {}
    return Text(text, font_size=size, color=color, **kw)


def _title(text, sub=None):
    t = _label(text, size=31, color=WHITE).to_edge(UP, buff=0.35)
    if sub is None:
        return VGroup(t)
    s = _label(sub, size=18, color=GREY).next_to(t, DOWN, buff=0.14)
    return VGroup(t, s)


class Seq2SeqStory(Scene):
    def construct(self):
        assets = _load_assets()
        self._beat_arch_and_reversal()
        self._beat_twins(assets["twins"])
        self._beat_bottleneck(assets["sweep"])
        self._beat_beam_trap()
        self._beat_outro()

    def _build_encdec(self, reversed_src=False):
        T = 4
        dx = 1.45
        enc_xs = [-4.6 + i * dx for i in range(T)]
        dec_xs = [1.4 + i * dx for i in range(T)]
        y_mid = -0.15

        enc_boxes = VGroup()
        dec_boxes = VGroup()
        arrows = VGroup()
        src_labels = [f"x{T - 1 - i}" if reversed_src else f"x{i}" for i in range(T)]

        for i, cx in enumerate(enc_xs):
            b = RoundedRectangle(corner_radius=0.1, width=0.95, height=0.65,
                                 stroke_color=C_ENC, stroke_width=2.2,
                                 fill_color=C_BOX, fill_opacity=0.9).move_to([cx, y_mid, 0])
            t = _label("Enc", size=15, color=WHITE, font=MONO).move_to(b)
            inp = _label(src_labels[i], size=17, color=C_ENC if src_labels[i] != "x0" else C_AMBER, font=MONO).move_to([cx, y_mid - 0.95, 0])
            enc_boxes.add(b, t, inp)
            arrows.add(Arrow([cx, y_mid - 0.72, 0], [cx, y_mid - 0.34, 0], buff=0, color=C_ENC, stroke_width=2.5, max_tip_length_to_length_ratio=0.3))
            if i + 1 < T:
                arrows.add(Arrow([cx + 0.49, y_mid, 0], [enc_xs[i + 1] - 0.49, y_mid, 0], buff=0, color=C_ENC, stroke_width=2.5, max_tip_length_to_length_ratio=0.25))

        v_pos = [0.0, y_mid, 0]
        v_circ = Circle(radius=0.48, stroke_color=C_THOUGHT, stroke_width=3.2,
                        fill_color=C_THOUGHT, fill_opacity=0.25).move_to(v_pos)
        v_lbl = _label("v=(hT,cT)", size=14, color=WHITE, font=MONO).move_to(v_pos)
        arrows.add(Arrow([enc_xs[-1] + 0.49, y_mid, 0], [-0.50, y_mid, 0], buff=0, color=C_THOUGHT, stroke_width=3.2, max_tip_length_to_length_ratio=0.25))
        arrows.add(Arrow([0.50, y_mid, 0], [dec_xs[0] - 0.49, y_mid, 0], buff=0, color=C_THOUGHT, stroke_width=3.2, max_tip_length_to_length_ratio=0.25))

        for i, cx in enumerate(dec_xs):
            b = RoundedRectangle(corner_radius=0.1, width=0.95, height=0.65,
                                 stroke_color=C_DEC, stroke_width=2.2,
                                 fill_color=C_BOX, fill_opacity=0.9).move_to([cx, y_mid, 0])
            t = _label("Dec", size=15, color=WHITE, font=MONO).move_to(b)
            out = _label(f"y{i}", size=17, color=C_DEC if i != 0 else C_AMBER, font=MONO).move_to([cx, y_mid + 0.95, 0])
            dec_boxes.add(b, t, out)
            arrows.add(Arrow([cx, y_mid + 0.34, 0], [cx, y_mid + 0.72, 0], buff=0, color=C_DEC, stroke_width=2.5, max_tip_length_to_length_ratio=0.3))
            if i + 1 < T:
                arrows.add(Arrow([cx + 0.49, y_mid, 0], [dec_xs[i + 1] - 0.49, y_mid, 0], buff=0, color=C_DEC, stroke_width=2.5, max_tip_length_to_length_ratio=0.25))

        x0_x = enc_xs[-1] if reversed_src else enc_xs[0]
        y0_x = dec_xs[0]
        arc_col = C_DEC if reversed_src else C_FWD
        arc = CurvedArrow([x0_x, y_mid + 0.38, 0], [y0_x, y_mid + 1.20, 0],
                          angle=-0.45 if not reversed_src else -0.65,
                          color=arc_col, stroke_width=3.5)
        lag_txt = _label(
            "x0 -> y0 lag = 1 (avg still T = 4!)" if reversed_src else "x0 -> y0 lag = T = 4 (every pair at lag T)",
            size=18, color=arc_col,
        ).to_edge(DOWN, buff=0.55)
        return VGroup(enc_boxes, dec_boxes, v_circ, v_lbl, arrows, arc, lag_txt)

    def _beat_arch_and_reversal(self):
        hdr1 = _title(
            "Module 09: Sequence-to-Sequence (Seq2Seq)",
            "Encoder compresses x_0..x_{T-1} into fixed vector v = (h_T, c_T); Decoder emits y_0..y_{T'-1}",
        )
        g_fwd = self._build_encdec(reversed_src=False)
        self.play(FadeIn(hdr1), FadeIn(g_fwd))
        self.wait(2.2)

        hdr2 = _title(
            "Sutskever, Vinyals & Le (2014): Reverse the Source",
            "Reversing input x_{T-1}..x_0 cuts min lag (x0 -> y0) from T down to 1 while avg lag stays T",
        )
        g_rev = self._build_encdec(reversed_src=True)
        self.play(FadeOut(hdr1), FadeIn(hdr2), FadeOut(g_fwd), FadeIn(g_rev))
        self.wait(2.4)
        self.play(FadeOut(hdr2), FadeOut(g_rev))

    def _beat_twins(self, twins):
        hdr = _title(
            "Forward vs Reversed Source on Identical Weights (T = 8, H = 40)",
            "Monotonic Caesar-shift Seq2Seq: source reversal boosts accuracy; teacher forcing hides exposure bias",
        )
        fwd, rev = twins["forward"], twins["reversed"]

        # Left: learning curve (exact seq acc over steps)
        ax = Axes(
            x_range=[0, 360, 100], y_range=[0.0, 1.0, 0.25],
            x_length=5.6, y_length=3.8, tips=False,
            axis_config={"color": GREY, "include_ticks": True, "include_numbers": False},
        ).move_to([-3.2, -0.35, 0])
        ticks = VGroup()
        for xv in (0, 100, 200, 300):
            ticks.add(_label(str(xv), size=13, color=GREY, font=MONO).next_to(ax.c2p(xv, 0), DOWN, buff=0.12))
        for yv in (0.0, 0.25, 0.5, 0.75, 1.0):
            ticks.add(_label(f"{int(yv*100)}%", size=13, color=GREY, font=MONO).next_to(ax.c2p(0, yv), LEFT, buff=0.12))
        ax_t = _label("Greedy exact-seq acc vs updates", size=17, color=WHITE).next_to(ax, UP, buff=0.18)

        c_fwd = ax.plot_line_graph(fwd["history"]["step"], fwd["history"]["ar_exact"], line_color=C_FWD, add_vertex_dots=False, stroke_width=3.6)
        c_rev = ax.plot_line_graph(rev["history"]["step"], rev["history"]["ar_exact"], line_color=C_DEC, add_vertex_dots=False, stroke_width=3.6)

        # Right: bar summary (TF tok vs AR tok vs Exact Greedy vs Beam B=4)
        r_title = _label("Held-out test metrics (128 seqs)", size=17, color=WHITE).move_to([3.3, 1.72, 0])
        rows = [
            ("TF tok (Fwd)", fwd["tf_tok"], C_FWD),
            ("AR tok (Fwd)", fwd["ar_tok"], C_AMBER),
            ("Exact (Fwd)",  fwd["ar_exact"], C_FWD),
            ("TF tok (Rev)", rev["tf_tok"], C_DEC),
            ("AR tok (Rev)", rev["ar_tok"], C_THOUGHT),
            ("Exact (Rev)",  rev["ar_exact"], C_DEC),
        ]
        bars = VGroup()
        for idx, (lbl, val, col) in enumerate(rows):
            y = 1.15 - idx * 0.58
            w = max(0.08, 3.0 * val)
            rect = Rectangle(width=w, height=0.34, fill_color=col, fill_opacity=0.85, stroke_width=0).move_to([2.4 + w / 2.0, y, 0])
            t_l = _label(lbl, size=14, color=GREY, font=MONO).next_to([2.3, y, 0], LEFT, buff=0.12)
            t_v = _label(f"{val*100:.1f}%", size=14, color=WHITE, font=MONO).next_to(rect, RIGHT, buff=0.12)
            bars.add(t_l, rect, t_v)

        foot = _label(
            f"Exposure bias: TF tok {fwd['tf_tok']*100:.1f}% -> AR tok {fwd['ar_tok']*100:.1f}%   |   "
            f"Reversal exact acc: {fwd['ar_exact']*100:.1f}% -> {rev['ar_exact']*100:.1f}%",
            size=17, color=GREY,
        ).to_edge(DOWN, buff=0.35)

        self.play(FadeIn(hdr), Create(ax), FadeIn(ticks), FadeIn(ax_t), FadeIn(r_title))
        self.play(Create(c_fwd), Create(c_rev), FadeIn(bars), FadeIn(foot))
        self.wait(2.8)
        self.play(FadeOut(hdr), FadeOut(ax), FadeOut(ticks), FadeOut(ax_t), FadeOut(r_title),
                  FadeOut(c_fwd), FadeOut(c_rev), FadeOut(bars), FadeOut(foot))

    def _beat_bottleneck(self, sweep):
        hdr = _title(
            "The Fixed-Vector Information Bottleneck (Cho et al. 2014)",
            "Exact-sequence accuracy drops as T grows for fixed thought dim H = 40; reversal lifts the curve",
        )
        ls = sweep["lengths"]
        y_fwd = [r["ar_exact"] for r in sweep["forward"]]
        y_rev = [r["ar_exact"] for r in sweep["reversed"]]

        ax = Axes(
            x_range=[3, max(ls) + 1, 2], y_range=[0.0, 1.08, 0.25],
            x_length=9.2, y_length=4.1, tips=False,
            axis_config={"color": GREY, "include_ticks": True, "include_numbers": False},
        ).shift(DOWN * 0.35)
        ticks = VGroup()
        for xv in ls:
            ticks.add(_label(str(xv), size=14, color=GREY, font=MONO).next_to(ax.c2p(xv, 0), DOWN, buff=0.14))
        for yv in (0.0, 0.25, 0.5, 0.75, 1.0):
            ticks.add(_label(f"{int(yv*100)}%", size=14, color=GREY, font=MONO).next_to(ax.c2p(3, yv), LEFT, buff=0.14))
        xlab = _label("Source length T (tokens)", size=18, color=GREY).next_to(ax, DOWN, buff=0.45)
        ylab = _label("Exact-seq accuracy", size=18, color=GREY).rotate(1.5708).next_to(ax, LEFT, buff=0.68)

        g_rev = ax.plot_line_graph(ls, y_rev, line_color=C_DEC, stroke_width=4, vertex_dot_radius=0.07)
        g_fwd = ax.plot_line_graph(ls, y_fwd, line_color=C_FWD, stroke_width=4, vertex_dot_radius=0.07)
        leg = VGroup(
            _label("Reversed source (min lag = 1)", size=18, color=C_DEC),
            _label("Forward source (min lag = T)", size=18, color=C_FWD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([2.6, 1.05, 0])

        self.play(FadeIn(hdr), Create(ax), FadeIn(ticks), FadeIn(xlab), FadeIn(ylab))
        self.play(Create(g_rev), Create(g_fwd), FadeIn(leg))
        self.wait(2.5)
        self.play(FadeOut(hdr), FadeOut(ax), FadeOut(ticks), FadeOut(xlab), FadeOut(ylab),
                  FadeOut(g_rev), FadeOut(g_fwd), FadeOut(leg))

    def _beat_beam_trap(self):
        hdr = _title(
            "Escaping Greedy Traps With Beam Search (B = 2)",
            "Greedy (B = 1) commits to A (0.6) -> B (0.4) = 0.24; Beam (B = 2) finds B (0.4) -> C (0.9) = 0.36",
        )
        root = _label("<bos>", size=20, color=WHITE, font=MONO).move_to([-4.6, 0.0, 0])
        nA = _label("A (0.6)", size=20, color=C_FWD, font=MONO).move_to([-1.2, 1.25, 0])
        nB = _label("B (0.4)", size=20, color=C_DEC, font=MONO).move_to([-1.2, -1.25, 0])
        nAB = _label("A B <eos>   P = 0.24  (Greedy B=1)", size=19, color=C_FWD, font=MONO).move_to([3.1, 1.25, 0])
        nBC = _label("B C <eos>   P = 0.36  (Beam B=2!)", size=19, color=C_DEC, font=MONO).move_to([3.1, -1.25, 0])

        e1 = Arrow([-3.8, 0.15, 0], [-2.1, 1.15, 0], buff=0, color=C_FWD, stroke_width=3.2)
        e2 = Arrow([-3.8, -0.15, 0], [-2.1, -1.15, 0], buff=0, color=C_DEC, stroke_width=3.2)
        e3 = Arrow([-0.2, 1.25, 0], [0.95, 1.25, 0], buff=0, color=C_FWD, stroke_width=3.2)
        e4 = Arrow([-0.2, -1.25, 0], [0.95, -1.25, 0], buff=0, color=C_DEC, stroke_width=3.8)
        p3 = _label("x 0.4", size=16, color=C_FWD, font=MONO).next_to(e3, UP, buff=0.1)
        p4 = _label("x 0.9", size=16, color=C_DEC, font=MONO).next_to(e4, UP, buff=0.1)

        grp = VGroup(root, nA, nB, nAB, nBC, e1, e2, e3, e4, p3, p4)
        self.play(FadeIn(hdr), FadeIn(grp))
        self.wait(2.5)
        self.play(FadeOut(hdr), FadeOut(grp))

    def _beat_outro(self):
        t1 = _label("Two LSTMs + a thought vector unlock arbitrary seq-to-seq mapping,", size=25, color=WHITE)
        t2 = _label("yet cramming long sentences into one fixed vector hits a wall.", size=25, color=C_FWD)
        t3 = _label("Next: Bahdanau Attention lets the decoder look back (Module 10)", size=22, color=C_DEC)
        grp = VGroup(t1, t2, t3).arrange(DOWN, buff=0.38)
        self.play(FadeIn(grp))
        self.wait(2.0)
        self.play(FadeOut(grp))
