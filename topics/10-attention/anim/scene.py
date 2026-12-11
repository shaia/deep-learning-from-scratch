"""
Manim scene for Module 10 — Attention (Dynamic Context Vectors, Soft Alignments,
Bahdanau Additive vs Luong Multiplicative, and Breaking the Bottleneck).

One story in five beats:
  1. Breaking the bottleneck: plain Seq2Seq discards h_0..h_{T-2} through one
     fixed vector v, whereas Attention keeps all T encoder states open and builds
     a bespoke dynamic context vector c_i at every decoding step.
  2. Three-step soft attention: score e_{ij} -> softmax alpha_{ij} (sum = 1) ->
     weighted sum c_i = sum_j alpha_{ij} h_j, comparing Bahdanau additive vs
     Luong multiplicative scorers.
  3. Real learned 10x10 alignment heatmap from attention_assets.json: monotonic
     diagonal on tokens 0..5, then a crisp 4x4 anti-diagonal reversal on 6..9
     (mirroring Bahdanau Fig. 3's "European Economic Area" reordering).
  4. Three-twin learning curves & length-bottleneck sweep (T = 6..16): plain
     Seq2Seq collapses while Luong & Bahdanau hit 100% exact-seq accuracy.
  5. Next: Pointer Networks turn alpha_{ij} itself into the output (Module 11).

Data comes from attention_assets.json written by python/attention.py export_assets().
No LaTeX required — all labels use Text (Pango), not MathTex.

Render (from repo root):
    python -m manim -qm --media_dir topics/10-attention/anim/media \
      topics/10-attention/anim/scene.py AttentionStory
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
    Circle,
    Create,
    DashedVMobject,
    FadeIn,
    FadeOut,
    Line,
    Rectangle,
    RoundedRectangle,
    Scene,
    Square,
    Text,
    VGroup,
)

C_ENC = "#38bdf8"       # sky blue: encoder annotations
C_BAH = "#10b981"       # emerald: Bahdanau additive winner
C_LUO = "#3b82f6"       # royal blue: Luong bilinear winner
C_SEQ = "#ef4444"       # red: plain Seq2Seq bottleneck
C_AMBER = "#f59e0b"     # amber: attention weights / context
C_PURP = "#a78bfa"      # violet: decoder query state
C_BOX = "#1e293b"

_HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.environ.get("ATTENTION_ASSETS", os.path.join(_HERE, "attention_assets.json"))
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


def _heat_color(val: float) -> str:
    """Map weight in [0, 1] onto a high-contrast dark-slate -> indigo -> amber -> cream ramp."""
    v = max(0.0, min(1.0, float(val)))
    stops = [
        (0.00, (15, 23, 42)),
        (0.25, (67, 56, 202)),
        (0.55, (217, 70, 239)),
        (0.80, (245, 158, 11)),
        (1.00, (254, 243, 199)),
    ]
    for (p0, c0), (p1, c1) in zip(stops[:-1], stops[1:]):
        if v <= p1:
            t = (v - p0) / max(1e-9, p1 - p0)
            rgb = tuple(int(round(a + t * (b - a))) for a, b in zip(c0, c1))
            return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
    return "#fef3c7"


class AttentionStory(Scene):
    def construct(self):
        assets = _load_assets()
        self._beat_open_book()
        self._beat_three_steps()
        self._beat_heatmap(assets["twins"]["bahdanau"], assets["config"]["ALIGN"])
        self._beat_twins_and_sweep(assets["twins"], assets["sweep"])
        self._beat_outro()

    def _beat_open_book(self):
        hdr = _title(
            "Module 10: Attention Breaks the Fixed-Vector Bottleneck",
            "Bahdanau, Cho & Bengio (2014): keep ALL encoder states {h_0..h_{T-1}} open on the desk",
        )
        # Left panel: Plain Seq2Seq bottleneck
        l_hdr = _label("Module 09: Static Bottleneck O(H)", size=18, color=C_SEQ).move_to([-3.3, 1.7, 0])
        l_grp = VGroup(l_hdr)
        xs_l = [-5.4, -4.3, -3.2, -2.1]
        for j, cx in enumerate(xs_l):
            dim_op = 0.25 if j < 3 else 0.95
            col = GREY if j < 3 else C_SEQ
            b = RoundedRectangle(corner_radius=0.08, width=0.78, height=0.58,
                                 stroke_color=col, stroke_width=2.0,
                                 fill_color=C_BOX, fill_opacity=dim_op).move_to([cx, 0.75, 0])
            l_grp.add(b, _label(f"h{j}", size=15, color=col, font=MONO).move_to(b))
            if j < 3:
                l_grp.add(_label("X", size=14, color=C_SEQ, font=MONO).next_to(b, DOWN, buff=0.08))
        v_node = Circle(radius=0.38, stroke_color=C_SEQ, stroke_width=3.0,
                        fill_color=C_SEQ, fill_opacity=0.22).move_to([-3.3, -0.55, 0])
        l_grp.add(v_node, _label("v=h3", size=14, color=WHITE, font=MONO).move_to(v_node))
        l_grp.add(Arrow([-2.1, 0.44, 0], [-3.0, -0.24, 0], buff=0, color=C_SEQ, stroke_width=2.5))
        dec_l = RoundedRectangle(corner_radius=0.1, width=2.2, height=0.62,
                                 stroke_color=C_SEQ, stroke_width=2.2,
                                 fill_color=C_BOX, fill_opacity=0.9).move_to([-3.3, -1.75, 0])
        l_grp.add(dec_l, _label("Decoder (blind)", size=15, color=WHITE, font=MONO).move_to(dec_l))
        l_grp.add(Arrow([-3.3, -0.94, 0], [-3.3, -1.42, 0], buff=0, color=C_SEQ, stroke_width=2.5))

        # Divider
        div = Line([0.0, 1.9, 0], [0.0, -2.3, 0], color=GREY, stroke_opacity=0.35)

        # Right panel: Attention keeps all T states
        r_hdr = _label("Module 10: Dynamic Context c_i  O(T*H)", size=18, color=C_BAH).move_to([3.3, 1.7, 0])
        r_grp = VGroup(r_hdr)
        xs_r = [1.4, 2.65, 3.9, 5.15]
        weights = [0.05, 0.10, 0.78, 0.07]
        c_pos = [3.3, -0.55, 0]
        c_node = Circle(radius=0.40, stroke_color=C_AMBER, stroke_width=3.2,
                        fill_color=C_AMBER, fill_opacity=0.25).move_to(c_pos)
        for j, (cx, w) in enumerate(zip(xs_r, weights)):
            b = RoundedRectangle(corner_radius=0.08, width=0.82, height=0.58,
                                 stroke_color=C_ENC, stroke_width=2.2,
                                 fill_color=C_BOX, fill_opacity=0.95).move_to([cx, 0.75, 0])
            r_grp.add(b, _label(f"h{j}", size=15, color=C_ENC, font=MONO).move_to(b))
            sw = 1.4 + 4.8 * w
            op = 0.35 + 0.65 * w
            r_grp.add(Line([cx, 0.44, 0], [c_pos[0], c_pos[1] + 0.42, 0],
                           color=C_AMBER, stroke_width=sw, stroke_opacity=op))
            r_grp.add(_label(f"{w:.2f}", size=13, color=C_AMBER if w > 0.5 else GREY, font=MONO).move_to([cx, 0.08, 0]))
        r_grp.add(c_node, _label("c_i", size=16, color=WHITE, font=MONO).move_to(c_node))
        dec_r = RoundedRectangle(corner_radius=0.1, width=2.6, height=0.62,
                                 stroke_color=C_BAH, stroke_width=2.4,
                                 fill_color=C_BOX, fill_opacity=0.9).move_to([3.3, -1.75, 0])
        r_grp.add(dec_r, _label("Decoder step i", size=15, color=WHITE, font=MONO).move_to(dec_r))
        r_grp.add(Arrow([3.3, -0.96, 0], [3.3, -1.42, 0], buff=0, color=C_BAH, stroke_width=3.0))

        foot = _label("Every target step i looks back directly at all source words in O(1) hops", size=18, color=C_AMBER).to_edge(DOWN, buff=0.38)
        self.play(FadeIn(hdr), FadeIn(l_grp), Create(div))
        self.wait(1.0)
        self.play(FadeIn(r_grp), FadeIn(foot))
        self.wait(2.4)
        self.play(FadeOut(hdr), FadeOut(l_grp), FadeOut(div), FadeOut(r_grp), FadeOut(foot))

    def _beat_three_steps(self):
        hdr = _title(
            "Three Differentiable Steps of Soft Attention",
            "Smooth end-to-end: gradients flow cleanly into BOTH encoder annotations h_j and scores e_{ij}",
        )
        cards = [
            ("1. Alignment Score", "e_ij = a(s_i, h_j)", "Bahdanau: v_a^T tanh(s W_a + h U_a)\nLuong:    (s W_q) . h_j", C_PURP, -4.2),
            ("2. Softmax Weights", "alpha_ij = softmax_j(e_ij)", "Normalized convex weights:\nalpha_ij > 0,  sum_j alpha_ij = 1", C_AMBER, 0.0),
            ("3. Dynamic Context", "c_i = sum_j alpha_ij * h_j", "Bespoke source summary for y_i\nBackward: sum_j dL/de_ij = 0", C_BAH, 4.2),
        ]
        grp = VGroup()
        boxes = []
        for title_s, eq_s, desc_s, col, cx in cards:
            box = RoundedRectangle(corner_radius=0.14, width=3.65, height=2.65,
                                   stroke_color=col, stroke_width=2.6,
                                   fill_color=C_BOX, fill_opacity=0.92).move_to([cx, 0.15, 0])
            t1 = _label(title_s, size=18, color=col).move_to([cx, 1.05, 0])
            t2 = _label(eq_s, size=15, color=WHITE, font=MONO).move_to([cx, 0.30, 0])
            t3 = _label(desc_s, size=13, color=GREY, font=MONO).move_to([cx, -0.55, 0])
            grp.add(box, t1, t2, t3)
            boxes.append(box)
        grp.add(Arrow([-2.32, 0.15, 0], [-1.88, 0.15, 0], buff=0, color=WHITE, stroke_width=2.8))
        grp.add(Arrow([1.88, 0.15, 0], [2.32, 0.15, 0], buff=0, color=WHITE, stroke_width=2.8))

        bwd = _label(
            "Backward:  dL/dh_j = alpha_ij * dL/dc_i   |   dL/de_ij = alpha_ij * (dL/dalpha_ij - sum_k alpha_ik * dL/dalpha_ik)",
            size=15, color=C_ENC, font=MONO,
        ).to_edge(DOWN, buff=0.55)

        self.play(FadeIn(hdr), FadeIn(grp), FadeIn(bwd))
        self.wait(2.8)
        self.play(FadeOut(hdr), FadeOut(grp), FadeOut(bwd))

    def _beat_heatmap(self, bah, align):
        hdr = _title(
            "Real Learned 10x10 Soft Alignment Matrix (Bahdanau)",
            "Non-monotonic phrase reordering: monotonic [0..5] + reversed 4-token block [9, 8, 7, 6]",
        )
        hm = bah["heatmap"]
        T = len(hm)
        cell = 0.44
        ox, oy = -3.85, 1.65

        grid = VGroup()
        for r in range(T):
            grid.add(_label(f"y{r}", size=13, color=GREY, font=MONO).move_to([ox - 0.42, oy - r * cell, 0]))
            for c in range(T):
                val = hm[r][c]
                sq = Square(side_length=cell * 0.94, fill_color=_heat_color(val), fill_opacity=0.96,
                            stroke_color="#334155", stroke_width=0.6).move_to([ox + c * cell, oy - r * cell, 0])
                grid.add(sq)
        for c in range(T):
            grid.add(_label(f"x{c}", size=13, color=GREY, font=MONO).move_to([ox + c * cell, oy + 0.42, 0]))

        # Highlight 4x4 anti-diagonal block (rows 6..9, cols 6..9)
        cx_box = ox + 7.5 * cell
        cy_box = oy - 7.5 * cell
        anti_box = DashedVMobject(
            Rectangle(width=4 * cell + 0.08, height=4 * cell + 0.08, stroke_color=C_ENC, stroke_width=3.2).move_to([cx_box, cy_box, 0]),
            num_dashes=24,
        )

        # Right callout panel
        info = VGroup(
            _label("Learned purely end-to-end", size=20, color=C_BAH),
            _label("(zero alignment labels!)", size=16, color=GREY),
            _label(" ", size=10),
            _label(f"Exact-seq acc : {bah['ar_exact']*100:5.1f}%", size=18, color=WHITE, font=MONO),
            _label(f"Align peaks   : {int(round(bah['align_acc']*T))}/{T} exact", size=18, color=C_AMBER, font=MONO),
            _label(f"Mean entropy  : {bah['entropy']:.3f} nats", size=18, color=C_ENC, font=MONO),
            _label(" ", size=10),
            _label("Target -> Peak Source:", size=16, color=GREY),
            _label("y0..y5 -> x0..x5 (diagonal)", size=15, color=C_BAH, font=MONO),
            _label("y6..y9 -> x9,x8,x7,x6 (anti-diag)", size=15, color=C_ENC, font=MONO),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([3.05, -0.25, 0])

        self.play(FadeIn(hdr), FadeIn(grid))
        self.play(Create(anti_box), FadeIn(info))
        self.wait(3.0)
        self.play(FadeOut(hdr), FadeOut(grid), FadeOut(anti_box), FadeOut(info))

    def _beat_twins_and_sweep(self, twins, sweep):
        hdr = _title(
            "Breaking the Bottleneck: Plain Seq2Seq vs Luong vs Bahdanau",
            "Identical H = 24 LSTMs: static thought vector collapses while soft attention stays near 100%",
        )

        # Left: 3-twin learning curves
        ax1 = Axes(
            x_range=[0, 360, 100], y_range=[0.0, 1.05, 0.25],
            x_length=5.4, y_length=3.7, tips=False,
            axis_config={"color": GREY, "include_ticks": True, "include_numbers": False},
        ).move_to([-3.25, -0.35, 0])
        t1 = VGroup(_label("Learning curves (T = 10)", size=17, color=WHITE).next_to(ax1, UP, buff=0.18))
        for xv in (0, 100, 200, 300):
            t1.add(_label(str(xv), size=12, color=GREY, font=MONO).next_to(ax1.c2p(xv, 0), DOWN, buff=0.10))
        for yv in (0.0, 0.5, 1.0):
            t1.add(_label(f"{int(yv*100)}%", size=12, color=GREY, font=MONO).next_to(ax1.c2p(0, yv), LEFT, buff=0.10))

        c_seq = ax1.plot_line_graph(twins["seq2seq"]["history"]["step"], twins["seq2seq"]["history"]["ar_exact"], line_color=C_SEQ, add_vertex_dots=False, stroke_width=3.5)
        c_luo = ax1.plot_line_graph(twins["luong"]["history"]["step"], twins["luong"]["history"]["ar_exact"], line_color=C_LUO, add_vertex_dots=False, stroke_width=3.5)
        c_bah = ax1.plot_line_graph(twins["bahdanau"]["history"]["step"], twins["bahdanau"]["history"]["ar_exact"], line_color=C_BAH, add_vertex_dots=False, stroke_width=3.5)

        # Right: length bottleneck sweep
        ls = sweep["lengths"]
        ax2 = Axes(
            x_range=[5, max(ls) + 1, 2], y_range=[0.0, 1.05, 0.25],
            x_length=5.4, y_length=3.7, tips=False,
            axis_config={"color": GREY, "include_ticks": True, "include_numbers": False},
        ).move_to([3.35, -0.35, 0])
        t2 = VGroup(_label("Length sweep (T = 6 .. 16)", size=17, color=WHITE).next_to(ax2, UP, buff=0.18))
        for xv in ls:
            t2.add(_label(str(xv), size=12, color=GREY, font=MONO).next_to(ax2.c2p(xv, 0), DOWN, buff=0.10))
        for yv in (0.0, 0.5, 1.0):
            t2.add(_label(f"{int(yv*100)}%", size=12, color=GREY, font=MONO).next_to(ax2.c2p(5, yv), LEFT, buff=0.10))

        s_bah = ax2.plot_line_graph(ls, [r["ar_exact"] for r in sweep["bahdanau"]], line_color=C_BAH, stroke_width=3.8, vertex_dot_radius=0.06)
        s_seq = ax2.plot_line_graph(ls, [r["ar_exact"] for r in sweep["seq2seq"]], line_color=C_SEQ, stroke_width=3.8, vertex_dot_radius=0.06)

        leg = _label(
            f"Bahdanau ({twins['bahdanau']['ar_exact']*100:.0f}%)   |   "
            f"Luong ({twins['luong']['ar_exact']*100:.0f}%)   |   "
            f"Plain Seq2Seq ({twins['seq2seq']['ar_exact']*100:.0f}%)",
            size=17, color=C_AMBER,
        ).to_edge(DOWN, buff=0.35)

        self.play(FadeIn(hdr), Create(ax1), FadeIn(t1), Create(ax2), FadeIn(t2))
        self.play(Create(c_seq), Create(c_luo), Create(c_bah), Create(s_bah), Create(s_seq), FadeIn(leg))
        self.wait(3.0)
        self.play(
            FadeOut(hdr), FadeOut(ax1), FadeOut(t1), FadeOut(ax2), FadeOut(t2),
            FadeOut(c_seq), FadeOut(c_luo), FadeOut(c_bah), FadeOut(s_bah), FadeOut(s_seq), FadeOut(leg),
        )

    def _beat_outro(self):
        t1 = _label("Soft attention lets the decoder read every source state directly,", size=24, color=WHITE)
        t2 = _label("learning crisp non-monotonic alignments with zero bottleneck.", size=24, color=C_BAH)
        t3 = _label("Next: Pointer Networks use alpha_ij itself as the output (Module 11)", size=21, color=C_ENC)
        grp = VGroup(t1, t2, t3).arrange(DOWN, buff=0.38)
        self.play(FadeIn(grp))
        self.wait(2.0)
        self.play(FadeOut(grp))
