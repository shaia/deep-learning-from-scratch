"""
Manim scene for Module 12 — Order Matters: Seq2Seq for Sets
(Vinyals, Bengio & Kudlur, ICLR 2016).

One story in five beats:
  1. Shuffle drift vs exact invariance: comparing Sequential RNN (state drift
     ~0.59 when shuffled!) against Read-Process-Write Set2Set (state drift 0.0000).
  2. The Read-Process-Write equations & algebraic proof why commutative attention
     readout r_t = sum_i a_{i,t} m_i guarantees f(pi(X)) = f(X) for every P >= 1.
  3. Multi-step Process expressivity (from set2seq_assets.json): 2-hop key-value
     retrieval MSE across RNN, DeepSets (P=0), Set2Set (P=1, 2, 4) alongside the
     real P=4 multi-hop attention heatmap.
  4. Output Order Matters (from set2seq_assets.json): canonical vs random output
     serialisation of Top-4 unordered subset hitting the ln(4!)/4 = 0.7945 wall.
  5. Next: Self-Attention & The Transformer (Module 13).

Data comes from set2seq_assets.json written by python/set2seq.py export_assets().
No LaTeX required — all labels use Text (Pango), not MathTex.

Render (from repo root):
    python -m manim -qm --media_dir topics/12-order-matters/anim/media \
      topics/12-order-matters/anim/scene.py OrderMattersStory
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

C_S2S = "#10b981"       # emerald: Set2Set winner
C_RNN = "#ef4444"       # red: sequential RNN / random order
C_DS = "#f59e0b"        # amber: DeepSets / entropy wall
C_SKY = "#38bdf8"       # sky: highlights / Transformer bridge
C_PURP = "#a78bfa"      # violet: Process query
C_BOX = "#1e293b"

_HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.environ.get("SET2SEQ_ASSETS", os.path.join(_HERE, "set2seq_assets.json"))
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


class OrderMattersStory(Scene):
    def construct(self):
        assets = _load_assets()
        self._beat_shuffle_drift(assets["part_a"])
        self._beat_read_process_write()
        self._beat_multistep(assets["part_a"])
        self._beat_output_order(assets["part_b"])
        self._beat_outro()

    def _beat_shuffle_drift(self, pa):
        hdr = _title(
            "Module 12: Order Matters — Seq2Seq for Sets",
            "Feed the exact same set X and shuffled pi(X): Sequential RNN drifts, Set2Set drift = 0.0000",
        )
        rnn, s2s = pa["rnn"], pa["s2s_p4"]

        def build_vec_panel(f1, f2, title_s, drift_val, col_b, ox):
            grp = VGroup(_label(title_s, size=18, color=col_b).move_to([ox, 1.72, 0]))
            base_y = -0.35
            grp.add(Line([ox - 2.35, base_y, 0], [ox + 2.35, base_y, 0], color=GREY, stroke_width=1.6))
            scale = 1.45 / max(1.0, max(abs(v) for v in f1 + f2))
            for k in range(6):
                cx = ox - 1.95 + k * 0.78
                h1 = f1[k] * scale
                h2 = f2[k] * scale
                r1 = Rectangle(width=0.26, height=max(0.03, abs(h1)), fill_color=C_SKY, fill_opacity=0.9, stroke_width=0).move_to([cx - 0.14, base_y + h1 / 2.0, 0])
                r2 = Rectangle(width=0.26, height=max(0.03, abs(h2)), fill_color=col_b, fill_opacity=0.9, stroke_width=0).move_to([cx + 0.14, base_y + h2 / 2.0, 0])
                grp.add(r1, r2, _label(f"d{k}", size=12, color=GREY, font=MONO).move_to([cx, -1.95, 0]))
            grp.add(_label(f"||f(pi(X)) - f(X)|| = {drift_val:.4f}", size=16, color=col_b, font=MONO).move_to([ox, -2.42, 0]))
            return grp

        g_l = build_vec_panel(rnn["sample_f1"], rnn["sample_f2"], "Sequential LSTM (order-sensitive!)", rnn["state_drift"], C_RNN, -3.25)
        div = Line([0.0, 1.9, 0], [0.0, -2.5, 0], color=GREY, stroke_opacity=0.35)
        g_r = build_vec_panel(s2s["sample_f1"], s2s["sample_f2"], "Set2Set P=4 (strictly invariant!)", s2s["state_drift"], C_S2S, 3.25)
        leg = _label("Blue: f(X) original order    |    Red / Green: f(pi(X)) shuffled order", size=16, color=GREY).to_edge(DOWN, buff=0.28)

        self.play(FadeIn(hdr), FadeIn(g_l), Create(div))
        self.wait(0.8)
        self.play(FadeIn(g_r), FadeIn(leg))
        self.wait(2.5)
        self.play(FadeOut(hdr), FadeOut(g_l), FadeOut(div), FadeOut(g_r), FadeOut(leg))

    def _beat_read_process_write(self):
        hdr = _title(
            "Read - Process - Write (Vinyals, Bengio & Kudlur 2015)",
            "Order-free Read + P commutative attention reads => exact permutation invariance",
        )
        cards = [
            ("1. READ (equivariant)", "m_i = phi(x_i)", "Shared MLP per item\nZero recurrence across i", C_SKY, -4.2),
            ("2. PROCESS (invariant)", "r_t = sum_i a_{i,t} m_i", "P iterative LSTM queries\nAddition is commutative!", C_S2S, 0.0),
            ("3. WRITE (PointerNet)", "P(C_i=j) = softmax(u^i)", "Points back into {m_1..m_n}\nVariable output size n", C_DS, 4.2),
        ]
        grp = VGroup()
        for t_s, eq_s, d_s, col, cx in cards:
            box = RoundedRectangle(corner_radius=0.14, width=3.65, height=2.55,
                                   stroke_color=col, stroke_width=2.5,
                                   fill_color=C_BOX, fill_opacity=0.92).move_to([cx, 0.15, 0])
            grp.add(
                box,
                _label(t_s, size=17, color=col).move_to([cx, 0.98, 0]),
                _label(eq_s, size=15, color=WHITE, font=MONO).move_to([cx, 0.25, 0]),
                _label(d_s, size=13, color=GREY, font=MONO).move_to([cx, -0.58, 0]),
            )
        grp.add(Arrow([-2.32, 0.15, 0], [-1.88, 0.15, 0], buff=0, color=WHITE, stroke_width=2.8))
        grp.add(Arrow([1.88, 0.15, 0], [2.32, 0.15, 0], buff=0, color=WHITE, stroke_width=2.8))
        proof = _label(
            "Induction: sum_i a_{pi(i),t} m_{pi(i)} == sum_j a_{j,t} m_j   =>   q_P*(pi(X)) == q_P*(X)",
            size=16, color=C_S2S, font=MONO,
        ).to_edge(DOWN, buff=0.55)

        self.play(FadeIn(hdr), FadeIn(grp), FadeIn(proof))
        self.wait(2.7)
        self.play(FadeOut(hdr), FadeOut(grp), FadeOut(proof))

    def _beat_multistep(self, pa):
        hdr = _title(
            "Why Multi-Step Process (P > 1) Beats Single-Pass Pooling",
            "2-hop key-value retrieval y = val[argmax(key)] - val[argmin(key)] over n = 6 unordered items",
        )
        # Left: bar chart of test MSE
        keys = ["rnn", "deepsets", "s2s_p1", "s2s_p2", "s2s_p4"]
        names = ["RNN", "DeepSets\nP=0", "Set2Set\nP=1", "Set2Set\nP=2", "Set2Set\nP=4"]
        cols = [C_RNN, C_DS, GREY, C_S2S, C_S2S]
        vals = [pa[k]["mse"] for k in keys]
        max_v = max(vals)

        l_grp = VGroup(_label("Held-out Test MSE (lower is better)", size=17, color=WHITE).move_to([-3.25, 1.75, 0]))
        base_y = -1.65
        l_grp.add(Line([-5.8, base_y, 0], [-0.7, base_y, 0], color=GREY, stroke_width=1.8))
        for idx, (nm, v, col) in enumerate(zip(names, vals, cols)):
            cx = -5.2 + idx * 0.98
            h = max(0.06, 2.85 * (v / max_v))
            rect = Rectangle(width=0.62, height=h, fill_color=col, fill_opacity=0.88, stroke_width=0).move_to([cx, base_y + h / 2.0, 0])
            l_grp.add(
                rect,
                _label(nm, size=12, color=col, font=MONO).move_to([cx, base_y - 0.35, 0]),
                _label(f"{v:.3f}", size=13, color=WHITE, font=MONO).next_to(rect, UP, buff=0.08),
            )

        # Right: real P=4 attention heatmap
        r_grp = VGroup(_label("Real Set2Set (P=4) multi-hop reads", size=17, color=C_S2S).move_to([3.3, 1.75, 0]))
        attn = pa["s2s_p4"]["sample_attn"]
        xs = pa["s2s_p4"]["sample_x"]
        cell = 0.68
        ox, oy = 1.65, 0.95
        for t in range(4):
            r_grp.add(_label(f"t={t}", size=13, color=GREY, font=MONO).move_to([ox - 0.55, oy - t * cell, 0]))
            for j in range(6):
                sq = Square(side_length=cell * 0.92, fill_color=_heat_color(attn[t][j]), fill_opacity=0.95,
                            stroke_color="#334155", stroke_width=0.8).move_to([ox + j * cell, oy - t * cell, 0])
                r_grp.add(sq)
        for j in range(6):
            r_grp.add(_label(f"k={xs[j][0]:+.1f}", size=11, color=C_SKY, font=MONO).move_to([ox + j * cell, oy + 0.52, 0]))

        foot = _label("P=1 gets only 1 glimpse; P>=2 attends to max-key AND min-key -> 8x lower MSE!", size=17, color=C_DS).to_edge(DOWN, buff=0.35)
        self.play(FadeIn(hdr), FadeIn(l_grp), FadeIn(r_grp), FadeIn(foot))
        self.wait(3.0)
        self.play(FadeOut(hdr), FadeOut(l_grp), FadeOut(r_grp), FadeOut(foot))

    def _beat_output_order(self, pb):
        hdr = _title(
            "The Headline Surprise: OUTPUT Order Matters!",
            "Top-4 unordered subset of n=6: random target serialisation hits the exact ln(4!)/4 entropy floor",
        )
        floor = pb["entropy_floor_per_step"]
        can, rnd = pb["canonical"], pb["random"]

        ax = Axes(
            x_range=[0, 360, 100], y_range=[0.0, 1.4, 0.4],
            x_length=9.2, y_length=3.9, tips=False,
            axis_config={"color": GREY, "include_ticks": True, "include_numbers": False},
        ).shift(DOWN * 0.35)
        ticks = VGroup()
        for xv in (0, 100, 200, 300):
            ticks.add(_label(str(xv), size=14, color=GREY, font=MONO).next_to(ax.c2p(xv, 0), DOWN, buff=0.14))
        for yv in (0.0, 0.4, 0.8, 1.2):
            ticks.add(_label(f"{yv:.1f}", size=14, color=GREY, font=MONO).next_to(ax.c2p(0, yv), LEFT, buff=0.14))
        ylab = _label("Cross-entropy (nats/step)", size=17, color=GREY).rotate(1.5708).next_to(ax, LEFT, buff=0.62)

        g_can = ax.plot_line_graph(can["history"]["step"], can["history"]["tf_loss"], line_color=C_S2S, stroke_width=4.0, vertex_dot_radius=0.05)
        g_rnd = ax.plot_line_graph(rnd["history"]["step"], rnd["history"]["tf_loss"], line_color=C_RNN, stroke_width=4.0, vertex_dot_radius=0.05)
        fl = DashedLine(ax.c2p(0, floor), ax.c2p(355, floor), color=C_DS, stroke_width=2.6)
        fl_lbl = _label(f"Irreducible ln(4!)/4 = {floor:.3f} nats/step", size=15, color=C_DS, font=MONO).next_to(fl, UP, buff=0.10).shift(RIGHT * 1.4)

        leg = _label(
            f"Canonical descending: {can['tf_loss']:.3f} nats/step   |   Random order: {rnd['tf_loss']:.3f} nats/step",
            size=17, color=WHITE, font=MONO,
        ).to_edge(DOWN, buff=0.35)

        self.play(FadeIn(hdr), Create(ax), FadeIn(ticks), FadeIn(ylab), Create(fl), FadeIn(fl_lbl))
        self.play(Create(g_can), Create(g_rnd), FadeIn(leg))
        self.wait(2.8)
        self.play(FadeOut(hdr), FadeOut(ax), FadeOut(ticks), FadeOut(ylab), FadeOut(fl), FadeOut(fl_lbl),
                  FadeOut(g_can), FadeOut(g_rnd), FadeOut(leg))

    def _beat_outro(self):
        t1 = _label("Set2Set replaced the RNN encoder with content-addressable attention.", size=23, color=WHITE)
        t2 = _label("Let every item attend to every other item in parallel -> Self-Attention!", size=23, color=C_S2S)
        t3 = _label("Next: Attention Is All You Need — The Transformer (Module 13)", size=21, color=C_SKY)
        grp = VGroup(t1, t2, t3).arrange(DOWN, buff=0.38)
        self.play(FadeIn(grp))
        self.wait(2.0)
        self.play(FadeOut(grp))
