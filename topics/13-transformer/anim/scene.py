"""Render with manim -qm scene.py TransformerStory. Data from --export."""
import json
from pathlib import Path

from manim import (
    Scene, Text, Square, VGroup, FadeIn, FadeOut, Create, SurroundingRectangle,
    Line, Dot, VMobject, DOWN, UP, RIGHT, LEFT, ORIGIN, interpolate_color, ManimColor,
)

DATA = json.loads(Path(__file__).with_name("assets.json").read_text())
INK, MUTED, GOLD = "#F1F5F9", "#ABBFD6", "#FFD279"
MINT, BLUE = "#4FE3C1", "#83ADFF"
LETTERS = "abacabad"


def label(s, x, y, size=24, color=INK):
    return Text(s, font_size=size, color=color).move_to(x*RIGHT + y*UP)


def grid(data, x, color, signed=False):
    rows = VGroup()
    for i, values in enumerate(data):
        row = VGroup(label(f"{i}   {LETTERS[i]}", x-2.12, 1.48-i*.46, 18))
        for j, value in enumerate(values):
            pos = (x+(j-3.5)*.46)*RIGHT + (1.48-i*.46)*UP
            if not signed and j > i:
                row.add(Dot(pos, radius=.025, color="#43526A"))
                continue
            shade = GOLD if value < 0 else color
            fill = interpolate_color(ManimColor("#223047"), ManimColor(shade), abs(value)**.6)
            row.add(Square(.425, stroke_width=0, fill_color=fill, fill_opacity=1).move_to(pos))
        rows.add(row)
    return rows


class TransformerStory(Scene):
    def clear_page(self):
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=.55)

    def construct(self):
        self.camera.background_color = "#101A2B"
        self.play(FadeIn(label("01    /    Where is this letter?", 0, 3.25, 34)))
        pe = grid(DATA["pe"], -2.9, MINT, True)
        self.play(FadeIn(pe), FadeIn(label("Position     /     sine and cosine pairs", -3, 2.25, 19, MUTED)))
        self.play(FadeIn(label("a   b   a   c   a   b   a   d", 2.65, 1.35, 30, GOLD)))
        self.play(FadeIn(label("The same a appears four times.", 2.65, .35, 22)))
        for i in [0, 2, 4, 6]:
            self.play(Create(SurroundingRectangle(pe[i], color=GOLD, buff=.025)), run_time=.45)
        self.play(FadeIn(label("Add a different wave pattern to each row.", 2.65, -.55, 20, MINT)),
                  FadeIn(label("Gold = negative      /      Teal = positive", -3, -2.65, 17, MUTED)))
        self.wait(3)
        self.clear_page()

        self.play(FadeIn(label("02    /    Which earlier letters matter?", 0, 3.3, 32)))
        left, right = [grid(a, x, c) for a, x, c in zip(DATA["maps"], [-3, 3], [MINT, BLUE])]
        for h, x, color in [(1, -3, MINT), (2, 3, BLUE)]:
            self.add(label(f"HEAD  0{h}", x, 2.64, 20, color))
            for j, ch in enumerate(LETTERS):
                self.add(label(ch, x+(j-3.5)*.46, 2.02, 17))
        self.play(FadeIn(label("Brighter cells carry more weight. Dots mark the unseen future.", 0, -2.7, 21, MUTED)))
        for i in range(8):
            self.play(FadeIn(left[i]), FadeIn(right[i]), run_time=.38)
        self.wait(1)
        self.play(*[Create(SurroundingRectangle(m[6], buff=.025, color=GOLD)) for m in (left, right)])
        self.play(FadeIn(label("At row 6, head 1 favors the first a. Head 2 favors c at position 3.", 0, -3.35, 21, GOLD)))
        self.wait(4)
        self.clear_page()

        self.play(FadeIn(label("03    /    Predict one character ahead", 0, 3.2, 32)))
        self.play(FadeIn(label("Join the heads, add the residual and normalize each row.", 0, 2.37, 22, MUTED)))
        losses = DATA["loss"]
        points = [LEFT*4.2 + RIGHT*8.4*i/(len(losses)-1) + UP*(losses_i-1.1)
                  for i, losses_i in enumerate(losses)]
        self.add(Line(LEFT*4.2+DOWN*1.1, RIGHT*4.2+DOWN*1.1, color=MUTED),
                 label("0", -4.2, -1.48, 18), label("80", 4.2, -1.48, 18),
                 label("Adam updates", 0, -1.48, 18, MUTED),
                 label(f"{losses[0]:.2f} nats", -4.2, 1.7, 19, GOLD))
        self.play(Create(VMobject(color=MINT).set_points_as_corners(points)), run_time=3)
        self.play(FadeIn(label(f"{losses[-1]:.4f} nats", 4.2, -.64, 19, MINT)))
        self.play(FadeIn(label("Input     a b a c a b a d      /      Prediction     b a c a b a d a", 0, -2.55, 24)))
        self.play(FadeIn(label("All eight training targets correct. Try a new passage next.", 0, -3.3, 20, GOLD)))
        self.wait(4)
