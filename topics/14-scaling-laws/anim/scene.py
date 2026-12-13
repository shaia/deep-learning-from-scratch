"""Render the measured Module 14 sweep with Manim Community."""
import json
import math
from pathlib import Path

from manim import (
    Scene, Text, VGroup, Line, Dot, Circle, FadeIn, FadeOut, Create, RIGHT, UP,
)

DATA = json.loads(Path(__file__).with_name("assets.json").read_text())
WHITE, GREY, GOLD = "#F4F7FB", "#BDCDDF", "#FFDA82"
COLORS = ["#FB9F77", "#79C5FF", "#CC9FFF", "#53E2BC"]


def label(s, x, y, size=22, color=WHITE):
    return Text(s, font_size=size, color=color).move_to(x*RIGHT + y*UP)


def point(i, y):
    return (-4.8 + 1.6*i)*RIGHT + y*UP


def axes(ticks, height):
    lines = VGroup()
    for t in ticks:
        y = height(t)
        lines.add(Line(point(0, y), point(6, y), color="#39485E", stroke_width=1),
                  label(f"{t:g}", -5.4, y, 17, GREY))
    for i in range(7):
        lines.add(label(f"{2**i}x", -4.8+1.6*i, -2.05, 17, GREY))
    lines.add(label("Training budget    /    multiples of 786,432 estimated FLOPs", 0, -2.53, 18, GREY))
    return lines


class ScalingStory(Scene):
    def construct(self):
        self.camera.background_color = "#101A2B"
        widths, losses = DATA["widths"], DATA["losses"]
        floor, budgets = DATA["floor"], DATA["budgets"]
        best = [min(column) for column in zip(*losses)]
        winners = [list(column).index(min(column)) for column in zip(*losses)]

        self.play(FadeIn(label("01    /    Which width wins at fixed compute?", 0, 3.42, 30)))
        height = lambda loss: -1.65 + 3.05*(loss-1.4)
        self.play(FadeIn(axes([1.4, 1.6, 1.8, 2, 2.2, 2.4], height)))
        self.add(label("Loss in nats", -4.8, 2.52, 19, GREY))
        for j, w in enumerate(widths):
            self.add(label(f"width {w}", -1.9+j*2, 2.52, 20, COLORS[j]))
        note = label("At fixed C = 6ND, twice the parameters means half the tokens.", 0, -3.32, 21, GOLD)
        self.play(FadeIn(note))
        for i in range(len(budgets)):
            group = VGroup()
            for row, color in zip(losses, COLORS):
                loc = point(i, height(row[i]))
                if i:
                    group.add(Line(point(i-1, height(row[i-1])), loc, color=color, stroke_width=3))
                group.add(Dot(loc, radius=.065, color=color))
            self.play(FadeIn(group), run_time=.59)
        self.wait(2)
        self.play(FadeOut(note))
        self.play(FadeIn(label("Circle the lowest loss in each column. The winner changes with budget.", 0, -3.32, 20, GOLD)))
        for i, j in enumerate(winners):
            loc = point(i, height(best[i]))
            self.play(Create(Circle(radius=.13, color=GOLD).move_to(loc)),
                      FadeIn(label(str(widths[j]), loc[0], loc[1]-.29, 15, GOLD)), run_time=.45)
        self.wait(3)
        self.play(*[FadeOut(m) for m in self.mobjects])

        self.play(FadeIn(label("02    /    Fit the loss above the entropy floor", 0, 3.42, 30)))
        self.play(FadeIn(label(f"Subtract E = {floor:.3f} nats. Each tick doubles the excess loss.", 0, 2.61, 21, GREY)))
        log_height = lambda gap: -1.6 + .70*math.log2(gap*32)
        self.play(FadeIn(axes([1/32, 1/16, 1/8, 1/4, 1/2, 1], log_height)))
        for i, loss in enumerate(best):
            self.play(FadeIn(Dot(point(i, log_height(loss-floor)), color=GOLD)), run_time=.38)
        k, gamma, r2 = DATA["fit"]
        ends = [point(i, log_height(k*budgets[i]**(-gamma))) for i in (0, 6)]
        self.play(Create(Line(*ends, color=COLORS[3])), run_time=2)
        self.play(FadeIn(label(f"Log-log slope = -{gamma:.3f}       /       R² = {r2:.3f}", 0, -3.27, 23, COLORS[3])))
        self.wait(3)
        self.play(Create(Circle(radius=.17, color=GOLD).move_to(point(6, log_height(best[-1]-floor)))))
        self.play(FadeIn(label("The final loss rose slightly.", 2.3, 1.42, 22, GOLD)),
                  FadeIn(label("A fitted trend can miss individual runs.", 2.3, .86, 19)))
        self.wait(4)
