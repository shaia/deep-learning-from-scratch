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
    def transition(self):
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=.6)

    def allocation(self):
        self.play(FadeIn(label("Before training    /    One budget, two choices", 0, 3, 31)))
        self.play(FadeIn(label("C = 6 × weights × tokens = 786,432", 0, 2, 24, GREY)))
        for j, (w, color) in enumerate([(2, COLORS[0]), (16, COLORS[3])]):
            n = 32*w
            tokens = DATA["budgets"][0]//(6*n)
            y = .65 - 1.65*j
            self.play(FadeIn(label(f"Width {w}", -4.9, y, 23, color)))
            for start, length, title in [(-3.6, n/128, f"{n} weights"), (1.4, tokens/512, f"{tokens:,} tokens")]:
                self.play(Create(Line(start*RIGHT+y*UP, (start+length)*RIGHT+y*UP,
                                      stroke_width=18, color=color)), run_time=.85)
                self.play(FadeIn(label(title, start+1, y-.47, 19)))
        self.play(FadeIn(label("Eight times the weights buys one eighth as many examples.", 0, -2.9, 22, GOLD)))
        self.wait(3)
        self.transition()

    def construct(self):
        self.camera.background_color = "#101A2B"
        self.allocation()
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
        self.transition()
        self.play(FadeIn(label("03    /    Can five points predict the last two?", 0, 3.4, 30)))
        self.play(FadeIn(axes([1/32, 1/16, 1/8, 1/4, 1/2, 1], log_height)))
        logs = [math.log2(v-floor) for v in best]
        avg = sum(logs[:5])/5
        slope = sum((i-2)*logs[i] for i in range(5))/10
        def prediction(i):
            return 2**(avg+slope*(i-2))
        for i in range(5):
            self.play(FadeIn(Dot(point(i, log_height(best[i]-floor)), color=GOLD)), run_time=.45)
        self.play(Create(Line(point(0, log_height(prediction(0))), point(4, log_height(prediction(4))),
                              color=COLORS[3])), run_time=1.5)
        self.play(FadeIn(label(f"Fit on 1× to 16× only     /     slope {slope:.3f}", 0, 2.55, 21, GREY)))
        for i in (5, 6):
            # Mark forecasts below the original plot range at their true height on a new page.
            self.play(FadeIn(Dot(point(i, log_height(best[i]-floor)), color=COLORS[1])))
        self.play(FadeIn(label("Blue dots are measurements held out of the fit.", 0, -3.28, 21, COLORS[1])))
        self.wait(3)
        self.transition()
        self.play(FadeIn(label("04    /    Audit the forecast at 64×", 0, 3.22, 31)))
        self.play(FadeIn(label("Excess loss in nats per token", 0, 2.3, 22, GREY)))
        for j, (value, name, color) in enumerate([(prediction(6), "Forecast", COLORS[3]),
                                                 (best[6]-floor, "Measured", COLORS[1])]):
            y = 1.1 - 1.35*j
            end = -3.2 + value*140
            self.play(FadeIn(label(name, -4.7, y, 22, color)))
            self.play(Create(Line(-3.2*RIGHT+y*UP, end*RIGHT+y*UP, color=color, stroke_width=22)))
            self.play(FadeIn(label(f"{value:.4f}", end+.85, y, 21)))
        self.play(FadeIn(label(f"The measured gap is {(best[6]-floor)/prediction(6):.1f} times the forecast.", 0, -1.75, 23, GOLD)))
        self.play(FadeIn(label("Try a different seed before committing to a larger run.", 0, -2.75, 20, GREY)))
        self.wait(4)
