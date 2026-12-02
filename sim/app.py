"""
sim/app.py

Interactive window (matplotlib). Buttons: Run/Pause, Damage, New seed,
RU/EN language, dark/light theme. Click on the body to damage it there.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button

from core.cloud_dna import CloudDNA, SacredInvariant
from core.embodiment import EmbodimentConditions
from core.morphogenetic_module import MorphogeneticModule
from sim.body2d import Body2D
from sim.i18n import TEXT, THEMES

LIVING = np.array([0.30, 0.80, 0.40])
SHELL = np.array([0.62, 0.45, 0.30])
WOUND = np.array([0.85, 0.25, 0.25])


def body_image(body: Body2D, background: str) -> np.ndarray:
    """RGB picture: colour by layer, brightness by material."""
    n = body.material.shape[0]
    bg = np.array([int(background[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    img = np.tile(bg, (n, n, 1))
    m = body.material[..., None]
    img = np.where(body.ins.inner_mask[..., None], bg * (1 - m) + LIVING * m, img)
    img = np.where(body.ins.shell_mask[..., None], bg * (1 - m) + SHELL * m, img)
    wound = (body.wound & (body.material < 0.5))[..., None]
    return np.where(wound, 0.5 * img + 0.5 * WOUND, img)


class App:
    def __init__(self, seed: int = 7, lang: str = "en", theme: str = "dark",
                 conditions: EmbodimentConditions | None = None) -> None:
        self.lang, self.theme, self.seed = lang, theme, seed
        self.conditions = conditions or EmbodimentConditions()
        self.running = True
        self.module = MorphogeneticModule()
        self.fig = plt.figure(figsize=(12, 7))
        self.ax_body = self.fig.add_axes([0.03, 0.18, 0.38, 0.70])
        self.ax_field = self.fig.add_axes([0.43, 0.18, 0.30, 0.70])
        self.ax_info = self.fig.add_axes([0.75, 0.18, 0.23, 0.70])
        self.buttons = {}
        for i, key in enumerate(["run", "damage", "reset", "lang", "theme"]):
            ax = self.fig.add_axes([0.03 + i * 0.13, 0.04, 0.12, 0.07])
            self.buttons[key] = Button(ax, "")
        self.buttons["run"].on_clicked(lambda _: self.toggle_run())
        self.buttons["damage"].on_clicked(lambda _: self.random_damage())
        self.buttons["reset"].on_clicked(lambda _: self.new_seed())
        self.buttons["lang"].on_clicked(lambda _: self.toggle_lang())
        self.buttons["theme"].on_clicked(lambda _: self.toggle_theme())
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.timer = self.fig.canvas.new_timer(interval=60)
        self.timer.add_callback(self.tick)
        self.build()

    # ------------------------------------------------------------- model
    def build(self) -> None:
        self.dna = CloudDNA.create(f"object-{self.seed}", seed=self.seed,
                                   sacred_invariants=[SacredInvariant("integrity", 0, 0.5, 1.0)])
        self.instruction = self.module.embody(self.dna, ("city", "street", f"object-{self.seed}"), self.conditions)
        self.body = Body2D(self.instruction, self.dna)
        self.draw()

    def tick(self) -> None:
        if self.running:
            for _ in range(3):
                self.body.step()
            self.draw()

    # ----------------------------------------------------------- actions
    def toggle_run(self) -> None:
        self.running = not self.running

    def random_damage(self) -> None:
        rows, cols = np.nonzero(self.instruction.body_mask)
        i = np.random.default_rng(self.body.step_count).integers(len(rows))
        self.body.damage(int(rows[i]), int(cols[i]))
        self.draw()

    def on_click(self, event) -> None:
        if event.inaxes is self.ax_body and event.xdata is not None:
            self.body.damage(int(round(event.ydata)), int(round(event.xdata)))
            self.draw()

    def new_seed(self) -> None:
        self.seed += 1
        self.build()

    def toggle_lang(self) -> None:
        self.lang = "ru" if self.lang == "en" else "en"
        self.draw()

    def toggle_theme(self) -> None:
        self.theme = "light" if self.theme == "dark" else "dark"
        self.draw()

    # -------------------------------------------------------------- draw
    def draw(self) -> None:
        t, c = TEXT[self.lang], THEMES[self.theme]
        self.fig.patch.set_facecolor(c["bg"])
        self.fig.suptitle(t["title"], color=c["fg"], fontsize=14)
        for ax in (self.ax_body, self.ax_field, self.ax_info):
            ax.clear()
            ax.set_facecolor(c["panel"])
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color(c["fg"])
        self.ax_body.imshow(body_image(self.body, c["panel"]), interpolation="nearest")
        self.ax_body.set_title(t["body"], color=c["fg"], fontsize=9)
        self.ax_body.set_xlabel(t["hint"], color=c["fg"], fontsize=8)
        self.ax_field.imshow(self.instruction.field.pattern, cmap="magma", interpolation="nearest")
        self.ax_field.contour(self.instruction.shell_mask, levels=[0.5], colors=["#9fd3ff"], linewidths=0.8)
        self.ax_field.set_title(t["field"], color=c["fg"], fontsize=9)
        p, b = self.instruction.parameters, self.body
        rows = [
            (t["step"], f"{b.step_count}"), (t["integrity"], f"{b.integrity():.3f}"),
            (t["living"], f"{b.living_material():.3f}"), (t["shell"], f"{b.shell_material():.3f}"),
            (t["experience"], f"{len(self.dna.accumulated_experience)}"),
            (t["wounds"], f"{b.damage_count} / {b.healing_count}"),
            (t["depth"], f"{self.dna.hierarchical_depth():.3f}"), (t["seed"], f"{self.seed}"),
            (t["shell_fraction"], f"{p['shell_fraction']:.3f}"), (t["adaptation"], f"{p['adaptation']:.3f}"),
            (t["growth_rate"], f"{p['growth_rate']:.3f}"),
        ]
        for i, (label, value) in enumerate(rows):
            y = 0.95 - i * 0.085
            self.ax_info.text(0.05, y, label, color=c["fg"], fontsize=9, transform=self.ax_info.transAxes)
            self.ax_info.text(0.95, y, value, color=c["fg"], fontsize=9, ha="right", transform=self.ax_info.transAxes)
        for key, button in self.buttons.items():
            button.label.set_text(t[key])
            button.label.set_color(c["fg"])
            button.ax.set_facecolor(c["button"])
            button.color, button.hovercolor = c["button"], c["hover"]
        self.fig.canvas.draw_idle()

    def show(self) -> None:
        self.timer.start()
        plt.show()
