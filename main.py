"""
Living Things v0.5 — entry point.

Window:    python main.py
Options:   python main.py --seed 3 --lang ru --theme light --stress 0.8 --demand 0.4
No window: python main.py --save output/result.png --steps 300 --damage-at 150
"""

from __future__ import annotations

import argparse
import os

from core.embodiment import EmbodimentConditions


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Living Things v0.5 simulator")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--lang", choices=["en", "ru"], default="en")
    p.add_argument("--theme", choices=["dark", "light"], default="dark")
    p.add_argument("--stress", type=float, default=0.3, help="environmental stress 0..1")
    p.add_argument("--demand", type=float, default=0.7, help="human demand 0..1")
    p.add_argument("--save", help="run without a window and save a PNG here")
    p.add_argument("--steps", type=int, default=300, help="steps for --save")
    p.add_argument("--damage-at", type=int, default=None, help="step of one random damage for --save")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    conditions = EmbodimentConditions(environmental_stress=args.stress, human_demand=args.demand)
    if args.save:
        import matplotlib
        matplotlib.use("Agg")
    from sim.app import App
    app = App(seed=args.seed, lang=args.lang, theme=args.theme, conditions=conditions)
    if not args.save:
        app.show()
        return
    for step in range(args.steps):
        if args.damage_at is not None and step == args.damage_at:
            app.random_damage()
        app.body.step()
    app.draw()
    os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
    app.fig.savefig(args.save, facecolor=app.fig.get_facecolor())
    print(f"Saved {args.save}")


if __name__ == "__main__":
    main()
