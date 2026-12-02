"""Local browser interface. Uses the same model as the desktop application."""
from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
from pathlib import Path
import webbrowser

import matplotlib
matplotlib.use("Agg")
from matplotlib import colormaps, image
import numpy as np

from core.cloud_dna import CloudDNA, SacredInvariant
from core.embodiment import EmbodimentConditions
from core.morphogenetic_module import MorphogeneticModule
from sim.app import body_image
from sim.body2d import Body2D
from sim.i18n import TEXT


def png(array):
    output = BytesIO()
    image.imsave(output, array, format="png", origin="upper")
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")


class Simulation:
    def __init__(self, seed, lang, theme, conditions):
        self.seed, self.lang, self.theme = seed, lang, theme
        self.conditions = conditions
        self.running = True
        self.reset()

    def reset(self):
        self.dna = CloudDNA.create(f"object-{self.seed}", seed=self.seed,
                                  sacred_invariants=[SacredInvariant("integrity", 0, 0.5, 1.0)])
        self.ins = MorphogeneticModule().embody(
            self.dna, ("city", "street", f"object-{self.seed}"), self.conditions)
        self.body = Body2D(self.ins, self.dna)
        pattern = self.ins.field.pattern
        normalized = (pattern - pattern.min()) / max(float(np.ptp(pattern)), 1e-12)
        field = colormaps["magma"](normalized)
        self.field_image = png(field)

    def action(self, data):
        action = data.get("action")
        if action == "tick":
            if self.running:
                for _ in range(3):
                    self.body.step()
        elif action == "run":
            self.running = not self.running
        elif action == "reset":
            self.seed += 1
            self.reset()
        elif action == "lang":
            self.lang = "ru" if self.lang == "en" else "en"
        elif action == "theme":
            self.theme = "light" if self.theme == "dark" else "dark"
        elif action == "damage":
            rows, cols = np.nonzero(self.ins.body_mask)
            i = np.random.default_rng().integers(len(rows))
            self.body.damage(int(rows[i]), int(cols[i]))
        elif action == "click":
            n = self.body.material.shape[0]
            row, col = int(data["row"]), int(data["col"])
            if not (0 <= row < n and 0 <= col < n):
                raise ValueError("Coordinates outside the body image")
            self.body.damage(row, col)
        else:
            raise ValueError("Unknown action")

    def state(self):
        b, p = self.body, self.ins.parameters
        stats = {
            "step": b.step_count, "integrity": f"{b.integrity():.3f}",
            "living": f"{b.living_material():.3f}", "shell": f"{b.shell_material():.3f}",
            "experience": len(self.dna.accumulated_experience),
            "wounds": f"{b.damage_count} / {b.healing_count}",
            "depth": f"{self.dna.hierarchical_depth():.3f}", "seed": self.seed,
            **{key: f"{p[key]:.3f}" for key in ("shell_fraction", "adaptation", "growth_rate")},
        }
        return dict(lang=self.lang, theme=self.theme, running=self.running, text=TEXT[self.lang],
                    stats=stats, size=b.material.shape[0], field=self.field_image,
                    body=png(body_image(b, "#000000" if self.theme == "dark" else "#ffffff")))


def serve(seed: int, lang: str, theme: str, conditions: EmbodimentConditions,
          port: int = 8000, open_browser: bool = True):
    simulation = Simulation(seed, lang, theme, conditions)
    page = Path(__file__).with_name("web.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, content, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if self.path == "/":
                self.reply(200, page, "text/html; charset=utf-8")
            elif self.path == "/api/state":
                self.reply(200, json.dumps(simulation.state()).encode(), "application/json")
            else:
                self.reply(404, b"Not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/action":
                self.reply(404, b"Not found", "text/plain")
                return
            # Accept mutations only from this local page.
            origin = self.headers.get("Origin")
            if origin and origin != f"http://{self.headers.get('Host')}":
                self.reply(403, b"Invalid origin", "text/plain")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4096:
                    raise ValueError("Invalid request length")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("Expected an object")
                simulation.action(data)
            except (ValueError, KeyError, TypeError, OverflowError):
                self.reply(400, b"Invalid action", "text/plain")
                return
            self.reply(200, json.dumps(simulation.state()).encode(), "application/json")

        def log_message(self, *_):
            pass

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"CloudDNA: {url}\nStop: Ctrl+C", flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
