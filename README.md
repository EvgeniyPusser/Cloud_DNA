# Living Things v0.5 — CloudDNA

A minimal working model of a non-biological living object:
a vector (CloudDNA) receives a fate, accumulates experience, and is translated
by a morphogenetic module into a 2D body with a **living inner structure** and
a **non-living shell**.

## Run

### Browser / Браузер

```powershell
pip install -r requirements.txt
python main.py --web --lang ru
```

The browser opens automatically at **http://127.0.0.1:8000**.
Use **Русский / English** to switch languages and **White background / Black background**
to switch between white and black backgrounds without resetting the simulation.
Pause/resume, random damage, new seed, and click-to-damage are available.

Браузер откроется автоматически. Кнопки **Русский / English** меняют язык,
**Белый фон / Чёрный фон** — фон. Симуляция при переключении продолжается.
Можно поставить её на паузу, повредить тело кнопкой или щелчком и создать новый seed.

Keep the terminal open; stop the server with **Ctrl+C**.
If port 8000 is busy, use `--port 8001`.
Use `--no-browser` to start without opening a browser tab.
This is a local server; tabs share one simulation, which advances while a tab is visible.

### Desktop window

```
pip install -r requirements.txt
python main.py
```

Options: `--seed 3 --lang ru --theme light --stress 0.8 --demand 0.4`
Without a window: `python main.py --save output/result.png --steps 300 --damage-at 150`

In the window: Run/Pause, Damage, New seed, RU/EN, Theme. Click on the body to damage it.

## Principles (Specification Kit v0.5)

1. **An embodied vector receives a fate.** Before `embody()` CloudDNA is a potential; after it, experience accumulates.
2. **Accumulation instead of selection.** Every event is stored forever; a child inherits all of it.
3. **Fate does not rewrite the genome.** `core` is read-only; experience acts through the regulatory layer and the InternalAdapter.
4. **Every vector knows all hierarchy levels** (object, street, district, city, noosphere).
5. **Inner living structure vs outer non-living shell.** The shell grows only from the living structure.
6. **Growth and healing are one mechanism.**
7. **The embodied instance and its cloud replica are not the same.**
8. **Sacred invariants:** chosen genes stay inside fixed bounds in every embodiment.

## Files

| File | What it does |
|---|---|
| `core/cloud_dna.py` | Genome, regulatory layer, experience, hierarchy awareness, sacred invariants, replica, inheritance |
| `core/internal_adapter.py` | 2-layer NumPy network inside the genome; soft Hebbian adaptation with noise |
| `core/embodiment.py` | Conditions, morphogenetic field, growth instruction |
| `core/morphogenetic_module.py` | Vector + conditions -> shape, reaction-diffusion pattern, tension, inner/shell split, growth and healing maps |
| `sim/body2d.py` | Grows the body step by step from a central "egg"; damage and healing |
| `sim/app.py`, `sim/i18n.py` | Window, English/Russian, dark/light theme |
| `main.py` | Entry point |

## How the vector is read (64 genes)

Each gene g is mapped to 0..1 by s(g) = (tanh(g) + 1) / 2.

| Genes | Meaning |
|---|---|
| 0–7 | Shape: base radius, 3 lobes and their phases, elongation |
| 8–9 | Internal organisation: Gray-Scott parameters F and k |
| 16 | Shell tendency |
| 17 | Growth temper |
| 24–27 | Sensitivity to street, district, city, noosphere |
| 32–63 | 16 seed points of the internal pattern |

All numeric constants (rates, thresholds, gene groups) are first-experiment parameters, not established values.

**Author:** Evgenii Bogomazov-Pusser
