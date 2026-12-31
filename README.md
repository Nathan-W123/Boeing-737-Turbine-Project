# 737-class turbofan engine

[![The engine powers up, opens to show the air and fire moving through it, then closes again](pictures/engine_running.webp)](https://nathan-w123.github.io/Boeing-737-Turbine-Project/)

**[Open the live 3D engine](https://nathan-w123.github.io/Boeing-737-Turbine-Project/)** to turn it, cut it open and pull the power lever yourself.

A full-size computer model of a jet engine in the class that powers the Boeing 737, with the code used to size and check it.

This is a concept study, checked by calculation only. The clip and the live page animate the CAD model, slowed down 800 times. They are not an airflow simulation.

## Results

| | This design | Limit |
| --- | --- | --- |
| Take-off thrust | 27,380 lbf | At least 27,300 |
| Exhaust temperature | 903 °C | At most 950 |
| Calculation checks passed | 54 of 54 | All |
| Turbine disk burst at 120% speed | 1.58x | At least 1.00x |
| Turbine blade root curves, 3D check | 653 MPa | At most 669 |
| Worst turbine cooling hole, 3D check | **20,390 flights (fails)** | 60,000 |

Many checks pass with almost no margin, because the search trims each part until it only just passes.

## Known faults

1. The core turbine shaft stops 0.8 mm short of the compressor. The fan and low-pressure turbine sit loose on their shaft, with no splines.
2. 16 of the 18 blade rows have no roots to hold them in their disks.
3. The cases are too thin to hold a broken blade.
4. All nine compressor rows are drawn in titanium, which can catch fire where the air is hottest. The calculations assumed nickel alloy from row 4 back.
5. The burner liner would probably burn through. Its outer wall has no cooling holes.
6. Some oil and fuel lines end in the open beside hot metal.
7. The fan blade roots have sharp corners, where fatigue cracks start.
8. The turbine blade still fails at its worst cooling holes, its rear slots and the ends of its root contact faces. The first compressor disk just misses its strength limit on a second check, at 1.096x against 1.10x.
9. With both shafts linked by their shared bearing, one whirl speed lands at 5,355 rpm, next to the fan shaft's 5,382 rpm limit.

## Run the checks

```
pip install -r requirements.txt
python physics/check_design.py
```

This reruns all 54 checks on the final design and prints the margin on each. The other scripts run from inside `physics`:

| Command | What it does |
| --- | --- |
| `python search.py 1 fresh 60 450` | Searches turbine sizes from scratch: seed, start, population, generations |
| `python esearch.py hpt_best.json 1 fresh 60 420` | Searches engine sizes around the chosen turbine |
| `python linked_shaft_whirl.py hpt_best.json eng_best.json` | Whirl speeds with the two shafts linked |
| `python vdisk.py` | Rechecks each disk with a 2D model |
| `python convergence_chart.py` | Redraws the search chart |

## How it was made

The turbine went through 11 rounds of check, find what breaks and fix, and the whole engine went through 8. A computer search then set 64 sizes.

![Best score in each search run](pictures/convergence.png)

This is the best design found, not a proven global minimum. The best search from scratch landed within 0.2% of the chosen turbine and 0.4% of the chosen engine.

Each solver was first checked against a case with a known exact answer, listed in `results/solver_checks.json`.

The finished model has 790 parts and is 2,879 mm long:

![The finished engine model](pictures/cad_final.png)

![The engine cut in half along its length](pictures/cad_cutaway.png)

## What is in here

| Folder | Contents |
| --- | --- |
| `cad` | The whole engine as one STEP file, and the text source of every part |
| `physics` | The turbine and engine model, the searches, and every search run |
| `blade_3d_stress` | Working scripts for the 3D blade check. They use local paths and files that are not included, so they are here to read, not run |
| `results` | Final sizes, results and the history of each phase |
| `pictures` | Pictures from every phase |
| `viewer` | The live 3D page. The published copy is on the `gh-pages` branch |

## Run the live page on your computer

```
cd viewer
python -m http.server 8000
```

Then open http://localhost:8000. To change the page, edit `viewer/src/main.js`, then run `npm install` and `npm run build` in the same folder.

## Limits

- Calculation only: no physical test and no 3D airflow simulation.
- Thrust, speed and temperature limits are public. Most other engine data is private, so airflow, fuel flow, efficiencies and some material data are assumptions.
- Frames, cases, pipes, the gearbox and the fan blade attachments have no strength check.

This project is not connected to or endorsed by Boeing or CFM International.
