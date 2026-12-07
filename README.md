# Simulation code for "Spatial coordination of radial glial cell cycles during neocortical module formation"

Python code for the simulation of SCPN allocation to radial fibers
(Fig. 3, Extended Data Fig. 6, Extended Data Fig. 7).

Tested with Python 3.13.5, numpy 2.5.4, scipy 1.18.1, pandas 3.1.0, matplotlib 3.11.2.

```
pip install -r requirements.txt
```

## Files

| File | Content | Figure |
|---|---|---|
| `simulation_model.py` | Model (hexagonal lattice of 902 RGCs, cell cycle, neuron generation, tangential migration, axon trapping), rescaling to experimental coordinates, relative density | – |
| `figure_style.py` | Shared figure style following the published figures (Arial, panel sizes in mm, PDF with editable text, plus SVG whose words stay whole text objects in Illustrator) | – |
| `01_run_grid_search.py` | Runs the 2,304 parameter combinations | Fig. 3e, j–o; ED Fig. 7 |
| `02_plot_grid_search.py` | SCPN generation probability; histogram of the allocation ratio and its dependence on each parameter | Fig. 3d, e, j–o |
| `03_flat_generation_probability.py` | Flat SCPN generation probability vs the original half-normal one | ED Fig. 6a–d |
| `04_hexagonal_order_vs_bias.py` | Progressive randomization of the initial phase assignment; hexatic order (mean \|ψ6\|) vs CV / accumulation ratio | ED Fig. 6e, f |
| `05_isolated_fiber_prediction.py` | Allocation ratio vs isolated fiber ratio and normalized relative density; prediction from the experimental isolated fiber ratio | ED Fig. 7e, f |
| `06_example_conditions.py` | The two example conditions (Fig. 3f–i-style cell-cycle maps and fiber counts, plus detailed traces, rescaled coordinates, and relative density) | Fig. 3f–i; ED Fig. 7a–d |

## Reproduction

The grid-search CSV is not included in this repository. Generate it locally before
running the grid-search plotting and prediction scripts. The figures of the paper were made
with seed 0:

```
python 01_run_grid_search.py --seed 0 --out results/grid_search.csv
python 02_plot_grid_search.py --csv results/grid_search.csv  # Fig. 3d, e, j-o
python 05_isolated_fiber_prediction.py --csv results/grid_search.csv  # ED Fig. 7e, f
python 04_hexagonal_order_vs_bias.py        # ED Fig. 6e, f (r = 0.91 and r = 0.43), ~4 min
python 03_flat_generation_probability.py    # ED Fig. 6a-d (5 repetitions), ~30 min with 10 cores
python 06_example_conditions.py --seed 0    # Fig. 3f-i, ED Fig. 7a-d
```

Each script saves its figures to `results/` (`--out-dir`) as PDF, SVG and PNG.

### Random seeds

`03` and `04` use base seed 0 by default, so repeated runs give the same output; `04` reproduces
the published results exactly. `--random-seed` runs them with a random base seed instead.
`01` and `06` use a random base seed unless `--seed` is given. The seed of each of the 2,304
conditions is derived from the base seed and the condition index, so `--seed 0` reproduces the
grid of the paper exactly, regardless of the number of workers. Without `--seed`, a regenerated grid
agrees statistically but not run by run.

### Example conditions (Fig. 3f–i, ED Fig. 7a–d)

| Parameter | Condition 1 | Condition 2 |
|---|---|---|
| `cycle_diff` | 0.5 | 0.01 |
| `cyclerandomness` | 0.01 | 0.1 |
| `IPratio` | 0.5 | 0.1 |
| `tangentialmigrationprob` | 0.5 | 1/36 |
| `tangentialmigrationcellcycle` | 0.5 | 0.2 |
| `trapeffectiveheight` | 0 (trapping from 36 h) | 0 (trapping from 36 h) |

### Window shown in Fig. 3h, i

Each panel shows 17 fibers: a type-0 fiber, its six type-0 neighbors and the ten type-1 fibers between
them. Among the windows centered on a type-0 fiber and lying inside the field, `06` shows the one nearest
to the center of the field in which every type-0 fiber has ≥2 SCPNs and more SCPNs than every type-1
fiber. Condition 1 has 33 such windows out of 224 with seed 0 (290 of 2,240 over seeds 0–9). Condition 2
has none, so the window nearest to the center is shown. `06` prints these counts.

## Parameters

| Parameter (column name) | Values |
|---|---|
| Phase difference between the two RGC populations (`cycle_diff`) | 0.01, 0.1, 0.3, 0.5 |
| Phase variation within each population (`cyclerandomness`) | 0.01, 0.1, 0.3, 0.5 |
| Generation ratio of intermediate progenitors (`IPratio`) | 0.1, 0.3, 0.5 |
| Probability of tangential migration per 20-min bin (`tangentialmigrationprob`) | 1/36, 1/12, 1/6, 0.5 |
| Cell cycle threshold for tangential migration (`tangentialmigrationcellcycle`) | 0.2, 0.5, 0.8, 1.0 |
| Axon trapping (`trapeffectiveheight`, bins) | 0, 36, 360 (= trapping from 36 h, 48 h after generation, none) |

Fixed: 120 h, 360 bins, cell cycle 12 h, 18 × 18 lattice (324 + 578 RGCs), tangential migration
24–36 h after generation, half-normal generation probability over 101 bins (~34 h).
For Extended Data Fig. 7, the isolated fiber ratio is the fraction of fibers with no simulated
neurons assigned to them, and the relative density uses all simulated neurons as references.

## License

MIT License (see `LICENSE`).
