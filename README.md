# PLUME: physics-anchored downwash–pollen plume surrogate for drone spray pollination

This folder holds the code for the manuscript *Physics-Anchored Downwash–Pollen Plume Surrogate with Residual-Calibrated, Gust-Robust Hover-Pose and Droplet Selection for Drone Spray Pollination of Tree Canopies*. It covers the reduced-order Lagrangian teacher, the surrogates, the release-selection rule and every experiment, table and figure in the paper.

## Files

| File | Purpose |
|---|---|
| `plume.py` | Teacher: canopy scene, momentum-theory downwash jet, canopy drag, Stokes relaxation, Ornstein–Uhlenbeck turbulence, impaction, droplet fates. Closed-form prior and physics features. NumPy MLP with Adam. Surrogates (`FateSurrogate` in `plume`, `mlp` and `mlp_phys` modes, `IndepRegressor` with gradient boosting, `PriorOnly`). Pose grid and wind sampler. |
| `datagen.py` | Simulates the train (3000), validation (500), test (600), strong-wind (400) and dense-canopy (400) release sets as `data_*.pkl`. |
| `experiments_b.py` | `s1`: surrogate accuracy and data efficiency. `residuals`: validation log-residuals. `s2`: release decisions for 30 clusters × 3 wind regimes, including ablations and sensitivity. `s4`: physical trends of the teacher. |
| `extra_b.py` | Teacher convergence, network-width sensitivity and error breakdown by wind speed and droplet size. |
| `misspec_b.py` | Decisions planned with one wind regime and evaluated in another. |
| `reliab_b.py` | Miss rate of the residual-calibrated lower bound against the nominal level on held-out releases. |
| `analyze_b.py` | Aggregates results into `numbers_b.json` and runs the statistical tests (Wilcoxon, Holm). |
| `figs_b.py` | Draws all grayscale figures into `figs/`. |

## Reproduce

```bash
pip install -r requirements.txt
python datagen.py
python experiments_b.py s1
python experiments_b.py s2
python experiments_b.py s4
python extra_b.py
python misspec_b.py
python reliab_b.py
python analyze_b.py
python figs_b.py arch scene trend scatter eff frontier drift break land reliab poses
```

Results are written to `results/`. All randomness is seeded. On one CPU core the full run takes a few hours, most of it in teacher simulation for `datagen.py` and `s2`.

## Notes

- All results come from the reduced-order teacher, not from CFD or field measurements. The surrogate and decision rule can be retrained on other deposition data by replacing the teacher's counts.
- Dose is in units of the per-cluster requirement `D* = 1`.

## License

MIT
