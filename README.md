# Hardware-Ready Multi-Objective Arterial Signal Coordination via Non-Reversible Parallel Tempering (`mex281_benchmark`)

Reproducible scientific benchmark accompanying the manuscript:

> **Diego Herrera Rivera** ([ORCID 0009-0007-3647-2471](https://orcid.org/0009-0007-3647-2471), Facultad de Medicina, Universidad Autónoma de Yucatán) and **Sofía Guadalupe Lora Koo** (Facultad de Contaduría y Administración, Universidad Autónoma de Yucatán). *Hardware-Ready Multi-Objective Arterial Signal Coordination via Non-Reversible Parallel Tempering on a Conservative Configuration Manifold*. Submitted to *Transportation Research Part C: Emerging Technologies* (2026).

**Repository:** <https://github.com/DiegoHR02/Hardware-Ready-Multi-Objective-Arterial-Signal-Coordination-via-Non-Reversible-Parallel-Tempering>

---

## Scientific Summary

- **Corridor & Macroscopic Calibration:** Peri-urban arterial **MEX-281 (Av. Jacinto Canek – Periférico – Ucú, Mérida, Yucatán, Mexico)**, $\approx 6.18\text{ km}$ core arterial (`6.71 km` including SICT lead-ins), $N = 10$ spatially audited active signalized intersections ($9$ two-phase, $1$ joined three-phase; $21$ continuous DOF on $\mathcal{Q}$, $\min d_{ij} = 332.89\text{ m}$), macroscopically calibrated against SICT *Datos Viales* stations (`1773 veh/h` base, `8%` heavy vehicles with `15%` sensitivity; GEH `0.96 / 1.09 / 1.23`, mean `1.10 < 4.0`). Microscopic Krauß parameters follow literature; out-of-sample dynamic robustness is tested under ballistic **IDM** ($\Delta t = 0.25\text{ s}$, FCD at $1\text{ Hz}$).
- **Method:** Finite-budget Non-Reversible Parallel Tempering with Deterministic Even–Odd swaps (**PT-DEO**, $M=6$, $C_{\text{ind}}=2$, 150 adaptive burn-in + 450 frozen stationary sweeps, $K_{\text{swap}}=1$) over the gauge-fixed product manifold $\mathcal{Q} = [C_{\min}, C_{\max}] \times \mathbb{T}^{N-1} \times \prod_i \Delta^{P_i-1}$, paired with exact largest-remainder 1-second discretization and leak-free post-MCMC robust selection over $\mathcal{S}_{\text{train}} = \{101, 102, 103\}$.
- **Hardware-Ready Output:** Compiles directly to deterministic 1-second Cycle–Split–Offset tables compatible with legacy municipal **NEMA TS2 / Type 170 / Model 2070** cabinets without modifying `canek.net.xml`.
- **Headline Results ($K=30$ paired CRN test seeds `1001..1030`, 1,470 primary + 330 diagnostic IDM strict `--time-to-teleport -1` simulations):**
  - **Base (`1.0x, 8% HV`):** `PT-DEO (E100)` cuts $D_{\text{net}}$ by **−34.7%** vs. `Field` (**−14.3%** vs. `Webster-Coord`, $p_{\text{adj}} = 8.4\times10^{-8}$) and $\text{CO}_2$ by **−11.5%** (**−3.2%** vs. `Webster-Coord`, $p_{\text{adj}} = 3.7\times10^{-8}$); `PT-DEO (D40/E40/W20)` cuts stops by **−45.6%** and $\text{TTC}<1.5\text{ s}$ by **−33.4%**, with **0 collisions across all 180 PT-DEO runs**.
  - **Heavy Fleet (`1.0x, 15% HV`):** `PT-DEO (D40/E40/W20)` dominates all baselines (`30/30` wins, **−33.1%** delay vs. `Field`, **−17.2%** vs. `Webster-Coord`, $p_{\text{adj}} = 3.7\times10^{-8}$, **0 collisions** vs. 12–67 in baselines).
  - **Congestion (`1.2x`):** `PT-DEO (D50/E50, high)` cuts delay by **−54.4%** vs. `Field` (**−71.0%** vs. `Webster-Coord`, **−51.5%** vs. `Max-Pressure`), achieves **0 collisions**, and increases completed trips by **+9.1%** (`30/30` wins, $p_{\text{adj}} = 2.6\times10^{-8}$).
  - **Out-of-Sample Ballistic IDM ($\Delta t = 0.25\text{ s}$):** `PT-DEO (D40/E40/W20)` achieves **−59.0%** delay vs. `Field` (**−6.8%** vs. `Webster-Coord`, $p_{\text{adj}} = 3.5\times10^{-5}$), **−61.6%** stops, and only **3 collisions** across 30 seeds (vs. 112 in `Field` and 88 in `Max-Pressure`).

## Verified Computational Environment (No GPU Required)

All optimizations and evaluations were executed on a standard consumer laptop without GPU acceleration:
- **CPU:** Intel(R) Core(TM) Ultra 7 155H (3.80 GHz, 16 physical cores / 22 logical threads, x64-based PC)
- **OS / Memory:** 16.0 GB installed physical RAM; Ubuntu 24.04 LTS under WSL2 (`Linux 6.18.58.1-microsoft-standard-WSL2`, 7.5 GiB RAM allocated to the Linux subsystem, 2.0 GiB swap, 3.8 GiB `/dev/shm` tmpfs)
- **Simulator:** Eclipse SUMO `1.29.0` (headless `libsumo`, Python `3.12.3`)
- **Measured Wall Times (12 `spawn` workers, `5.64x` speedup over single-core `12.55 s/sim`):** `1.63 h` (`0.7x`), `2.91–4.05 h` per Pareto point (`1.0x`), `3.84 h` (`1.2x`), and `~1.5 h` for the complete 1,470-simulation 30-seed paired evaluation.

## Repository Structure

```text
mex281_benchmark/
├── configs/        # Corridor YAML spec and Krauss / IDM HBEFA3 vehicle types
├── data/network/   # Immutable OSM/SUMO network, tls_metadata.json, edge_partitions.json
├── src/            # Core manifold, Hamiltonian, PT-DEO, baselines, FCD evaluator, reporting
├── scripts/        # End-to-end numbered CLI pipeline (00_profile -> 04_eval_30seeds_report)
├── tests/          # 31 unit tests covering symmetry, conservation, GEH, PT-DEO, FCD, reporting
├── results/        # Deployable NEMA XML plans, CSV/LaTeX tables, vector PDF & 300 dpi PNG figures
├── highlights.txt  # TR-C 5-bullet research highlights (<= 85 chars each)
├── CITATION.cff    # Machine-readable citation metadata
└── LICENSE         # MIT License
```

> **Note on demand files:** The 134 route files in `data/demand/` (~263 MB) are excluded from Git and regenerated deterministically by `scripts/01_build_and_calibrate.py`.

## Quickstart & Reproducibility (Ubuntu WSL2 / Linux, Python 3.12 + SUMO >= 1.29.0)

```bash
# 1. Create environment and install dependencies
python3 -m venv ~/.venvs/traffic
source ~/.venvs/traffic/bin/activate
pip install -r requirements.txt
export SUMO_HOME=$(python -c "import sumo; print(sumo.SUMO_HOME)")

# 2. Verify unit test suite (31/31 passing)
pytest -v

# 3. Regenerate publication figures (Fig. 1-6, vector PDF + 300 dpi PNG) and LaTeX tables (Tables 1-7) in ~12 s
python -m src.reporting

# 4. Full reproduction from scratch (network, demand, baselines, PT-DEO, 30-seed CRN eval)
python scripts/01_build_and_calibrate.py --workers 12
python scripts/02_run_baselines.py --workers 12
python scripts/03_run_pt_deo_pareto.py --regime base --workers 12 --r-opt 1
python scripts/03_run_pt_deo_pareto.py --regime low  --points pareto_D050_E050 --workers 12 --r-opt 1
python scripts/03_run_pt_deo_pareto.py --regime high --points pareto_D050_E050 --workers 12 --r-opt 1
python scripts/04_eval_30seeds_report.py --n-seeds 30 --regimes low base high --idm-step-length 0.25 --workers 12
```

## License & Citation

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for BibTeX/CFF citation details.
