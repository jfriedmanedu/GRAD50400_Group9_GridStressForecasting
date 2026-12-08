# Renewable Energy & Regional Grid Stress Forecasting

**Course:** GRAD 50400: Advanced AI Fundamentals for Technical Professionals (Purdue University, Fall 2026)  
**Team 9:** Jacob Friedman, Jaime Nunez, Mridul Kumar, and Yida Zhao  
**Final Presentation:** [Watch Recorded Video (Google Drive)](https://drive.google.com/file/d/1uTczcr0JvnK2HuCC2OwDz9ihb-OpxhTk/view?usp=sharing) | [Slide Deck PDF](ProjectCheckpointFinal/FinalProject_Presentation_Group9.pdf)

---

## Project Overview & Key Results

Electric grid operators have to keep real-time generation matched to consumer demand every hour, and rising wind and solar penetration makes that balance harder to predict. Instead of forecasting gross electricity demand alone, this project models hourly **Net Load** (`Demand_MW - Wind_MW - Solar_MW`) and **95th-percentile grid stress events** (`Net_Load_MW > Q95` per region) across seven major U.S. Energy Information Administration (EIA) balancing authorities (`CISO`, `ERCO`, `ISNE`, `MISO`, `NYIS`, `PJM`, and `SWPP`) from January 1, 2021 through December 31, 2024. Combining EIA Form 930 hourly grid telemetry, NOAA Local Climatological Data (LCD) airport surface weather observations, and HIFLD balancing-authority boundary polygons yields a unified modeling panel of `245,424` hourly rows across `85` columns (`24` targetless rows from the November 2 to 3, 2024 CISO outage are removed from the `245,448`-row clean audit table).

All modeling work follows a strict chronological boundary. Data from 2021 through 2023 (`183,960` rows) serves as the development window for 10-fold expanding-window cross-validation, hyperparameter tuning, post-hoc probability calibration, and threshold fitting, while 2024 (`61,464` rows) stays untouched as a one-time holdout benchmark. Looking closer at the data, splitting the problem into continuous megawatt regression and binary stress alerting exposes an operational trade-off: continuous point forecasts track daily load shapes well, yet operators still need calibrated tail probabilities to flag rare reserve-margin spikes early. Using two complementary model families addresses both needs.

| Sub-Group & Model | Evaluation Metric | Step 1 Target | Achieved 2024 Holdout Result | Status |
| :--- | :--- | :--- | :--- | :--- |
| Sub-Group A: Global TFT | Pooled $R^2$ / Regional Pass | $\ge 0.70$ | 0.9806 pooled (6 of 7 BAs $\ge 0.70$) | Met (6/7 BAs) |
| Sub-Group A: Global TFT | Pooled NRMSE / Regional Pass | $\le 10.0\%$ | 10.85% pooled (4 of 7 BAs $\le 10\%$) | 10.02% post-hoc 3-model ensemble |
| Sub-Group A: Global TFT | RMSE vs. Lag24 Persistence | Beat Lag24 (5,308.38 MW) | 3,886.08 MW (-26.8% RMSE) | Exceeded |
| Sub-Group B: Calibrated LightGBM | Pooled Recall (Q95 Stress) | $\ge 75.0\%$ | 75.37% (2,001 of 2,655 events) | Met |
| Sub-Group B: Calibrated LightGBM | Pooled False Positive Rate | $\le 15.0\%$ | 0.46% (88.15% Precision) | Exceeded |
| Sub-Group B: Calibrated LightGBM | Pooled PR-AUC & ECE | Beat baselines | PR-AUC = 0.9171, ECE = 0.0042 | Exceeded |

---

## Repository Structure

This repository keeps the original folder layout and filenames (including `DataPreperation.ipynb`) so every notebook's relative paths resolve without editing code. Large data files exceeding 50 MB are managed with Git LFS, and all pre-trained model weights, evaluation tables, and figures are included for fast reproduction.

```text
GRAD50400_Group9_GridStressForecasting/
├── .gitattributes                                              # Git LFS rules for >50 MB CSV and GeoJSON files
├── .gitignore                                                  # Excludes __pycache__, venvs, checkpoints, and transcripts
├── README.md
├── Data Preparation/
│   ├── DataPreperation.ipynb                                   # Full 2021-2024 ETL, cleaning, spatial join, and feature pipeline
│   ├── DataPreperation.html                                    # Static HTML snapshot for quick inspection
│   └── DataPreperation.pdf                                     # Static PDF snapshot of the data prep run
├── Datasets/
│   ├── pulldata.py                                             # CLI downloader and integrity verifier for EIA, NOAA, and HIFLD
│   └── data/
│       ├── processed/
│       │   ├── data_prep_metadata.json                         # Pipeline v2.2.0 schema, station mapping, and QC audit contract
│       │   ├── integrated_grid_weather_2021_2024_clean.csv     # 245,448 x 85 audit panel (Git LFS, 173.94 MB)
│       │   └── integrated_grid_weather_2021_2024_modeling.csv  # 245,424 x 85 modeling panel (Git LFS, 173.93 MB)
│       └── raw/
│           ├── boundaries/
│           │   └── HIFLD_Control_Areas.geojson                 # Balancing-authority polygons (Git LFS, 63.64 MB)
│           ├── eia/                                            # 8 semi-annual EIA-930 balance CSVs + reference workbook
│           └── noaa/
│               ├── hourly/{2021,2022,2023,2024}/               # 60 NOAA LCD airport weather CSVs (15 stations x 4 years)
│               └── metadata/isd-history.csv                    # Master NOAA station coordinate index
├── ProjectCheckpoint1/
│   └── ProjectCheckpoint1_Group9.ipynb                         # Checkpoint 1: ERCOT pilot EDA and multi-year suitability audit
├── ProjectCheckpoint2/
│   └── ProjectCheckpoint2_Group9.ipynb                         # Checkpoint 2: Sub-Group A/B modeling proposals and coding appendix
└── ProjectCheckpointFinal/
    ├── FinalProject_Presentation_Group9.pdf                    # Final 14-slide project presentation deck (PDF)
    ├── Team9_Final_Project_Writeup.ipynb                       # Final Team 9 report (Markdown narrative + embedded figures)
    ├── SubGroupA_ModelingAndEvaluation.ipynb                   # Sub-Group A: Global Temporal Fusion Transformer (regression)
    ├── SubGroupB_ModelingAndEvaluation.ipynb                   # Sub-Group B: Platt-calibrated LightGBM (Q95 classification)
    └── outputs/
        ├── final_report_figures/                               # Checkpoint 1 summary figures referenced in the final write-up
        ├── subgroup_a_tft/                                     # TFT metrics CSVs, 16 figures, and 9 saved .pt checkpoints
        └── subgroup_b_lgbm/                                    # LightGBM metrics CSVs, 13 figures, and 6 .joblib bundles
```

---

## Prerequisites, Git LFS, and Hardware Requirements

Before cloning or running the notebooks, verify that Git, Git LFS, and Python 3.10 or newer (tested on Python 3.12.10) are installed locally. Three files in `Datasets/data/` exceed GitHub's 100 MB per-file push limit: `integrated_grid_weather_2021_2024_clean.csv` (173.94 MB), `integrated_grid_weather_2021_2024_modeling.csv` (173.93 MB), and `HIFLD_Control_Areas.geojson` (63.64 MB). Tracking only those three files in Git LFS keeps total LFS storage around 412 MB, which stays comfortably inside GitHub's 1 GB free LFS tier while keeping the dataset runnable immediately after cloning.

```bash
git lfs install
git clone https://github.com/jfriedmanedu/GRAD50400_Group9_GridStressForecasting.git
cd GRAD50400_Group9_GridStressForecasting
git lfs pull
```

If `git lfs pull` is skipped, the two processed CSVs remain tiny pointer text files and pandas will fail when reading them. Confirm the CSVs are hydrated (~174 MB each) before launching Jupyter.

Hardware needs vary substantially by stage. Data verification, exploratory notebooks, `DataPreperation.ipynb`, Sub-Group B LightGBM, and checkpoint-backed inference for Sub-Group A all run smoothly on a standard multi-core CPU with 16 GB+ RAM. In practice, full end-to-end training from scratch shifts the bottleneck to the Temporal Fusion Transformer: on an NVIDIA GeForce RTX 5070 Ti (`bf16-mixed` precision), the complete Sub-Group A notebook ran for `627.07` minutes (~10.5 hours) across Optuna CV, final refit, peer-review diagnostics, and the three-model post-hoc ensemble, whereas 2024 holdout inference from saved checkpoints took `2.13` seconds. Sub-Group B's full LightGBM pipeline took `59.17` minutes on the same machine (`53.91` minutes for 60-trial Optuna CV and nested calibration; `15.72` seconds for the final refit). Keep `LOAD_FROM_CHECKPOINT = True` unless you intentionally want to retrain from zero.

---

## Python Environment Setup

Create an isolated virtual environment from the repository root and install the packages needed for the parts of the pipeline you plan to run.

```bash
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
```

### Option A: Data Preparation, Verification, and Checkpoint Notebooks (CPU)

```bash
pip install pandas numpy matplotlib seaborn scipy openpyxl requests tqdm jupyterlab
```

### Option B: Full Modeling Stack (Sub-Group A + Sub-Group B)

Install PyTorch matching your local CUDA driver from [pytorch.org](https://pytorch.org/get-started/locally/) if retraining on GPU, then install the remaining modeling libraries:

```bash
pip install "lightgbm==4.6.0" scikit-learn optuna shap joblib lightning pytorch-forecasting
```

If dependencies are already installed via the commands above, you can skip the `%pip install` setup cells when running the notebooks.

---

## How to Run and Use Every File

**Critical working directory rule:** Every notebook resolves data and output paths relative to its own folder (`../Datasets/data/...` for data and `outputs/...` for figures and checkpoints). Always open and run each notebook with its containing subfolder as the current working directory, which is the default behavior in VS Code and JupyterLab.

### 1. Raw Data Ingestion & Integrity Audit (`Datasets/pulldata.py`)

`Datasets/pulldata.py` automates downloading and schema-checking all four raw sources: the eight EIA-930 six-month balance CSVs plus `EIA930_Reference_Tables.xlsx`, the HIFLD control-area GeoJSON, NOAA's `isd-history.csv` master station index, and 60 NOAA LCD hourly airport files across 15 stations and 4 years. Because `BASE_DIR = Path("data/raw")` is relative, run the script from inside `Datasets/`:

```bash
cd Datasets

# Verify the raw datasets already included in this repository (no network download)
python pulldata.py --verify-only

# Optional: re-download missing files from EIA, HIFLD, and NOAA using 4 worker threads
python pulldata.py --workers 4

# Optional: download EIA, HIFLD, and NOAA station metadata without hourly LCD weather files
python pulldata.py --skip-weather
```

### 2. Exploratory & Proposal Checkpoints (`ProjectCheckpoint1` and `ProjectCheckpoint2`)

* **`ProjectCheckpoint1/ProjectCheckpoint1_Group9.ipynb`:** Executes the initial feasibility audit on raw EIA-930, NOAA LCD, and HIFLD files, including the January to June 2021 ERCOT pilot, univariate distribution checks, bivariate temperature-demand diagnostics, and multi-year station completeness validation. Run top-to-bottom after installing Option A packages (you can skip the top `%pip install` cell if packages are already installed).
* **`ProjectCheckpoint2/ProjectCheckpoint2_Group9.ipynb`:** Formalizes the modeling and evaluation designs for Sub-Group A (regression) and Sub-Group B (classification), paired with the underlying data suitability coding appendix. Open from `ProjectCheckpoint2/` and run sequentially if reproducing the Checkpoint 2 exploratory tables.

### 3. Production Data Preparation Pipeline (`Data Preparation/DataPreperation.ipynb`)

This notebook implements pipeline `v2.2.0` across the entire 2021 to 2024 span. It reconciles EIA-930 schema shifts (such as `Net Generation (MW) from Solar` splitting into integrated battery storage columns in late 2024), applies uniform physical bounds without special-casing Winter Storm Uri, maps airport stations to balancing authorities via HIFLD polygons (including Los Angeles enclave resolution), aligns all timestamps to UTC and local standard time, engineers causal 24-hour and 1-hour lags, and defers `Q95` stress labeling to downstream training folds.

Pre-built outputs (`integrated_grid_weather_2021_2024_clean.csv`, `integrated_grid_weather_2021_2024_modeling.csv`, and `data_prep_metadata.json`) already reside in `Datasets/data/processed/`, so re-running this notebook is optional. If you want to review the outputs without executing code, open `Data Preparation/DataPreperation.html` in a browser or `Data Preparation/DataPreperation.pdf`. If re-running from scratch, open `DataPreperation.ipynb` from `Data Preparation/` and run all cells; note that `openpyxl` is required to parse `EIA930_Reference_Tables.xlsx`.

### 4. Sub-Group A: Global Temporal Fusion Transformer (`ProjectCheckpointFinal/SubGroupA_ModelingAndEvaluation.ipynb`)

This notebook trains and evaluates the global day-ahead `TemporalFusionTransformer` predicting continuous `Net_Load_MW` across all seven balancing authorities, along with baseline comparisons (`Lag24`, `Lag168`, `EIA_Forecast`), Winter Storm Uri out-of-sample checks, midday solar concept drift diagnostics, Variable Selection Network (VSN) and attention extraction, peer-review ablations, and a post-hoc three-model SWA capacity ensemble (`h=32`, `h=64`, `h=96`).

Before running the notebook, review the configuration flags in Cell 3 (skip Cell 2 if packages are already installed in your environment):

* `LOAD_FROM_CHECKPOINT = True` (default): Reloads the 9 pre-trained `.pt` weights from `outputs/subgroup_a_tft/checkpoints/` (`global_tft_2021_2023_final_weights.pt`, `refined_tft_h32.pt`, `refined_tft_h64.pt`, `refined_tft_h96.pt`, and the peer-review/Uri checkpoints) to regenerate evaluations and figures quickly without repeating the 10.5-hour training run.
* `FAST_DEV_RUN = False`: Set to `True` to run a fast 2-epoch smoke test (`N_OPTUNA_TRIALS` remains active unless lowered) before committing to a full refit.
* `DEVICE_MODE = "auto"`: Accepts `"auto"`, `"cuda"`, or `"cpu"`. Keep `NUM_WORKERS = 0` on Windows to avoid multiprocessing DataLoader errors.
* `CV_FOLDS = 10` and `N_OPTUNA_TRIALS = 20`: Controls the expanding-window chronological CV schedule and hyperparameter search budget when `LOAD_FROM_CHECKPOINT = False`.

All exported tables (`.csv`), figures (`fig01_*.png` through `fig16_*.png`), and weights (`.pt`) live under `ProjectCheckpointFinal/outputs/subgroup_a_tft/`.

### 5. Sub-Group B: Calibrated Cost-Sensitive LightGBM (`ProjectCheckpointFinal/SubGroupB_ModelingAndEvaluation.ipynb`)

This notebook trains and evaluates a global cost-sensitive `LGBMClassifier` predicting whether hourly `Net_Load_MW` exceeds each region's training-derived `Q95` threshold. It performs fold-internal `Q95` labeling, regional median/`Q95` MW ratio scaling, 10-fold expanding chronological CV with 60 Optuna trials, nested post-hoc calibration comparison (raw vs. Platt sigmoid vs. isotonic regression), pooled out-of-fold alert threshold selection, 2024 holdout evaluation, Winter Storm Uri out-of-sample benchmarking, exact TreeSHAP attribution, and three peer-review diagnostic audits.

Key configuration flags in Cell 3:

* `LOAD_FROM_CHECKPOINT = True` (default): Reloads the 6 pre-fitted `.joblib` bundles in `outputs/subgroup_b_lgbm/checkpoints/` (`lgbm_cv_optuna_bundle.joblib`, `lgbm_2021_2023_final_bundle.joblib`, `lgbm_uri_oos_bundle.joblib`, `treeshap_2024_bundle.joblib`, `lgbm_2021_2023_recency_1p0yr.joblib`, and `lgbm_2021_2023_no_wind_ablation.joblib`).
* `FAST_DEV_RUN = False`: Set to `True` to drop `EFFECTIVE_OPTUNA_TRIALS` from `60` to `5` for rapid iteration.
* `DEVICE_MODE = "auto"`: Probes GPU/CUDA LightGBM support first and automatically falls back to CPU if LightGBM was built without GPU support.

All exported tables (`.csv`), figures (`fig01_*.png` through `fig13_*.png`), and bundles (`.joblib`) live under `ProjectCheckpointFinal/outputs/subgroup_b_lgbm/`.

### 6. Final Team Write-Up (`ProjectCheckpointFinal/Team9_Final_Project_Writeup.ipynb`)

`Team9_Final_Project_Writeup.ipynb` is a 16-cell pure Markdown report synthesizing Steps 1 through 5 across both sub-groups. It contains no executable code cells and embeds images directly via relative `<img src="outputs/...">` tags pointing into `ProjectCheckpointFinal/outputs/final_report_figures/`, `outputs/subgroup_a_tft/`, and `outputs/subgroup_b_lgbm/`. Keep `Team9_Final_Project_Writeup.ipynb` inside `ProjectCheckpointFinal/` alongside `outputs/` when viewing it in VS Code, JupyterLab, or GitHub so every embedded figure renders properly.

### 7. Final Presentation Slides & Recorded Walkthrough

The 14-slide summary deck is stored directly in [`ProjectCheckpointFinal/FinalProject_Presentation_Group9.pdf`](ProjectCheckpointFinal/FinalProject_Presentation_Group9.pdf). Because the full narrated recording is roughly 384 MB, it is hosted externally rather than committed to Git; you can stream or download it directly on Google Drive: [Final Project Presentation Video (Google Drive)](https://drive.google.com/file/d/1uTczcr0JvnK2HuCC2OwDz9ihb-OpxhTk/view?usp=sharing).

---

## Publishing to a Private GitHub Repository

This directory is already initialized on branch `main` with `.gitignore` and Git LFS tracking configured. Once you create an empty private repository on GitHub (do not initialize it with a README or `.gitignore` on GitHub), link and push it from the repository root:

```bash
git remote add origin https://github.com/jfriedmanedu/GRAD50400_Group9_GridStressForecasting.git
git push -u origin main
```

Expect the first push to upload roughly 412 MB of Git LFS objects alongside the standard Git objects (~70 MB of code, raw CSVs, and model outputs). Verify on GitHub that your account's Git LFS quota has at least 450 MB of storage and bandwidth available before pushing.

---

## Practical Notes & Known Limitations

* **Google Colab usage:** Colab sessions do not automatically pull Git LFS pointers when downloading ZIP archives from GitHub. If running in Colab, clone with `git lfs install && git clone ...` inside the runtime, or upload the hydrated `Datasets/` and `outputs/` folders directly and ensure each notebook executes from its corresponding subfolder.
* **Cloud-synced folders (OneDrive / Dropbox):** Running long Git or PyTorch checkpoint writes inside an actively syncing OneDrive folder can occasionally trigger file-lock contention on `.git/` index files or `.pt` writes. If you plan heavy local training runs, clone a working copy into a non-synced local path (such as `C:\Repos\` on Windows).
* **Domain & telemetry caveats:** `NYIS` does not report metered utility-scale solar generation separately in the 2021 to 2024 EIA-930 balance files (`BA_Has_Metered_Solar = False`), meaning behind-the-meter solar expansion appears as midday net-load drift rather than explicit `Solar_MW`. Airport Class-1 weather stations (`15` stations across `7` regions) also act as spatial proxies for regional weather rather than full gridded reanalysis, which introduces local noise in wind-heavy regions like `SWPP` and `ISNE`.
