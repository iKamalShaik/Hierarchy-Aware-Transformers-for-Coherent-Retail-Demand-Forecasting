# Hierarchy-Aware M5 Forecasting

This project forecasts daily Walmart product sales over a 28-day horizon and evaluates accuracy and consistency across the M5 hierarchy. The main experiment uses a 56-day input history.

## Data and Setup

Download the files from the [M5 Forecasting Accuracy competition](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) after accepting its rules. Create a `data/` folder in the project root and extract all downloaded CSV files into it. The Python CLI requires `sales_train_evaluation.csv`, `calendar.csv`, and `sell_prices.csv`; the remaining competition CSVs may stay in `data/`.

For Python 3.10 or newer, install dependencies with:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the Jupyter Notebook

Open `M5_Forecasting_Standalone.ipynb` and select an environment with NumPy, Pandas, Matplotlib, tqdm, IPython, and PyTorch. Use a CUDA-enabled PyTorch environment for full-M5 neural training. The notebook currently looks for `M5 Datasets/`, so copy the required CSVs there or rename `data/` to `M5 Datasets/` before running it.

1. Run the setup, definitions, and data-loading cells in order.
2. Set `STORE_SCOPE` to `"CA_1"` or `"ALL"`; adjust `LOOKBACK`, `HORIZON`, `EPOCHS`, `STEPS_PER_EPOCH`, and `LAMBDAS` as needed.
3. Run M0 and the desired M1-M3 training sections, then run M4 for bottom-up forecasts and test scoring.

The notebook saves metrics and checkpoints as it runs. Set `RESUME_OUTPUT_DIR` to append results to an existing run. Full-M5 training can exceed GPU memory, especially with longer lookbacks.

## Run the Python Package

Run the M3 lambda sweep and M4 reconciliation over the full hierarchy:

```powershell
python -m m5_forecasting.experiment --data-dir data --output-dir "results/full_m5_lambda_sweep" --store ALL --m3-only --lambdas 3.5 3.75 4 4.25 4.5 --epochs 16 --steps-per-epoch 32 --seed 230 --device cuda
```

For a complete M0-M4 run, omit `--m3-only`. Use `--store CA_1` for the smaller single-store scope. See `python -m m5_forecasting.experiment --help` for all options.

## Methods and Results

| Model | Description |
|---|---|
| M0 | Repeat the most recent seven sales days across the horizon. |
| M1 | Shared Transformer using demand history only. |
| M2 | Transformer with historical covariates, static embeddings, and known future calendar features. |
| M3 | M2 trained with a hierarchy-coherence penalty weighted by $\lambda$. |
| M4 | Bottom-up reconciliation of selected M3 forecasts. |

The primary metric is M5-style WRMSSE, calculated for the project's historical validation and test periods. The best current full-M5 test result is M4 at $\lambda=3.75$: WRMSSE **0.8484**, compared with **0.8697** for M0. The corresponding unreconciled M3 score is **0.8806**. The validation sweep selected $\lambda=3.75$ with WRMSSE **0.7959**. These are historical backtest results, not competition leaderboard scores; the gain needs confirmation across more seeds and forecast periods.

The project also explored a revenue-weighted seven-day RMSSE proxy. In an earlier proxy-based run, M4 scored 0.9690 versus 0.9812 for M0. This proxy uses different scaling and revenue weights from M5 WRMSSE and is reported only as a separate exploratory analysis.

## Next Steps

Continue tuning the model and validate the $\lambda=3.75$ result. A 365-day input could help represent annual seasonality, but longer full-M5 runs have so far exceeded GPU memory limits. Temporal Fusion Transformer (TFT) is the next model family to evaluate after further trials of the current approach.

Run core tests with:

```powershell
python -m unittest discover -s tests -v
```