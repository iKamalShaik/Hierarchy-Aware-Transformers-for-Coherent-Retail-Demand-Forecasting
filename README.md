# Hierarchy-Aware M5 Forecasting

This project implements the CA_1 development experiment described in `Milestone Update/MilestoneUpdate_Kshaik.pdf` and supports an opt-in run over the full M5 hierarchy. It forecasts 28 days from 56 days of history, then measures accuracy and hierarchy coherence.

## Setup

Create an environment with Python 3.10 or newer and install the dependencies:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The data loader expects `M5 Datasets/sales_train_evaluation.csv`, `calendar.csv`, and `sell_prices.csv`.


## Run The Standalone Notebook

`M5_Forecasting_Standalone.ipynb` contains its own data, model, scoring, and training definitions. It does not import the project Python files, but it does need the three M5 CSV files and a Python environment with NumPy, Pandas, Matplotlib, tqdm, IPython, and PyTorch. Use a CUDA-enabled PyTorch environment for full-M5 GPU training.

1. Place `M5 Datasets` beside the notebook or in an ancestor directory, then open the notebook and select the intended Python kernel.
2. In **Setup and Run Controls**, choose `STORE_SCOPE` (`"CA_1"` or `"ALL"`), `LOOKBACK`, `HORIZON`, `EPOCHS`, `STEPS_PER_EPOCH`, `SEED`, and `LAMBDAS`. Set `RUN_M1`, `RUN_M2`, and `RUN_M3` to `True` only for the stages you want to train. A full-M5 neural run needs a CUDA GPU in this notebook and can run out of GPU memory, especially for longer lookbacks.
3. Run **Setup and Run Controls**, **All Data, Model, Metric, and Training Definitions**, and **Load Data and Check the Hierarchy** in order. Run EDA if needed, then run M0 and the enabled model sections. Each completed scored split is appended immediately to the run's `metrics.csv`.
4. After M3 completes, run **M4: Bottom-Up Reconciliation and Final Artifacts** to score M3 and M4 on test and display the run summary. M3 candidates are scored on validation, and the M5-style WRMSSE selects the candidate.

The setup cell prints the run and assessment paths. It normally creates a new run folder; to add rows to an existing run, set `RESUME_OUTPUT_DIR` to that existing folder before running setup. If you change the lookback or horizon, rerun setup, definitions, and data loading before training. Save any results that exist only in the kernel before restarting it.

For a quick check after running M0:

```python
display(M0_METRICS[["model", "split", "wrmsse_proxy", "wrmsse_m5_style", "m5_forecast_start_day", "nce"]])
```
## Run With Python Files

Run the full M0-M4 experiment:

```powershell
python -m m5_forecasting.experiment --data-dir "M5 Datasets" --output-dir "results/full_16x32" --store CA_1 --epochs 16 --steps-per-epoch 32 --device auto
```

Run the M3 sweep and M4 reconciliation across all 10 stores and all 12 M5 hierarchy levels:

```powershell
python -m m5_forecasting.experiment --data-dir "M5 Datasets" --output-dir "results/full_m5_m3_16x32" --store ALL --m3-only --epochs 16 --steps-per-epoch 32 --seed 230 --device cuda
```

For a full M0-M4 run, omit `--m3-only`. Full M5 uses 42,840 series and is much more memory-intensive than CA_1; verify the selected GPU has enough memory before launching neural training.

To match a standalone notebook run with a 112-day lookback and lambda candidates 4 and 6:

```powershell
python -m m5_forecasting.experiment --data-dir "M5 Datasets" --output-dir "results/full_m5_112" --store ALL --m3-only --lookback 112 --lambdas 4 6 --epochs 16 --steps-per-epoch 32 --seed 230 --device cuda
```

Both workflows default to a 56-day lookback and 28-day horizon. Longer inputs increase GPU memory and compute requirements; start with a short pilot. Checkpoint model configurations record the lookback and horizon used for that run.

Run only the M3 coherence-weight sweep (plus the M0 benchmark and M4 reconciliation), skipping standalone M1/M2 training and the M1 overfit check:

```powershell
python -m m5_forecasting.experiment --m3-only --data-dir "M5 Datasets" --output-dir "results/m3_16x32" --store CA_1 --epochs 16 --steps-per-epoch 32 --seed 230 --device auto
```

For a quick data/metric run that does not require PyTorch:

```powershell
python -m m5_forecasting.experiment --baseline-only
```

The neural run samples rolling training origins on demand and trains over the selected hierarchy. By default it uses 16 epochs and 32 windows per epoch. M3 evaluates λ ∈ {0, 0.01, 0.1, 1.0} using the same seed and sampled windows for each candidate, then chooses λ using validation M5-style WRMSSE. Within each fit, the checkpoint is still selected by validation normalized MSE. The `--m3-only` option skips standalone M1/M2 fits and the M1 overfit check. M4 applies bottom-up reconciliation to the selected M3 forecasts. Set `--device cpu` or `--device cuda` to override automatic device selection; `auto` uses CUDA when available and otherwise CPU.

## Experiment Design

| Stage | Inputs and treatment |
|---|---|
| M0 | Repeat the final observed seven days four times |
| M1 | Shared Transformer, demand history only |
| M2 | M1 architecture plus historical price/calendar features, static identifier embeddings, and known future calendar features |
| M3 | M2 plus scale-normalized hierarchy coherence loss; select λ on validation |
| M4 | Bottom-up reconciliation of selected M3 forecasts |

The chronological split is fixed: days 1–1,885 train, 1,886–1,913 validation, and 1,914–1,941 test. Training origins are restricted so every target day is in the training partition. Validation is used for model/λ selection; test is reported only after selection. Prices are features only for the historical input window, never for the forecast horizon.

The CA_1 development hierarchy contains item, department, category, and store series (3,049 + 7 + 3 + 1 = 3,060). `--store ALL` loads the full 12-level M5 hierarchy with 42,840 series, including cross-store and state/total aggregates.

## Results And Tests

The Python experiment writes `metrics.csv`, `run_config.json`, `experiment_results.md`, model checkpoints, and M4 reconciled forecasts in the selected output directory. The notebook writes its metrics, configuration, checkpoints, and M4 forecasts in its run folder. Completed model checkpoints are saved during the run, with unique names; only the best M3 candidate's weights are retained on the CPU between fits.

Every newly scored row includes two distinct error metrics:

| Column | Meaning |
|---|---|
| `wrmsse_proxy` | Existing project proxy. Scales by seven-day sales differences and uses revenue weights from the end of the fixed training period. It remains available for comparison but no longer selects M3's λ. |
| `wrmsse_m5_style` | M5-style WRMSSE. Scales each series by one-day squared sales differences after its first nonzero sale, weights series by dollar sales in the 28 days immediately before that forecast, and averages equally across loaded hierarchy levels. |
| `m5_forecast_start_day` | The 1-based M5 day on which the scored forecast begins. For the standard split, validation begins at day 1886 and test at day 1914. |

Both metrics are lower-is-better. M3 selects λ using validation `wrmsse_m5_style`, without using test scores. For `ALL`, this score uses the 12 M5 levels; for `CA_1`, it uses only the four loaded levels and is therefore a subset score. The full-data results are historical backtest scores: they are not automatically official competition leaderboard scores. The competition's weighting and scaling rules are described in the [M5 Competitors Guide](https://github.com/Mcompetitions/M5-methods/blob/master/M5-Competitors-Guide.pdf). A positive-weight series with an undefined or zero scale, positive sales with missing or nonpositive prices, or a zero-revenue level causes an explicit error rather than a silently invented score.

Each completed model/split and M3 validation candidate is appended immediately to the output directory's `metrics.csv`, including run IDs, design choices, hyperparameters, selection settings, and training history. Reusing an output directory keeps its earlier metric rows. The standalone notebook follows the same behavior and prints both output paths.

When outputs are placed directly in `results/` or a run folder under it, `results/assessment/metrics.csv` is refreshed from existing `*metrics.csv` files. Its `source_metrics_file` column identifies each original file. **Existing CSV rows are not retroactively scored**: they retain a blank `wrmsse_m5_style` unless their forecasts are scored in a new run. The separately curated `results/assessment/metrics_final.csv` is not overwritten or automatically updated. For older rows, an adjacent run configuration is included as unverified context, since it may not describe every row. Older files may lack design details, and overlapping exports may duplicate observations; review their sources before comparing. The assessment file is a generated summary, not an archive of model weights. Existing notebook outputs that were never saved to a CSV cannot be recovered from files automatically.

## Rescore A Saved M4 Forecast

To score a saved `m4_bottom_up_test_forecasts_*.npz` without retraining, first run the updated notebook's setup, definitions, and data-loading sections for the same store scope and dataset. Then run the following in a new notebook cell, replacing the example path with the actual saved artifact. The checks prevent scoring a forecast against the wrong series or test period. A new row is appended to the current run and assessment files; old rows are not modified.

```python
FORECAST_FILE = Path("results/your_previous_run/m4_bottom_up_test_forecasts.npz")

with np.load(FORECAST_FILE, allow_pickle=False) as artifact:
	series_ids = artifact["series_ids"]
	actual = artifact["actual"]
	forecast = artifact["forecast"]
	selected_lambda = float(artifact["selected_lambda"])

np.testing.assert_array_equal(series_ids, np.asarray(DATA.series_ids, dtype=str))
forecast_start = int(DATA.splits["test_origin"]) + DATA.lookback
np.testing.assert_allclose(
	actual, DATA.values[:, forecast_start:forecast_start + actual.shape[1]],
	rtol=1e-5, atol=1e-4,
)
scores = summarize(actual, forecast, DATA, forecast_start=forecast_start)
row = {"model": "M4 bottom-up (rescored)", "split": "test", "lambda": selected_lambda, **scores}
record_metrics(OUTPUT_DIR, [row], {"store_scope": STORE_SCOPE, "source_forecast_file": str(FORECAST_FILE.resolve())})
print("Run metrics:", OUTPUT_DIR / "metrics.csv")
print("Assessment:", consolidate_metrics(PROJECT_ROOT / "results"))
display(pd.DataFrame([row]))
```

The rescored row records the artifact path and scope, but it does not invent missing historical training settings. For other models, saved per-series forecasts or compatible checkpoints are needed to regenerate their predictions before rescoring.

Run core checks with:

```powershell
python -m unittest discover -s tests -v
```
