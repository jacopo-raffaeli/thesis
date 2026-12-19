# Exploring Reinforcement Learning Approaches for Intraday Cash-Futures Basis Trading: Evidence from Italian Fixed-Income Markets

MSc thesis in Mathematical Engineering (Quantitative Finance), Politecnico di Milano · Jacopo Raffaeli

This project asks whether an intraday strategy can trade the difference between the cheapest-to-deliver (CTD) Italian government bond and the conversion-factor-adjusted Euro-BTP futures price once bid–ask spreads and execution constraints are included. It uses one-second limit order books from MTS and Eurex, covering August 2022 through December 2024.

The workflow reconstructs and checks the order books, tests the statistical properties of the gross basis, and studies the predictive value of market features with conditional mutual information and XGBoost. It then uses Proximal Policy Optimization (PPO) to evaluate basis trading at mid-prices and quoted prices, train separate CTD buy and sell execution policies, and integrate those execution policies into basis trading.

## Main findings

![Held-out mean daily net P&L was −€37.79 with immediate execution and −€509.35 with execution-aware trading. Non-flat positions accounted for 0.21% and 41.51% of decisions, respectively.](assets/held-out-rl-comparison.png)

*Means across five PPO seeds on the same 442 held-out trading sessions, February 2023–December 2024. Immediate quoted execution uses trading run 004. Execution-aware trading uses combined run 002 with a fixed pair of pretrained CTD execution policies.*

- **Trading.** Mid-price trading averaged €4,851.58 per day on the held-out period before quoted transaction costs (trading run 002). With quotes, immediate execution stayed flat in nearly all decisions. Delegating the CTD leg increased activity and produced a larger net loss.
- **Execution.** On its own held-out period, standalone execution run 004 improved on the initial executable quote by an average of 0.63 ticks for CTD buys and 0.75 ticks for sells. Passive fills were inferred from order-book snapshots.
- **Basis and features.** The joint daily ADF/KPSS tests with an intercept classified 14.8% of valid sessions as stationary at one-second sampling and 68.7% at 600 seconds. The tests are sensitive to sampling frequency. Rolling futures bid–ask spread statistics led the 600-second conditional mutual information ranking. XGBoost classification run 001 achieved 57.2% accuracy and 54.0% macro F1 on its held-out split across five seeds.

## Repository

| Notebook | Local inputs |
| --- | --- |
| [01 · Order-book quality](notebooks/01_preprocessing.ipynb) | Saved futures and CTD preprocessing reports |
| [02 · Gross basis and stationarity](notebooks/02_eda_basis.ipynb) | Processed basis series and saved daily test results |
| [03 · Mutual information](notebooks/03_importance_mi.ipynb) | Saved MI/CMI runs 003–014 |
| [04 · XGBoost feature importance](notebooks/04_importance_xgb.ipynb) | Saved classification 001 and regression 003 artifacts |
| [05 · RL trading and execution](notebooks/05_rl.ipynb) | Saved trading, standalone execution and combined evaluation records |

[`src/thesis_project/`](src/thesis_project) contains the data pipeline, models, environments and reporting code. [`scripts/`](scripts) contains the data preparation and experiment entry points. [`tests/`](tests) contains the portable checks.

## Setup and use

Use Python 3.11 from the repository root. Create an environment with `python -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell.

```sh
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q
```

With the local inputs available, register the notebook kernel and open JupyterLab.

```sh
python -m ipykernel install --sys-prefix --name thesis-project --display-name "Python (.venv thesis-project)"
jupyter lab
```

For script options, start with `python scripts/importance_xgb/run_analysis.py --help`.

## Data and reproducibility

The licensed market data, processed books, saved models and experiment archives are held locally. The portable tests run without them. The output-free notebooks read their local inputs under `data/processed/fbtp/` and `results/experiments/fbtp/`. The README reports aggregates from the saved thesis results.

For new XGBoost runs, the default experiment seed does not seed timestamp sampling. Reproducing a timestamp sample requires an explicit `sampling_params["random_state"]`. The saved predictions and reported metrics are unaffected.

[MIT license](LICENSE).
