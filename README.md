# Exploring Reinforcement Learning Approaches for Intraday Cash-Futures Basis Trading: Evidence from Italian Fixed-Income Markets

Jacopo Raffaeli · MSc thesis in Mathematical Engineering (Quantitative Finance), Politecnico di Milano · 2025–2026

This thesis was conducted in collaboration with Intesa Sanpaolo. It investigates whether reinforcement learning can identify profitable intraday trading decisions in the basis between the long-term Euro-BTP futures contract (FBTP) and its cheapest-to-deliver (CTD) Italian government bond once transaction costs and order execution are considered. The gross basis is the CTD clean price less the conversion-factor-adjusted futures price.

[Executive summary](deliverables/executive-summary/executive_summary.pdf) · [Thesis presentation](deliverables/slides/slides.pdf)

## Methodology

The study uses one-second limit order books from MTS and Eurex from August 2022 to December 2024. After data integrity checks and discontinuity exclusions, 560 trading days remain. Market observations combine price, liquidity and cross-market indicators, including recent basis changes and the implied repo rate. Feature relevance is assessed with conditional mutual information and an XGBoost classifier for the future 600-second basis change.

Custom Gymnasium environments use PPO agents from Stable-Baselines3 and SB3 Contrib. Trading agents choose short, flat or long exposure every ten minutes and close the position by the end of the session. Separate CTD buy and sell agents choose between immediate and limit execution. In the combined environment, a position change invokes a fixed execution policy for the CTD leg, and the futures leg executes at the prevailing quote at the simulated CTD execution time.

## Principal results

**Basis and feature relevance.** The CTD bid–ask spread was substantially wider than the futures spread and accounted for most immediate portfolio execution costs. Daily ADF and KPSS tests with a constant jointly classified 14.8% of valid sessions as stationary at one-second sampling and 68.7% at 600 seconds. The tests’ behaviour is sensitive to sample size and sampling frequency. Rolling futures spread statistics led the 600-second conditional mutual information ranking. The XGBoost classifier achieved 57.2% test accuracy and 54.0% macro F1 across five seeds. Recent basis changes, implied repo rate transformations and CTD liquidity indicators were prominent in its gain ranking.

**Basis trading and transaction costs.** Trading policies were trained from August 2022 to January 2023 and evaluated from February 2023 to December 2024. Under the mid-price reward, which excludes transaction costs, normalising the market features increased held-out gross P&L from €3,504.68 to €4,851.58 per day (trading runs 001 and 002). For the normalised mid-price policy, the retrospective quoted spread cost averaged €1,123.86 per recorded position change, against €201.67 in gross simulated reward per change.

| Held-out trading metric | Immediate quoted execution | Execution-aware trading |
| --- | ---: | ---: |
| Net P&L per day | −€37.79 | −€509.35 |
| Flat decisions | 99.79% | 58.49% |
| Losing days | 1.90% | 72.26% |

The comparison averages five seeds over 442 held-out sessions for trading run 004 and combined run 002. The execution-aware policy traded more and recorded a larger net loss. Combined run 002 uses an earlier reward convention that sets exits to flat to zero and values reversals from the execution basis using the new position. The current environment follows the position-change adjustment in the executive summary. The table reports the archived run.

**Standalone CTD execution.** Execution run 004 trained on August–October 2022 and tested on November 2022–December 2024. Results are means across five seeds. Improvement is measured against the executable quote at the start of each episode.

| Held-out execution metric | Buy CTD | Sell CTD |
| --- | ---: | ---: |
| Mean price improvement | 0.63 ticks | 0.75 ticks |
| Market executions | 97.00% | 94.88% |
| Inferred limit fills | 1.79% | 1.66% |

Passive fills were inferred from quote crossings. The execution model omits queue priority, partial fills and market impact. Under these assumptions, the predictive information in the market observations and the modest standalone execution improvements did not yield positive net trading results.

## Repository

| Notebook | Local inputs |
| --- | --- |
| [01 · Order-book quality](notebooks/01_preprocessing.ipynb) | Saved futures and CTD preprocessing reports |
| [02 · Gross basis and stationarity](notebooks/02_eda_basis.ipynb) | Processed basis series and saved daily test results |
| [03 · Mutual information](notebooks/03_importance_mi.ipynb) | Saved MI and CMI runs 003–014 |
| [04 · XGBoost feature importance](notebooks/04_importance_xgb.ipynb) | Saved classification run 001 and regression run 003 |
| [05 · RL trading and execution](notebooks/05_rl.ipynb) | Saved trading, standalone execution and combined evaluation records |

[`src/thesis_project/`](src/thesis_project) contains the data pipeline, models, environments and reporting code. [`scripts/`](scripts) contains the data preparation and experiment entry points. [`tests/`](tests) contains the portable checks.

## Setup and use

Use Python 3.11 from the repository root. Create an environment with `python -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell. The following installation was verified on Windows.

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
```

With the local inputs available, register the notebook kernel and open JupyterLab.

```sh
python -m ipykernel install --sys-prefix --name thesis-project --display-name "Python (.venv thesis-project)"
jupyter lab
```

For script options, start with `python scripts/importance_xgb/run_analysis.py --help`. To enable local Git checks, run `nbstripout --install` and `pre-commit install` in the active environment.

## Data and reproducibility

The licensed market data, processed books, saved models and experiment archives are held locally. The portable tests run without them. The output-free notebooks use local inputs under `data/processed/fbtp/` and `results/experiments/fbtp/`. The results above are from the saved thesis runs. Direct dependencies are pinned in `pyproject.toml`, and pip resolves transitive dependencies at installation.

For new XGBoost runs, the default experiment seed does not seed timestamp sampling. Set `sampling_params["random_state"]` explicitly to reproduce a timestamp sample.
