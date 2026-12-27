# Defensive or Cyclical? Predicting the Weekly Winner in Swiss Equities

Semester project, Advanced Data Analytics, HEC Lausanne, Autumn 2026. Author: Guillaume Vanolli.

This project tests whether EUR/CHF, the VIX and the SNB policy rate help to predict the weeks in which Swiss defensive stocks beat cyclical ones (2010 to October 2026).
Four models are compared and none of them does significantly better than chance. The full study is in [`paper_ada2026_vanolli.pdf`](paper_ada2026_vanolli.pdf).

**Recording:** [watch the video](https://youtu.be/VxQz9sD6VVc)

## 1. Install

You need Python 3.12 and an internet connection. In a terminal:

```bash
git clone https://github.com/GuillaumeVnl/ADA-fear-and-franc.git
cd ADA-fear-and-franc
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name ada-project --display-name "ADA project (.venv)"
```

On Windows, replace the `source` line with `.venv\Scripts\activate`.
On Nuvolos the same commands work in a terminal opened in `/files`.

## 2. Run

Open the notebooks of the `code/` folder in VSCode or JupyterLab and choose the kernel **ADA project (.venv)**.
Run them **in this order**, each time with *Restart* and *Run All*:

| Notebook | What it does | Main output |
|---|---|---|
| `01_get_data` | Downloads the raw data | `data/raw/` |
| `02_data_audit` | Looks for problems in the raw data | Figures `audit_*` |
| `03_build_dataset` | Builds the weekly data set | `data/processed/` |
| `04_explore` | Describes the data before any model | Figures `explore_*` |
| `05_models` | Tunes, trains and tests the four models | Figures `models_*` |
| `06_robustness` | Repeats the analysis with other choices | Figures `robustness_*` |
| `07_figures_tables` | Prepares the tables and lists the figures of the paper | `paper_table_*.tex` |

**Running time:** about 5 minutes in total on my laptop and about 15 minutes on Nuvolos.

**How to check that it worked:**
- `01_get_data` prints `Same data as the original download.`
- `07_figures_tables` prints `True` twice and `Paper figures missing: []`

The MLP can change slightly from one computer to another because of rounding. On Nuvolos its hold-out AUC is 0.509 instead of 0.508. The AUCs of the three other models are the same and so is the conclusion.

All figures and tables are saved in `figures/`. The file `figures/index_figures_tables.csv` says which notebook produces each of them.

## 3. Use it with other choices

The stocks, the dates, the VIX threshold and the random seed are all in `code/config.py`.
Change a value there, then run the notebooks again from `01_get_data`.

## 4. Organisation

```
paper_ada2026_vanolli.pdf   the paper
requirements.txt            the packages and their versions
code/                       7 notebooks and 8 Python modules
data/raw/                   raw data
data/processed/             weekly data set, created by 03_build_dataset
figures/                    figures and tables of the project
```

## 5. Data and licences

| Source | Series | In the repository? | Conditions |
|---|---|---|---|
| Yahoo Finance (package `yfinance`) | Stock prices, VIX, SMI | **No**, downloaded by `01_get_data` | Yahoo's terms of use do not allow me to publish the data |
| European Central Bank, [data portal](https://data.ecb.europa.eu) | EUR/CHF reference rate | Yes | Free reuse if the source is mentioned |
| Swiss National Bank, [data portal](https://data.snb.ch) | SNB policy rate, Libor target range, SARON | Yes | Free use if the source is mentioned, permission needed for commercial use |

Yahoo can correct its past prices. `01_get_data` compares the new download with the one used in the paper (`data/raw/yahoo_fingerprint.csv`) and prints any difference.

## 6. Tools

The code was written with the assistance of Claude (Anthropic). The full declaration is in the appendix of the paper.
