# BBBP: scaffold split vs random split

A small, reproducible experiment on the MoleculeNet BBBP task: train the same
model two ways and report both numbers.

The write-up is in **[NOTE.md](NOTE.md)**. This file is just how to run it.

## Run it

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python src\download_data.py
.venv\Scripts\python src\run_experiment.py
```

On Linux or macOS use `.venv/bin/` instead of `.venv\Scripts\`. The whole thing
takes about two minutes on a laptop CPU; there is no GPU step.

## Layout

| path | what it is |
|---|---|
| `src/download_data.py` | downloads BBBP, drops unparseable and duplicate SMILES, canonicalises |
| `src/splits.py` | random split and Bemis-Murcko scaffold split |
| `src/featurize.py` | ECFP4 fingerprints + 10 RDKit descriptors |
| `src/run_experiment.py` | trains, evaluates, writes everything under `results/` |
| `results/run_log.txt` | the full console output of the run the note reports |
| `results/summary.csv` | test ROC-AUC per model per split |
| `results/all_runs.csv` | every individual run, including the chosen hyperparameter |
| `results/similarity.json` | test-to-train nearest-neighbour Tanimoto similarity |
| `results/scaffold_test_predictions.csv` | per-molecule predictions on the scaffold test set |
| `results/most_confident_errors.csv` | the ten most confident mistakes |
| `results/random_vs_scaffold.png` | the bar chart in the note |

## Data

BBBP, from MoleculeNet (Wu et al., *Chem. Sci.* 2018); original labels from
Martins et al., *J. Chem. Inf. Model.* 2012. The MoleculeNet S3 copy was not
reachable from my network, so `download_data.py` pulls a mirror of the same CSV
from the `Molecules_Dataset_Collection` repository and checks it: 2050 rows, with
columns `num`, `name`, `p_np`, `smiles`. After cleaning, 1975 molecules remain.

## Protocol

Fixed before any test number was looked at:

- 80/10/10 train/validation/test
- hyperparameter (logistic regression `C`, random forest `max_depth`) chosen on
  validation only; the model is then refit on train+validation and scored once on test
- ROC-AUC as the headline metric; average precision reported alongside
- random split: 5 seeds. Scaffold split: the deterministic MoleculeNet split, plus
  5 shuffled scaffold splits so that number has error bars too

## Environment

Python 3.13, RDKit 2026.09.3, scikit-learn 1.10, pandas 3.1, matplotlib.
`run_experiment.py` works with either scikit-learn's old `C` or new `alpha`
argument to `LogisticRegression`.
