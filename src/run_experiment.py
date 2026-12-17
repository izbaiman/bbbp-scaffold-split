"""BBBP: the same model under a random split and under a scaffold split.

One command reproduces every number in the note:

    python src/run_experiment.py

Protocol, fixed before looking at any test number:
  * features: ECFP4 (Morgan, radius 2, 2048 bits) + 10 RDKit descriptors
  * models: L2 logistic regression and a random forest
  * the hyperparameter (C, or max_depth) is chosen on the validation split only
  * the test split is touched once, at the end, for the chosen setting
  * metric: ROC-AUC, because BBBP is 76% positive and accuracy hides that
  * random split: 5 seeds; scaffold split: the deterministic MoleculeNet split,
    plus 5 shuffled scaffold splits so the scaffold number also has error bars
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from rdkit import Chem, RDLogger

from featurize import featurize
from splits import murcko_scaffold, random_split, scaffold_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bbbp_clean.csv"
RESULTS = ROOT / "results"

def _logreg(C):
    """scikit-learn 1.10 renamed LogisticRegression's `C` to `alpha` = 1/C.

    Accepting both keeps this script running on either side of that release
    instead of failing, or spraying FutureWarnings, on someone else's machine.
    """
    from inspect import signature

    if "alpha" in signature(LogisticRegression).parameters:
        clf = LogisticRegression(alpha=1.0 / C, max_iter=5000, class_weight="balanced")
    else:
        clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced")
    return make_pipeline(StandardScaler(with_mean=False), clf)


MODELS = {
    "logreg": (
        _logreg,
        [0.01, 0.1, 1.0, 10.0],
    ),
    "random_forest": (
        lambda d: RandomForestClassifier(
            n_estimators=500,
            max_depth=d,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=0,
        ),
        [8, 16, None],
    ),
}


def fit_and_score(name, X, y, tr, va, te):
    """Pick the hyperparameter on validation, then score once on test."""
    build, grid = MODELS[name]
    scores = []
    for h in grid:
        m = build(h)
        m.fit(X[tr], y[tr])
        scores.append(roc_auc_score(y[va], m.predict_proba(X[va])[:, 1]))
    best = grid[int(np.argmax(scores))]

    m = build(best)
    m.fit(X[np.concatenate([tr, va])], y[np.concatenate([tr, va])])
    p = m.predict_proba(X[te])[:, 1]
    return {
        "hyperparam": str(best),
        "valid_auc": float(max(scores)),
        "test_auc": float(roc_auc_score(y[te], p)),
        "test_prc_auc": float(average_precision_score(y[te], p)),
        "test_pos_rate": float(y[te].mean()),
        "train_pos_rate": float(y[np.concatenate([tr, va])].mean()),
    }, p


def plot(res):
    """One bar chart: the same model, the same data, two ways of splitting it."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["random", "scaffold_shuffled", "scaffold_deterministic"]
    labels = ["random split", "scaffold split\n(5 shuffles)", "scaffold split\n(MoleculeNet)"]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    width = 0.38

    for k, model in enumerate(MODELS):
        means = [res[(res.model == model) & (res.split == s)].test_auc.mean() for s in order]
        errs = [res[(res.model == model) & (res.split == s)].test_auc.std() for s in order]
        errs = [0 if np.isnan(e) else e for e in errs]
        ax.bar(np.arange(3) + k * width, means, width, yerr=errs, capsize=4, label=model)

    ax.set_xticks(np.arange(3) + width / 2)
    ax.set_xticklabels(labels)
    ax.set_ylabel("test ROC-AUC")
    ax.set_ylim(0.5, 1.0)
    ax.axhline(0.5, color="grey", lw=0.8, ls="--")
    ax.set_title("BBBP: random splits flatter the model")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "random_vs_scaffold.png", dpi=200)
    print(f"\nfigure written to {RESULTS / 'random_vs_scaffold.png'}")


def main():
    RDLogger.DisableLog("rdApp.*")
    RESULTS.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    smiles, y = df["smiles"].tolist(), df["label"].to_numpy()

    print(f"{len(df)} molecules, {y.mean():.1%} positive")
    X = featurize(smiles)
    print(f"feature matrix: {X.shape}")

    scaffolds = [murcko_scaffold(s) for s in smiles]
    n_scaffolds = len(set(scaffolds))
    print(f"{n_scaffolds} distinct Bemis-Murcko scaffolds "
          f"({n_scaffolds / len(df):.1%} of the molecules are their own scaffold class)")

    rows = []
    keep = {}  # predictions of the deterministic scaffold split, for the failure analysis

    for model in MODELS:
        for seed in range(5):
            tr, va, te = random_split(len(df), seed=seed)
            r, _ = fit_and_score(model, X, y, tr, va, te)
            rows.append({"model": model, "split": "random", "seed": seed, **r})

        tr, va, te = scaffold_split(smiles)  # deterministic, MoleculeNet-style
        r, p = fit_and_score(model, X, y, tr, va, te)
        rows.append({"model": model, "split": "scaffold_deterministic", "seed": -1, **r})
        keep[model] = (te, p)

        for seed in range(5):
            tr, va, te = scaffold_split(smiles, seed=seed)
            r, _ = fit_and_score(model, X, y, tr, va, te)
            rows.append({"model": model, "split": "scaffold_shuffled", "seed": seed, **r})

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "all_runs.csv", index=False)

    summary = (
        res.groupby(["model", "split"])
        .agg(
            n_runs=("test_auc", "size"),
            test_auc_mean=("test_auc", "mean"),
            test_auc_std=("test_auc", "std"),
            test_prc_auc_mean=("test_prc_auc", "mean"),
            test_pos_rate=("test_pos_rate", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(RESULTS / "summary.csv", index=False)

    print("\n=== test ROC-AUC ===")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    gaps = {}
    for model in MODELS:
        rnd = res[(res.model == model) & (res.split == "random")].test_auc.mean()
        sca = res[(res.model == model) & (res.split == "scaffold_shuffled")].test_auc.mean()
        det = res[(res.model == model) & (res.split == "scaffold_deterministic")].test_auc.iloc[0]
        gaps[model] = {
            "random_mean": rnd,
            "scaffold_shuffled_mean": sca,
            "scaffold_deterministic": det,
            "drop_random_minus_scaffold": rnd - sca,
        }
        print(f"\n{model}: random {rnd:.3f} -> scaffold {sca:.3f} "
              f"(drop {rnd - sca:.3f}); deterministic scaffold split {det:.3f}")

    (RESULTS / "gaps.json").write_text(json.dumps(gaps, indent=2))
    similarity_check(smiles)
    failure_analysis(df, smiles, scaffolds, y, keep)
    plot(res)


def similarity_check(smiles):
    """Why the gap exists: how close is each test molecule to its nearest training one?

    For every test molecule I take the highest Tanimoto similarity to any training
    molecule. Under a random split most test molecules have a close relative in
    training; under a scaffold split they do not. This is the mechanism behind the
    AUC drop, not a separate finding.
    """
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]

    print("\n=== nearest-neighbour Tanimoto similarity, test -> train ===")
    out = {}
    for name, (tr, _, te) in {
        "random (seed 0)": random_split(len(smiles), seed=0),
        "scaffold (deterministic)": scaffold_split(smiles),
    }.items():
        train_fps = [fps[i] for i in tr]
        nearest = [max(DataStructs.BulkTanimotoSimilarity(fps[i], train_fps)) for i in te]
        nearest = np.array(nearest)
        out[name] = {
            "mean": float(nearest.mean()),
            "median": float(np.median(nearest)),
            "frac_above_0.4": float((nearest > 0.4).mean()),
        }
        print(f"{name:26s} mean {nearest.mean():.3f}  median {np.median(nearest):.3f}  "
              f"{(nearest > 0.4).mean():.1%} of test molecules have a train neighbour > 0.4")
    (RESULTS / "similarity.json").write_text(json.dumps(out, indent=2))


def failure_analysis(df, smiles, scaffolds, y, keep):
    """Where the model fails on the scaffold split, at the default 0.5 threshold."""
    model = "random_forest"
    te, p = keep[model]
    out = pd.DataFrame(
        {
            "smiles": [smiles[i] for i in te],
            "name": df["name"].iloc[te].values,
            "scaffold": [scaffolds[i] for i in te],
            "label": y[te],
            "pred_prob": p,
        }
    )
    out["pred"] = (out.pred_prob >= 0.5).astype(int)
    out["error"] = (out.pred != out.label).astype(int)
    out.sort_values("pred_prob").to_csv(RESULTS / "scaffold_test_predictions.csv", index=False)

    print(f"\n=== failure analysis: {model}, deterministic scaffold split "
          f"({len(out)} test molecules) ===")
    print(f"test set is {out.label.mean():.1%} positive, train set is 76% positive")
    print(f"accuracy {1 - out.error.mean():.3f}, "
          f"ROC-AUC {roc_auc_score(out.label, out.pred_prob):.3f}")

    fp = ((out.label == 0) & (out.pred == 1)).sum()
    fn = ((out.label == 1) & (out.pred == 0)).sum()
    print(f"false positives {fp} of {(out.label == 0).sum()} negatives "
          f"({fp / max((out.label == 0).sum(), 1):.1%})")
    print(f"false negatives {fn} of {(out.label == 1).sum()} positives "
          f"({fn / max((out.label == 1).sum(), 1):.1%})")

    print("\nten most confident mistakes:")
    worst = out.assign(confidence=(out.pred_prob - out.label).abs()).nlargest(10, "confidence")
    print(worst[["name", "label", "pred_prob", "smiles"]].to_string(index=False))
    worst.to_csv(RESULTS / "most_confident_errors.csv", index=False)

    grouped = (
        out.groupby("scaffold")
        .agg(n=("label", "size"), errors=("error", "sum"), pos_rate=("label", "mean"))
    )
    multi = grouped[grouped.n >= 3].sort_values(["errors", "n"], ascending=False).head(10)
    print(f"\ntest scaffold classes with 3+ molecules: {len(grouped[grouped.n >= 3])} "
          f"of {len(grouped)}; worst of them:")
    print(multi.to_string() if len(multi) else "  (none)")
    grouped.sort_values(["errors", "n"], ascending=False).to_csv(RESULTS / "test_scaffolds.csv")


if __name__ == "__main__":
    main()
