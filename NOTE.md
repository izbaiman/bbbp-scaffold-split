# Scaffold split vs random split on MoleculeNet BBBP

Izba Iman, December 2026
Code: `src/`, raw output: `results/run_log.txt`. Reproduce with two commands (see README).

## What I did

BBBP (blood-brain barrier penetration), a MoleculeNet binary classification task.
Features: ECFP4 Morgan fingerprints (radius 2, 2048 bits) plus 10 RDKit descriptors
(MolWt, logP, TPSA, H-bond donors and acceptors, rotatable bonds, rings, Fsp3,
heavy atoms, aromatic rings). Models: L2 logistic regression and a random forest,
both with balanced class weights. The hyperparameter is chosen on a validation
split; the test split is scored once, at the end. Metric is ROC-AUC, because the
dataset is 76% positive and accuracy hides that.

Data cleaning: 2050 rows → 11 rows have no usable SMILES → 2039 parse → 64 are
duplicates once canonicalised → **1975 molecules kept, 76.0% positive**. Those
1975 molecules contain 1025 distinct Bemis-Murcko scaffolds, and 51.9% of
molecules are the only member of their scaffold class.

## Result

Test ROC-AUC, 80/10/10 splits. "5 shuffles" means the scaffold groups are shuffled
before being assigned, so the scaffold number also has error bars; "MoleculeNet" is
the standard deterministic largest-group-first split.

| model | random split (5 seeds) | scaffold, 5 shuffles | scaffold, MoleculeNet |
|---|---|---|---|
| logistic regression | **0.892 ± 0.020** | 0.813 ± 0.057 | 0.708 |
| random forest | **0.922 ± 0.014** | 0.876 ± 0.040 | 0.728 |

The same model and the same data lose 0.05–0.19 AUC purely from how the split is
drawn. The random-split number is the one I would have reported if I had not
looked further, and it is the one I would not trust.

I also measured why. For each test molecule I took its highest Tanimoto similarity
to any training molecule:

| split | mean nearest-neighbour similarity | test molecules with a train neighbour > 0.4 |
|---|---|---|
| random | 0.592 | 83.3% |
| scaffold | 0.428 | 48.0% |

Under a random split most test molecules have a close analogue in training, so the
model can recognise a series rather than generalise. Under the scaffold split the
198 test molecules each have a scaffold that appears nowhere else in the dataset.

## One thing that went wrong, and how I fixed it

My first run crashed inside RDKit with `TypeError: No registered converter was able
to produce a C++ rvalue ... from this Python object of type float`. The cause was
that 11 of the 2050 rows have an empty SMILES cell, which pandas reads as `NaN`, a
float. These are the 11 BBBP entries that are known not to sanitise. I had assumed
a published benchmark would be clean and had passed the column straight to
`Chem.MolFromSmiles`.

I fixed it by making cleaning an explicit, counted step in `src/download_data.py`:
reject anything that is not a string, reject anything `MolFromSmiles` returns
`None` for, canonicalise the rest, then drop duplicate canonical SMILES. Printing
the counts is the part that mattered — that is how I found the 64 duplicates,
which would have leaked the same molecule into both sides of a random split.

A second thing surprised me rather than broke: on the deterministic scaffold split
the test set is 51.5% positive while training is 76% positive. At a 0.5 threshold
the random forest gets 65.6% of the negatives wrong (63 of 96) but only 14.7% of
the positives (15 of 102) — accuracy 0.606. The model has learned the training
prior. ROC-AUC of 0.728 is the honest summary; any accuracy figure here is not.
Its most confident mistakes are chemically coherent: four of the top five are
β-lactam antibiotics (piperacillin, ceftriaxone, cefoperazone, ceftazidime),
large polar acids that the model calls non-penetrant and BBBP labels as penetrant.

## What I would do next

Report both splits always, and the nearest-neighbour similarity alongside, so the
difficulty of a test set is visible. Calibrate the threshold on validation instead
of using 0.5. Then run the same protocol with a message-passing GNN and a
pretrained molecular model, to see whether the scaffold gap narrows or only the
random-split number improves.
