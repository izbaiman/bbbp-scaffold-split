"""Random and Bemis-Murcko scaffold splits.

The scaffold split is the one that matters here. A random split lets two molecules
that differ by a methyl group land on either side of the train/test line, so the
model can score well by recognising a series it has already seen. The scaffold
split groups molecules by their Bemis-Murcko framework (ring systems plus the
linkers between them, with side chains stripped) and keeps a whole group on one
side, so every test molecule has a core the model has never been trained on.
"""

from collections import defaultdict

import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def murcko_scaffold(smiles: str, include_chirality: bool = False) -> str:
    return MurckoScaffold.MurckoScaffoldSmiles(
        mol=Chem.MolFromSmiles(smiles), includeChirality=include_chirality
    )


def scaffold_groups(smiles_list) -> dict:
    """Map scaffold SMILES -> list of dataset indices."""
    groups = defaultdict(list)
    for i, smi in enumerate(smiles_list):
        groups[murcko_scaffold(smi)].append(i)
    return dict(groups)


def scaffold_split(smiles_list, frac_train=0.8, frac_valid=0.1, seed=None):
    """Deterministic MoleculeNet-style scaffold split.

    With `seed=None` the groups are ordered largest-first, which is the standard
    MoleculeNet recipe and gives one fixed split. With an integer `seed` the
    groups are shuffled first ("balanced" / random-scaffold split), which keeps
    the no-shared-scaffold property but lets me put error bars on the number
    instead of reporting a single split and pretending it has no variance.
    """
    groups = scaffold_groups(smiles_list)
    sets = list(groups.values())

    if seed is None:
        sets.sort(key=lambda idx: (len(idx), idx[0]), reverse=True)
    else:
        rng = np.random.default_rng(seed)
        rng.shuffle(sets)

    n = len(smiles_list)
    n_train, n_valid = frac_train * n, frac_valid * n

    train, valid, test = [], [], []
    for group in sets:
        if len(train) + len(group) <= n_train:
            train += group
        elif len(valid) + len(group) <= n_valid:
            valid += group
        else:
            test += group
    return np.array(train), np.array(valid), np.array(test)


def random_split(n, frac_train=0.8, frac_valid=0.1, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    a, b = int(frac_train * n), int((frac_train + frac_valid) * n)
    return idx[:a], idx[a:b], idx[b:]
