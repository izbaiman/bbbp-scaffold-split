"""Molecular features: ECFP4 Morgan fingerprints, optionally with RDKit descriptors."""

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import rdFingerprintGenerator

# radius 2 == ECFP4 diameter; 2048 bits is the usual default for this size of dataset
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

DESCRIPTORS = [
    ("MolWt", Descriptors.MolWt),
    ("MolLogP", Descriptors.MolLogP),
    ("TPSA", Descriptors.TPSA),
    ("NumHDonors", Descriptors.NumHDonors),
    ("NumHAcceptors", Descriptors.NumHAcceptors),
    ("NumRotatableBonds", Descriptors.NumRotatableBonds),
    ("RingCount", Descriptors.RingCount),
    ("FractionCSP3", Descriptors.FractionCSP3),
    ("HeavyAtomCount", Descriptors.HeavyAtomCount),
    ("NumAromaticRings", Descriptors.NumAromaticRings),
]


def fingerprints(smiles_list) -> np.ndarray:
    rows = [_MORGAN.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles_list]
    return np.asarray(rows, dtype=np.float32)


def descriptors(smiles_list) -> np.ndarray:
    rows = []
    for s in smiles_list:
        mol = Chem.MolFromSmiles(s)
        rows.append([fn(mol) for _, fn in DESCRIPTORS])
    return np.asarray(rows, dtype=np.float32)


def featurize(smiles_list, use_descriptors: bool = True) -> np.ndarray:
    fp = fingerprints(smiles_list)
    if not use_descriptors:
        return fp
    return np.hstack([fp, descriptors(smiles_list)])
