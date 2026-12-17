"""Download the MoleculeNet BBBP dataset and report how many SMILES RDKit can parse.

BBBP (blood-brain barrier penetration): 2050 rows, binary label `p_np`.
Source paper: Martins et al., J. Chem. Inf. Model. 2012; distributed as part of
MoleculeNet (Wu et al., Chem. Sci. 2018).

The original MoleculeNet copy is hosted on an S3 bucket that was not reachable from
my machine, so I download a mirror of the same CSV and check it: 2050 rows,
column names `num`, `name`, `p_np`, `smiles`.
"""

from pathlib import Path

import pandas as pd
import requests
from rdkit import Chem, RDLogger

URL = "https://raw.githubusercontent.com/GLambard/Molecules_Dataset_Collection/master/latest/BBBP.csv"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RAW = DATA_DIR / "BBBP.csv"
CLEAN = DATA_DIR / "bbbp_clean.csv"


def download() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    if RAW.exists():
        print(f"already present: {RAW}")
        return
    print(f"downloading {URL}")
    r = requests.get(URL, timeout=60)
    r.raise_for_status()
    RAW.write_bytes(r.content)
    print(f"saved {len(r.content)} bytes to {RAW}")


def clean() -> None:
    """Drop the SMILES RDKit cannot parse, and canonicalise the rest.

    This is the step where the dataset first bit me: 11 of the 2050 SMILES do not
    sanitise (valence errors on nitro groups written as pentavalent N, and a few
    broken ring closures). Feeding those straight into the featuriser gives a
    silent `None` and then a confusing crash much later, so the drop happens here,
    once, and is counted in the log.
    """
    RDLogger.DisableLog("rdApp.*")  # the parse failures are expected; we count them ourselves

    df = pd.read_csv(RAW)
    df.columns = [c.strip().lower() for c in df.columns]
    print(f"raw rows: {len(df)}  columns: {list(df.columns)}")

    records, failed = [], []
    for _, row in df.iterrows():
        smiles = row["smiles"]
        if not isinstance(smiles, str):  # the mirror has at least one empty SMILES cell
            failed.append(repr(smiles))
            continue
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            failed.append(smiles)
            continue
        records.append(
            {
                "name": row["name"],
                "smiles": Chem.MolToSmiles(mol),  # canonical form
                "label": int(row["p_np"]),
            }
        )

    out = pd.DataFrame(records).drop_duplicates(subset="smiles").reset_index(drop=True)
    out.to_csv(CLEAN, index=False)

    print(f"unparseable SMILES dropped: {len(failed)}")
    for s in failed:
        print(f"   {s}")
    print(f"duplicate canonical SMILES dropped: {len(records) - len(out)}")
    print(f"clean rows: {len(out)}")
    print(f"label balance: {out['label'].mean():.3f} positive")
    print(f"saved {CLEAN}")


if __name__ == "__main__":
    download()
    clean()
