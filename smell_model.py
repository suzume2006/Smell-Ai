"""Smell model: molecule -> fingerprint of chemical fragments -> smell words.

Run it once to download the dataset and train. After that, import
describe() from other files.
"""
import os
import urllib.request

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

RDLogger.DisableLog("rdApp.*")

DATA_URL = (
    "https://raw.githubusercontent.com/ARY2260/openpom/main/openpom/data/"
    "curated_datasets/curated_GS_LF_merged_4983.csv"
)
DATA_FILE = "smell_data.csv"
MODEL_FILE = "smell_model.joblib"

_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fingerprint(smiles):
    """Count of each chemical fragment around every atom, as a 2048 long vector."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return np.log1p(_gen.GetCountFingerprintAsNumPy(mol).astype(np.float32))


def load_data():
    if not os.path.exists(DATA_FILE):
        print("Downloading dataset...")
        urllib.request.urlretrieve(DATA_URL, DATA_FILE)
    df = pd.read_csv(DATA_FILE)
    words = [c for c in df.columns if c not in ("nonStereoSMILES", "descriptors")]
    X, Y = [], []
    for smi, row in zip(df["nonStereoSMILES"], df[words].values):
        fp = fingerprint(smi)
        if fp is not None:
            X.append(fp)
            Y.append(row)
    return np.array(X), np.array(Y, dtype=int), words


def train():
    X, Y, words = load_data()
    print(f"{len(X)} molecules, {len(words)} smell words")
    X_tr, X_te, Y_tr, Y_te = train_test_split(X, Y, test_size=0.2, random_state=0)
    model = RandomForestClassifier(
        n_estimators=100, n_jobs=2, random_state=0, min_samples_leaf=3, max_depth=30
    )
    model.fit(X_tr, Y_tr)
    probs = np.stack([p[:, 1] if p.shape[1] > 1 else np.zeros(len(X_te))
                      for p in model.predict_proba(X_te)], axis=1)
    aucs = [roc_auc_score(Y_te[:, j], probs[:, j])
            for j in range(Y_te.shape[1]) if 0 < Y_te[:, j].sum() < len(Y_te)]
    print(f"ROC-AUC on molecules it never saw: {np.mean(aucs):.3f} (0.5 is guessing, 1 is perfect)")
    joblib.dump({"model": model, "words": words}, MODEL_FILE, compress=3)
    print(f"Saved {MODEL_FILE}")


_cache = {}


def describe(smiles_list, top_k=5):
    """Average the predictions over a list of molecules, return the top smell words."""
    if "bundle" not in _cache:
        _cache["bundle"] = joblib.load(MODEL_FILE)
    model, words = _cache["bundle"]["model"], _cache["bundle"]["words"]
    fps = [fp for fp in (fingerprint(s) for s in smiles_list) if fp is not None]
    probs = model.predict_proba(np.array(fps))
    mean = np.array([p[:, 1].mean() if p.shape[1] > 1 else 0.0 for p in probs])
    order = np.argsort(mean)[::-1][:top_k]
    return [(words[i], float(mean[i])) for i in order]


if __name__ == "__main__":
    train()
