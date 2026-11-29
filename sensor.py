"""A simulated array of 8 gas sensors.

Each sensor reacts differently to four properties of a molecule: size,
oil-loving-ness (logP), oxygen count and sulfur count. A sniff averages the
reaction over the molecules in the sample, then adds humidity drift and noise.
"""
import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors

N_SENSORS = 8
_rng = np.random.default_rng(42)
_W = _rng.normal(0, 1, size=(N_SENSORS, 4))
_B = _rng.normal(0, 0.3, size=N_SENSORS)
_HUMIDITY_GAIN = _rng.normal(0, 0.25, size=N_SENSORS)


def _features(smiles):
    mol = Chem.MolFromSmiles(smiles)
    n_o = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "O")
    n_s = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "S")
    return np.array([Descriptors.MolWt(mol) / 100, Crippen.MolLogP(mol), n_o, n_s * 2])


def clean_response(smiles_list):
    feats = np.array([_features(s) for s in smiles_list])
    return np.tanh(feats @ _W.T + _B).mean(axis=0)


def sniff(smiles_list, rng, noise=0.05, humidity=0.5):
    base = clean_response(smiles_list)
    drift = 1 + _HUMIDITY_GAIN * (humidity - 0.5)
    return base * drift + rng.normal(0, noise, size=N_SENSORS)
