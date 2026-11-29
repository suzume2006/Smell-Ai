"""Checks the whole pipeline without opening the browser."""
import json

import joblib
import numpy as np

from sensor import sniff
from smell_model import describe

samples = json.load(open("samples.json"))
nose = joblib.load("nose.joblib")
rng = np.random.default_rng(1)
right = 0
for name, mols in samples.items():
    guess = nose.predict([sniff(mols, rng)])[0]
    words = ", ".join(w for w, _ in describe(samples[guess]))
    right += guess == name
    print(f"{name:15s} -> nose says {guess:15s} | smell model: {words}")
print(f"{right}/{len(samples)} correct")
assert right >= 5
