"""Train the nose: sniff every sample 200 times, then fit a random forest."""
import json

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from sensor import sniff

samples = json.load(open("samples.json"))
rng = np.random.default_rng(0)
X, y = [], []
for name, mols in samples.items():
    for _ in range(200):
        X.append(sniff(mols, rng, noise=0.05, humidity=rng.uniform(0.2, 0.8)))
        y.append(name)

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
nose = RandomForestClassifier(n_estimators=200, random_state=0).fit(X_tr, y_tr)
print(f"Nose accuracy on new sniffs: {nose.score(X_te, y_te):.1%}")
nose.fit(X, y)
joblib.dump(nose, "nose.joblib")
print("Saved nose.joblib")
