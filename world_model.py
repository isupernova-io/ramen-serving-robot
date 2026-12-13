"""Step 2: a small world model learns from the physics trials.

Given one straight run (length, turn before it, bowls on the tray) it predicts how many seconds it takes.
Physics is exact but slow; this is fast enough to plan thousands of lunches.
"""
import pickle

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATS = ['length', 'turn', 'bowls']


def load():
    d = np.genfromtxt('data/trials.csv', delimiter=',', names=True)
    return np.c_[[d[f] for f in FEATS]].T, d['seconds']


def fit():
    X, t = load()
    Xtr, Xte, ttr, tte = train_test_split(X, t, test_size=0.2, random_state=0)
    m = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 32), max_iter=3000, random_state=0,
                                                     early_stopping=True, n_iter_no_change=50))
    m.fit(Xtr, ttr)
    p = m.predict(Xte)
    print(f'seconds: mean error {np.mean(np.abs(p - tte)):.3f} on {len(tte)} unseen runs (typical run {np.mean(tte):.1f} s)')
    with open('data/world_model.pkl', 'wb') as f:
        pickle.dump(m, f)
    return m, {'X': Xte, 'seconds': tte, 'pred_seconds': p}


class WorldModel:
    def __init__(self):
        with open('data/world_model.pkl', 'rb') as f:
            self.m = pickle.load(f)

    def predict(self, X):
        return self.m.predict(np.atleast_2d(X))


if __name__ == '__main__':
    fit()
