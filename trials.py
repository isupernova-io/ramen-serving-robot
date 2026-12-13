"""Step 1: let the robot gain experience in the physics engine.

The robot drives the shop's aisles in straight runs, turning in place between them (4 directions, no diagonals).
Each trial: turn (0, 90 or 180 degrees), then drive a straight run of some length with 0 to 4 bowls on the tray.
Physics gives back how many seconds it took.
"""
import math
import os
import sys
from multiprocessing import Pool

import numpy as np

import motion
import shop

COLS = ['length', 'turn', 'bowls', 'seconds']
TURNS = [0, 90, 180]


def run(seed_count):
    seed, count = seed_count
    rng = np.random.default_rng(seed)
    sim = motion.Sim()
    rows = []
    for _ in range(count):
        L = float(rng.uniform(0.4, 12.8))
        turn = int(rng.choice(TURNS))
        bowls = int(rng.integers(0, 5))
        start = (-6.8, float(rng.uniform(-2.5, 2.5)))
        heading = 0.0                                   # drive along +x
        sim.place(start, heading - math.radians(turn))  # facing away by the turn angle
        sim.show_bowls(bowls)
        t, _ = sim.go([start, (start[0] + L, start[1])], shop.SPEED, shop.ACCEL, bowls)
        rows.append([L, turn, bowls, t])
    return rows


def collect(n=1200, workers=6, out='data/trials.csv'):
    """Run n physics trials on several CPU cores and save them. Returns the rows as an array."""
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with Pool(workers) as p:
        parts = p.map(run, [(s, n // workers) for s in range(workers)])
    data = np.array([r for part in parts for r in part])
    np.savetxt(out, data, delimiter=',', header=','.join(COLS), comments='', fmt='%.5f')
    print(f'{len(data)} trials saved')
    return data


if __name__ == '__main__':
    collect(int(sys.argv[1]) if len(sys.argv) > 1 else 1200)
