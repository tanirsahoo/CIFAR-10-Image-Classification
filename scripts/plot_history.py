import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json

from src.plotting import plot_curves

with open("experiments/mlp_baseline.json") as f:
    history = json.load(f)

plot_curves(history, "MLP baseline (SGD, lr=0.05)", "experiments/mlp_baseline_curves.png")