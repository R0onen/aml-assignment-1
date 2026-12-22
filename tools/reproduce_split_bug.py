"""Explicit later reproduction of the previously discovered split-size bug."""
from pathlib import Path
import json
import sys
from threadpoolctl import threadpool_limits
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aml.data import load_data, split_data, normalise, variant
from aml.debugging import reproduce_split_bug
threadpool_limits(2)
config = json.loads(Path('config.json').read_text())
v = variant(config['student_digits'])
images, labels, tracks = load_data('train')
x = normalise(images).reshape(len(images), -1)
after = json.loads(Path('results/mlp_random_history.json').read_text())
print(json.dumps(reproduce_split_bug(x, labels, tracks, v['s'], v['H'], after), indent=2))
