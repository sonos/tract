import numpy as np

S = 6
scores = np.random.default_rng(0).standard_normal((S, S)).astype(np.float32)
from_col_3 = np.where(np.arange(S) >= 3, scores, -1000.0).astype(np.float32)
np.savez("io.npz", scores=scores, from_col_3=from_col_3)
