import numpy as np

S = 6
scores = np.random.default_rng(0).standard_normal((1, S, S)).astype(np.float32)
pos = np.arange(S)
row, col = pos[None, :, None], pos[None, None, :]
causal = scores + np.where(col <= row, 0.0, -1000.0).astype(np.float32)
from_col_3 = scores + np.where(col >= 3, 0.0, -1000.0).astype(np.float32)
np.savez("io.npz", scores=scores, causal=causal, from_col_3=from_col_3)
