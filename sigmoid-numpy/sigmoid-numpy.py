import numpy as np

def sigmoid(x: list | float) -> np.ndarray | float:
    arr = np.asarray(x, dtype=float)
    res = 1.0 / (1.0 + np.exp(-arr))
    if np.isscalar(x):
        return float(res)
    return res