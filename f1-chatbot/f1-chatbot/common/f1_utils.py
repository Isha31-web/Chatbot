import os
import numpy as np
import hashlib
from typing import List, Tuple

# --------- Secure aggregation (toy) ----------
def _rng_for_pair(round_id: int, a: str, b: str, base_seed: int = 0) -> np.random.Generator:
    h = hashlib.sha256(f"mask-{round_id}-{a}-{b}-{base_seed}".encode()).digest()
    seed = int.from_bytes(h[:8], "little")
    return np.random.default_rng(seed)

def generate_zero_sum_mask(client_id: str, all_client_ids: List[str], shapes: List[Tuple], round_id: int, base_seed: int = 0):
    ids = sorted(all_client_ids)
    assert client_id in ids, f"{client_id} not in list"
    idx = ids.index(client_id)

    masks = [np.zeros(s, dtype=np.float32) for s in shapes]
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            rng = _rng_for_pair(round_id, ids[i], ids[j], base_seed)
            pair_masks = [rng.standard_normal(size=s).astype(np.float32) for s in shapes]
            if idx == i:
                masks = [m + pm for m, pm in zip(masks, pair_masks)]
            elif idx == j:
                masks = [m - pm for m, pm in zip(masks, pair_masks)]
    return masks

# --------- Update I/O ----------
def save_update_npz(path: str, arrays: List[np.ndarray]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {f"w{i}": a.astype(np.float32) for i, a in enumerate(arrays)}
    np.savez_compressed(path, **payload)

def load_update_npz(path: str) -> List[np.ndarray]:
    data = np.load(path, allow_pickle=True)
    out = []
    i = 0
    while True:
        k = f"w{i}"
        if k in data:
            out.append(data[k])
            i += 1
        else:
            break
    return out
