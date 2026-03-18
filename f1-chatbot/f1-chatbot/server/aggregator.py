import os, argparse, yaml, glob
import numpy as np
import tensorflow as tf
from common.fl_utils import load_update_npz

def main(round_id: int, cfg_path: str):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    global_model_in = cfg["global_model_in"]
    models_out_dir = cfg["models_out_dir"]
    updates_dir = cfg["updates_dir"]

    assert os.path.exists(global_model_in), f"Missing global model: {global_model_in}"

    # --- load client updates ---
    round_dir = os.path.join(updates_dir, f"round_{round_id:03d}")
    files = sorted(glob.glob(os.path.join(round_dir, "*.npz")))
    if not files:
        raise RuntimeError(f"No updates found in {round_dir}")

    # current global
    model = tf.keras.models.load_model(global_model_in, compile=False)
    global_weights = [w for w in model.get_weights()]

    agg_sum = None
    total_examples = 0

    for fpath in files:
        arrs = load_update_npz(fpath)
        if agg_sum is None:
            agg_sum = [np.array(a, dtype=np.float32) for a in arrs]
        else:
            for i in range(len(agg_sum)):
                agg_sum[i] += arrs[i]

        # read n_i from sidecar
        meta_path = fpath.replace(".npz", ".meta.txt")
        n_i = 1
        if os.path.exists(meta_path):
            try:
                n_i = int(open(meta_path, "r", encoding="utf-8").read().strip())
            except Exception:
                n_i = 1
        total_examples += n_i

    if total_examples <= 0:
        total_examples = len(files)

    avg_deltas = [s / float(total_examples) for s in agg_sum]
    new_weights = [w + d for w, d in zip(global_weights, avg_deltas)]
    model.set_weights(new_weights)

    os.makedirs(models_out_dir, exist_ok=True)
    out_model_path = os.path.join(models_out_dir, f"global_round_{round_id:03d}.h5")
    model.save(out_model_path)
    model.save(global_model_in)  # update shared global for next round
    print(f"Aggregated round {round_id}: wrote {out_model_path} and updated {global_model_in}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--round_id", type=int, required=True)
    ap.add_argument("--config", type=str, default="aggregator_config.yaml")
    args = ap.parse_args()
    main(args.round_id, args.config)
