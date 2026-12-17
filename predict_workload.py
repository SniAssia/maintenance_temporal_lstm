"""Inference adapter for the released multiclass MLP-LSTM soft-routing model.

Run from the extracted project after placing this file next to train_temporal.py.
Only trusted local checkpoints/joblib files should be loaded.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import joblib
from sap import string, ident
from dataset import annotate, eligible
from train_native import read_cache
from expert_features import structured, channels, CAT
from temporal_features import weekly_history, NAMES
from temporal_models import TemporalModel, hours
from text_encoder import TextEncoder
from train_temporal import probabilities

TEXT_FIELDS = ["division", "ot", "operation", "description", "ot_description",
               "location", "center", "priority", "order_type", "control_key",
               "work_type", "ot_type", "main_center"]
INPUT_FIELDS = TEXT_FIELDS + ["team_size", "query_day"]

def read_operations(path):
    q = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(INPUT_FIELDS) - set(q)
    if missing:
        raise ValueError(f"Missing operation columns: {sorted(missing)}")
    if q.empty:
        raise ValueError("No operations to predict")
    q = q[INPUT_FIELDS].copy()
    for col in TEXT_FIELDS:
        q[col] = (string if col in ("description", "ot_description") else ident)(q[col])
    q["operation"] = q.operation.str.zfill(4)
    q["team_size"] = pd.to_numeric(q.team_size, errors="coerce")
    q["query_day"] = pd.to_datetime(q.query_day, format="%Y-%m-%d", errors="coerce").dt.normalize()
    if (q[["division", "ot"]].eq("").any().any() or q.operation.eq("0000").any()
        or q.query_day.isna().any() or not np.isfinite(q.team_size).all()
        or not q.team_size.gt(0).all()):
        raise ValueError("Require division/OT/operation IDs, ISO query_day and positive team_size")
    q["group"] = q.division + "|" + q.ot
    q["row_id"] = q.group + "|" + q.operation
    if q.row_id.duplicated().any() or q.groupby("group").query_day.nunique().gt(1).any():
        raise ValueError("Duplicate operations or inconsistent query_day within an OT")
    return q

def get_history(path, manifest=None):
    if not str(path).endswith((".csv", ".csv.gz")):
        raise ValueError("History must be a consolidated CSV or CSV.GZ (not pickle)")
    h, _ = eligible(annotate(read_cache(path)))
    if manifest is not None:
        m = pd.read_csv(manifest, dtype=str)
        if m.row_id.duplicated().any():
            raise ValueError("Duplicate manifest IDs")
        ids = set(m.loc[m.split.eq("train"), "row_id"])
        if not ids or not ids.issubset(set(h.row_id)):
            raise ValueError("History does not contain all manifest training IDs")
        h = h.loc[h.row_id.isin(ids)]
    if h.empty or h.row_id.duplicated().any():
        raise ValueError("History must contain unique eligible operations")
    return h

def history_tensor(q, history, cfg, bounds):
    if set(q.group).intersection(history.group):
        raise ValueError("Prediction OTs overlap historical OTs; provide disjoint new OTs/history")
    fields = ["division", "center", "group", "query_day", "group_finish",
              "team_size", "actual_work_h", "split"]
    h = history.assign(split="train")[fields]
    # Dummy labels never enter weekly_history source: target rows are split=test.
    target = q.assign(split="test", group_finish=q.query_day, actual_work_h=0.)[fields]
    together = pd.concat([h, target], ignore_index=True)
    return weekly_history(together, cfg["weeks"], bounds, mode="train_only")[-len(q):]

def load_checkpoint(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = TemporalModel(**ck["config"], task=ck["task"])
    if ck["task"] == "classifier" and ck.get("classifier_loss") != "multiclass":
        raise ValueError("Adapter supports the released multiclass gate only")
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    return model, ck

def predict(q, history, folder, batch=256, threads=4):
    torch.set_num_threads(threads)
    gate, ck = load_checkpoint(folder / "lstm_classifier.pt")
    cfg, bounds = ck["config"], ck["bounds"]
    if cfg["mode"] != "lstm":
        raise ValueError("Expected LSTM checkpoints")
    prep = joblib.load(folder / "preprocessing.joblib")
    hs = joblib.load(folder / "history_scaler.joblib")
    hist = history_tensor(q, history, cfg, bounds)
    observed = hist[:, :, [len(NAMES)-1, 2*len(NAMES)-1]].sum(axis=1).astype(int)
    h = hs.transform(hist)
    c, n = prep.transform(*structured(q, True))
    sem = []
    # Reuse a single frozen MiniLM instance across the three channels.
    model = None
    for key, text in channels(q, "separate").items():
        enc = TextEncoder.restore(folder / f"encoder_{key}.joblib")
        enc.threads = threads
        if enc.kind == "minilm":
            if model is None:
                enc._load_model()
                model = enc._model
            else:
                enc._model = model
        sem.append(enc.transform(text))
    inputs = [torch.from_numpy(v) for v in [c, n, h, *sem]]
    experts = []
    for k, name in enumerate(("short", "medium", "long")):
        net, info = load_checkpoint(folder / f"lstm_{name}.pt")
        if info["config"] != cfg or list(info["bounds"]) != list(bounds) or info["category"] != k:
            raise ValueError(f"Incompatible checkpoint: {name}")
        experts.append(net)
    prob, heads = [], []
    with torch.inference_mode():
        for start in range(0, len(q), batch):
            xs = [v[start:start+batch] for v in inputs]
            prob.append(probabilities(gate(*xs).numpy(), np.asarray(ck["prior"]), np.asarray(ck["sampled"])))
            heads.append(np.column_stack([hours(m(*xs), k, bounds).numpy() for k,m in enumerate(experts)]))
    p, e = np.concatenate(prob), np.concatenate(heads)
    result = q[["row_id", "division", "ot", "operation", "query_day"]].copy()
    result["query_day"] = result.query_day.dt.strftime("%Y-%m-%d")
    result["predicted_work_h"] = (p*e).sum(axis=1)
    if not np.isfinite(result.predicted_work_h).all():
        raise ValueError("Nonfinite workload prediction")
    result["predicted_class"] = np.asarray(["short", "medium", "long"])[p.argmax(1)]
    for k,name in enumerate(("short", "medium", "long")):
        result[name+"_probability"] = p[:, k]
        result[name+"_expert_h"] = e[:, k]
    result["observed_center_weeks"] = observed[:, 0]
    result["observed_division_weeks"] = observed[:, 1]
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--operations", type=Path, required=True)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--history-manifest", type=Path, help="Restrict history to released retrospective training IDs")
    p.add_argument("--model-dir", type=Path, default=Path("results_stable_lstm_final"))
    p.add_argument("--output", type=Path, default=Path("predictions.csv"))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=256)
    a = p.parse_args()
    if min(a.threads, a.batch_size) < 1:
        p.error("threads and batch size must be positive")
    result = predict(read_operations(a.operations), get_history(a.history, a.history_manifest),
                     a.model_dir, a.batch_size, a.threads)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.output.suffix.lower() == ".json":
        result.to_json(a.output, orient="records", indent=2, force_ascii=False)
    else:
        result.to_csv(a.output, index=False)
    print(f"Predicted {len(result)} operations -> {a.output}")

if __name__ == "__main__":
    main()
