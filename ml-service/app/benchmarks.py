from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from app.graph_engine import (
    BENCHMARK_CACHE,
    DEVICE,
    FEATURES,
    HIST_DATA,
    MODEL_PATH,
    GraphRuntime,
    normalized_adjacency,
)
from app.models import GAT, GCN, GraphSAGE, MLPBaseline


def _mean_row_normalized_adj(ids: list[str], edges: list[dict[str, str]]) -> np.ndarray:
    """Row-normalized adjacency A_mean = D^-1 A (without self-loop) for GraphSAGE."""
    n = len(ids)
    idx = {str(v): i for i, v in enumerate(ids)}
    a = np.zeros((n, n), dtype=np.float32)
    for e in edges:
        s, t = str(e["source_id"]), str(e["target_id"])
        if s in idx and t in idx and s != t:
            i, j = idx[s], idx[t]
            a[i, j] = 1.0
            a[j, i] = 1.0
    deg = a.sum(axis=1, keepdims=True)
    return np.divide(a, np.maximum(deg, 1.0), dtype=np.float32)


def _binary_adj_with_self_loops(ids: list[str], edges: list[dict[str, str]]) -> np.ndarray:
    n = len(ids)
    idx = {str(v): i for i, v in enumerate(ids)}
    a = np.eye(n, dtype=np.float32)
    for e in edges:
        s, t = str(e["source_id"]), str(e["target_id"])
        if s in idx and t in idx and s != t:
            i, j = idx[s], idx[t]
            a[i, j] = 1.0
            a[j, i] = 1.0
    return a


def _compute_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_names: list[str],
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    latency_ms: float,
    params: int,
    name: str,
    family: str,
    uses_graph: bool,
    notes: str,
) -> dict[str, Any]:
    pred_idx = np.argmax(probs, axis=1)
    train_acc = float(accuracy_score(y_true[train_mask], pred_idx[train_mask]))
    val_acc = float(accuracy_score(y_true[val_mask], pred_idx[val_mask]))
    val_macro_f1 = float(f1_score(y_true[val_mask], pred_idx[val_mask], average="macro"))
    val_weighted_f1 = float(f1_score(y_true[val_mask], pred_idx[val_mask], average="weighted"))
    val_roc_auc = float(roc_auc_score(y_true[val_mask], probs[val_mask], multi_class="ovr"))
    cm = confusion_matrix(y_true[val_mask], pred_idx[val_mask], labels=list(range(len(class_names)))).tolist()
    return {
        "model": name,
        "family": family,
        "uses_graph": uses_graph,
        "parameters": int(params),
        "train_accuracy": round(train_acc, 4),
        "val_accuracy": round(val_acc, 4),
        "val_macro_f1": round(val_macro_f1, 4),
        "val_weighted_f1": round(val_weighted_f1, 4),
        "val_roc_auc_ovr": round(val_roc_auc, 4),
        "val_confusion_matrix": cm,
        "inference_latency_ms": round(latency_ms, 3),
        "notes": notes,
    }


def _train_torch_model(
    model: nn.Module,
    x_t: torch.Tensor,
    adj_t: torch.Tensor | None,
    y_t: torch.Tensor,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    epochs: int = 180,
    lr: float = 0.01,
    weight_decay: float = 5e-4,
) -> tuple[nn.Module, int]:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    train_idx = torch.tensor(np.where(train_mask)[0], dtype=torch.long, device=DEVICE)
    val_idx = torch.tensor(np.where(val_mask)[0], dtype=torch.long, device=DEVICE)

    best_state = None
    best_val_loss = float("inf")
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model.forward_logits(x_t, adj_t)
        loss = criterion(logits[train_idx], y_t[train_idx])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model.forward_logits(x_t, adj_t)
            val_loss = float(criterion(val_logits[val_idx], y_t[val_idx]).item())
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_epoch


def run_benchmarks(runtime: GraphRuntime, force: bool = False) -> dict[str, Any]:
    if runtime.base_df is None or runtime.base_x is None or runtime.model is None:
        raise RuntimeError("Runtime model and base dataset must be loaded before benchmarking")

    class_names = runtime.class_names
    if not force and BENCHMARK_CACHE.exists():
        try:
            cached = json.loads(BENCHMARK_CACHE.read_text(encoding="utf-8"))
            if (
                cached.get("evaluated") is True
                and cached.get("dataset", {}).get("classes") == class_names
                and cached.get("dataset", {}).get("total_nodes") == len(runtime.base_ids)
                and runtime.has_ground_truth_labels
            ):
                return cached
        except Exception:
            pass

    if not runtime.has_ground_truth_labels:
        train_nodes = None
        val_nodes = None
        if HIST_DATA.exists():
            hist = pd.read_csv(HIST_DATA)
            split_map = dict(zip(hist["user_id"].astype(str), hist["data_split"].astype(str)))
            splits = np.array([split_map.get(uid, "training") for uid in runtime.base_ids])
            train_nodes = int((splits == "training").sum())
            val_nodes = int((splits == "validation").sum())

        ckpt = runtime.checkpoint or {}
        return {
            "evaluated": False,
            "status": "pending_ground_truth_labels",
            "message": (
                f"The active checkpoint ({MODEL_PATH.name}) is loaded with classes {class_names}, "
                f"but its independent comparative benchmark suite has not yet been established because "
                f"ml-service/data/base_students.csv does not contain ground-truth '{runtime.target_column}' labels."
            ),
            "dataset": {
                "total_nodes": len(runtime.base_ids),
                "total_edges": len(runtime.base_edges),
                "train_nodes": train_nodes,
                "val_nodes": val_nodes,
                "classes": class_names,
                "class_to_index": runtime.class_to_index,
                "target_column": runtime.target_column,
                "ground_truth_available": False,
            },
            "checkpoint_metrics": {
                "checkpoint": MODEL_PATH.name,
                "best_epoch": ckpt.get("best_epoch"),
                "best_validation_loss": ckpt.get("best_validation_loss"),
                "validation_accuracy": ckpt.get("validation_accuracy"),
                "macro_f1": ckpt.get("macro_f1"),
                "random_seed": ckpt.get("random_seed"),
                "dropout": ckpt.get("dropout"),
                "adjacency_matrix_shape": list(ckpt["adjacency_matrix_shape"])
                if ckpt.get("adjacency_matrix_shape") is not None
                else None,
                "parameters": sum(p.numel() for p in runtime.model.parameters()),
            },
            "models": [],
        }

    label_to_idx = {c: i for i, c in enumerate(class_names)}
    y_true = np.array([label_to_idx[lbl] for lbl in runtime.base_labels], dtype=np.int64)

    seed = int((runtime.checkpoint or {}).get("random_seed") or 42)
    train_idx, val_idx = train_test_split(
        np.arange(len(y_true)),
        test_size=0.2,
        random_state=seed,
        stratify=y_true,
    )
    train_mask = np.zeros(len(y_true), dtype=bool)
    val_mask = np.zeros(len(y_true), dtype=bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True

    ids = runtime.base_ids
    x_ckpt = runtime.base_x
    adj_norm = normalized_adjacency(ids, runtime.base_edges)
    adj_eye = normalized_adjacency(ids, [])
    adj_mean = _mean_row_normalized_adj(ids, runtime.base_edges)
    adj_bin = _binary_adj_with_self_loops(ids, runtime.base_edges)

    x_t = torch.tensor(x_ckpt, device=DEVICE)
    adj_norm_t = torch.tensor(adj_norm, device=DEVICE)
    adj_eye_t = torch.tensor(adj_eye, device=DEVICE)
    adj_mean_t = torch.tensor(adj_mean, device=DEVICE)
    adj_bin_t = torch.tensor(adj_bin, device=DEVICE)
    y_t = torch.tensor(y_true, dtype=torch.long, device=DEVICE)

    results: list[dict[str, Any]] = []

    # 1. Saved 2-layer GCN checkpoint (with full graph)
    ckpt_params = sum(p.numel() for p in runtime.model.parameters())
    t0 = time.perf_counter()
    with torch.no_grad():
        probs_ckpt = runtime.model(x_t, adj_norm_t).cpu().numpy()
    lat = (time.perf_counter() - t0) * 1000.0
    results.append(
        _compute_metrics(
            y_true, probs_ckpt, class_names, train_mask, val_mask, lat, ckpt_params,
            "Saved GCN Checkpoint (Full Graph)", "GCN", True,
            f"Pre-trained weights evaluated on {len(ids)}-node graph (stratified 80/20 split, seed={seed}).",
        )
    )

    # 2. Saved 2-layer GCN checkpoint ablation (self-loops only, no friendship edges)
    t0 = time.perf_counter()
    with torch.no_grad():
        probs_no_edges = runtime.model(x_t, adj_eye_t).cpu().numpy()
    lat = (time.perf_counter() - t0) * 1000.0
    results.append(
        _compute_metrics(
            y_true, probs_no_edges, class_names, train_mask, val_mask, lat, ckpt_params,
            "Saved GCN Checkpoint (No Edges Ablation)", "GCN-Ablation", False,
            "Same pre-trained checkpoint with friendship edges removed (A=I) to isolate graph contribution.",
        )
    )

    # Leakage-free TF-IDF fit strictly on training split for fair retrained comparisons
    train_docs = [" ".join(f"{c}: {r[c]}" for c in FEATURES) for r in runtime.base_df.to_dict("records")]
    clean_vec = TfidfVectorizer(max_features=512, ngram_range=(1, 2), sublinear_tf=True)
    clean_vec.fit([d for d, is_tr in zip(train_docs, train_mask) if is_tr])
    x_clean = clean_vec.transform(train_docs).toarray().astype(np.float32)
    x_clean_t = torch.tensor(x_clean, device=DEVICE)

    # 3. Logistic Regression (TF-IDF only)
    t0 = time.perf_counter()
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(x_clean[train_mask], y_true[train_mask])
    t1 = time.perf_counter()
    probs_lr = clf.predict_proba(x_clean)
    lat_lr = (time.perf_counter() - t1) * 1000.0
    lr_params = int(clf.coef_.size + clf.intercept_.size)
    results.append(
        _compute_metrics(
            y_true, probs_lr, class_names, train_mask, val_mask, lat_lr, lr_params,
            "TF-IDF + Logistic Regression (Train-fit)", "Linear Baseline", False,
            "Linear text baseline fit exclusively on the 480 training nodes (no graph edges).",
        )
    )

    # 4. MLP Baseline (TF-IDF only)
    torch.manual_seed(42)
    mlp = MLPBaseline(x_clean.shape[1], 64, len(class_names), dropout=0.3).to(DEVICE)
    mlp, mlp_ep = _train_torch_model(mlp, x_clean_t, None, y_t, train_mask, val_mask)
    t0 = time.perf_counter()
    with torch.no_grad():
        probs_mlp = mlp(x_clean_t, None).cpu().numpy()
    lat = (time.perf_counter() - t0) * 1000.0
    results.append(
        _compute_metrics(
            y_true, probs_mlp, class_names, train_mask, val_mask, lat,
            sum(p.numel() for p in mlp.parameters()),
            f"2-Layer MLP (Train-fit, ep={mlp_ep})", "Neural Baseline", False,
            "Feature-only neural baseline (512->64->64->3) fit on 480 training nodes.",
        )
    )

    # 5. Retrained GCN (seed=42, leakage-free TF-IDF)
    torch.manual_seed(42)
    gcn_new = GCN(x_clean.shape[1], 64, len(class_names), dropout=0.3).to(DEVICE)
    gcn_new, gcn_ep = _train_torch_model(gcn_new, x_clean_t, adj_norm_t, y_t, train_mask, val_mask)
    t0 = time.perf_counter()
    with torch.no_grad():
        probs_gcn_new = gcn_new(x_clean_t, adj_norm_t).cpu().numpy()
    lat = (time.perf_counter() - t0) * 1000.0
    results.append(
        _compute_metrics(
            y_true, probs_gcn_new, class_names, train_mask, val_mask, lat,
            sum(p.numel() for p in gcn_new.parameters()),
            f"2-Layer GCN (Retrained, ep={gcn_ep})", "GCN", True,
            "Reproducible GCN with early stopping on validation loss and train-only TF-IDF.",
        )
    )

    # 6. GraphSAGE (mean aggregator)
    torch.manual_seed(42)
    sage = GraphSAGE(x_clean.shape[1], 64, len(class_names), dropout=0.3).to(DEVICE)
    sage, sage_ep = _train_torch_model(sage, x_clean_t, adj_mean_t, y_t, train_mask, val_mask)
    t0 = time.perf_counter()
    with torch.no_grad():
        probs_sage = sage(x_clean_t, adj_mean_t).cpu().numpy()
    lat = (time.perf_counter() - t0) * 1000.0
    results.append(
        _compute_metrics(
            y_true, probs_sage, class_names, train_mask, val_mask, lat,
            sum(p.numel() for p in sage.parameters()),
            f"2-Layer GraphSAGE (Mean, ep={sage_ep})", "GraphSAGE", True,
            "Inductive-style self+mean-neighbor aggregation trained on the 480/120 split.",
        )
    )

    # 7. GAT (single-head masked attention)
    torch.manual_seed(42)
    gat = GAT(x_clean.shape[1], 64, len(class_names), dropout=0.3).to(DEVICE)
    gat, gat_ep = _train_torch_model(gat, x_clean_t, adj_bin_t, y_t, train_mask, val_mask)
    t0 = time.perf_counter()
    with torch.no_grad():
        probs_gat = gat(x_clean_t, adj_bin_t).cpu().numpy()
    lat = (time.perf_counter() - t0) * 1000.0
    results.append(
        _compute_metrics(
            y_true, probs_gat, class_names, train_mask, val_mask, lat,
            sum(p.numel() for p in gat.parameters()),
            f"2-Layer GAT (Attention, ep={gat_ep})", "GAT", True,
            "Graph Attention Network weighting neighbor messages via learned attention coefficients.",
        )
    )

    payload = {
        "evaluated": True,
        "dataset": {
            "total_nodes": len(ids),
            "total_edges": len(runtime.base_edges),
            "train_nodes": int(train_mask.sum()),
            "val_nodes": int(val_mask.sum()),
            "classes": class_names,
            "class_to_index": runtime.class_to_index,
            "target_column": runtime.target_column,
            "ground_truth_available": True,
            "split_method": "stratified_80_20",
            "seed": seed,
        },
        "models": results,
    }
    BENCHMARK_CACHE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    rt = GraphRuntime()
    rt.load()
    out = run_benchmarks(rt, force=True)
    print(json.dumps(out, indent=2))
