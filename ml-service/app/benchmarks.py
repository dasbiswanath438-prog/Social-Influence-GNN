from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from app.graph_engine import (
    BENCHMARK_CACHE,
    DEVICE,
    GraphRuntime,
    HybridFeaturePreprocessor,
    extract_edge_endpoints,
    normalized_adjacency,
)
from app.models import GAT, GCN, GraphSAGE, InductiveTwoHopGCN, MLPBaseline


def _mean_row_normalized_adj(ids: list[str], edges: list[dict[str, str]]) -> np.ndarray:
    """Row-normalized adjacency A_mean = D^-1 A (without self-loop) for GraphSAGE."""
    n = len(ids)
    idx = {str(v): i for i, v in enumerate(ids)}
    a = np.zeros((n, n), dtype=np.float32)
    for e in edges:
        s, t = extract_edge_endpoints(e)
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
        s, t = extract_edge_endpoints(e)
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
    lr: float = 0.005,
    weight_decay: float = 5e-4,
) -> tuple[nn.Module, int]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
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


def _fit_leakage_free_hybrid_features(
    runtime: GraphRuntime,
    train_mask: np.ndarray,
) -> np.ndarray:
    assert runtime.base_df is not None and runtime.checkpoint is not None
    rows = runtime.base_df.to_dict("records")
    if runtime.preprocessor is None:
        return runtime.base_x if runtime.base_x is not None else np.zeros((len(rows), 0), dtype=np.float32)

    ckpt = runtime.checkpoint
    json_cols = [str(c) for c in ckpt["json_columns"]]
    text_cols = [str(c) for c in ckpt["text_columns"]]
    tfidf_configs: dict[str, dict[str, Any]] = {}
    for col in text_cols:
        max_feat = len(ckpt["tfidf_configs"][col]["vocabulary"])
        train_texts = [
            "" if r.get(col) is None else str(r.get(col))
            for r, is_tr in zip(rows, train_mask)
            if is_tr
        ]
        vec = TfidfVectorizer(max_features=max_feat, ngram_range=(1, 2), sublinear_tf=True)
        vec.fit(train_texts)
        tfidf_configs[col] = {"vocabulary": vec.vocabulary_, "idf": vec.idf_}

    expected_dim = runtime.preprocessor.breakdown["json_total"] + sum(
        len(cfg["vocabulary"]) for cfg in tfidf_configs.values()
    )
    clean_pre = HybridFeaturePreprocessor(
        json_cols,
        text_cols,
        ckpt["json_schema"],
        tfidf_configs,
        expected_dim,
    )
    return clean_pre.transform(rows)


def run_benchmarks(runtime: GraphRuntime, force: bool = False) -> dict[str, Any]:
    if runtime.base_df is None or runtime.base_x is None or runtime.model is None:
        raise RuntimeError("Runtime model and base dataset must be loaded before benchmarking")

    class_names = runtime.class_names
    meta = runtime.model_metadata
    if not force and BENCHMARK_CACHE.exists():
        try:
            cached = json.loads(BENCHMARK_CACHE.read_text(encoding="utf-8"))
            ds = cached.get("dataset", {})
            if (
                cached.get("evaluated") is True
                and ds.get("classes") == class_names
                and ds.get("total_nodes") == len(runtime.base_ids)
                and ds.get("input_features") == meta.get("input_features")
                and ds.get("architecture") == meta.get("architecture")
                and runtime.has_ground_truth_labels
            ):
                return cached
        except Exception:
            pass

    if not runtime.has_ground_truth_labels:
        return {
            "evaluated": False,
            "status": "pending_ground_truth_labels",
            "message": (
                f"Active checkpoint ({meta.get('checkpoint')}) loaded with classes {class_names}, "
                f"but base_students.csv lacks ground-truth '{runtime.target_column}' labels."
            ),
            "dataset": {
                "total_nodes": len(runtime.base_ids),
                "total_edges": len(runtime.base_edges),
                "classes": class_names,
                "class_to_index": runtime.class_to_index,
                "target_column": runtime.target_column,
                "ground_truth_available": False,
            },
            "checkpoint_metrics": meta.get("metrics", {}),
            "historical_validation": runtime.hist_summary,
            "models": [],
        }

    label_to_idx = runtime.class_to_index
    y_true = np.array([label_to_idx[lbl] for lbl in runtime.base_labels], dtype=np.int64)

    seed = int(meta.get("metrics", {}).get("random_seed") or 42)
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
    ckpt_params = sum(p.numel() for p in runtime.model.parameters())
    hid_dim = int(meta.get("hidden_features") or 48)

    # 1. Saved InductiveTwoHopGCN (600-node base graph train + 300-node disjoint historical_predictions validation)
    t0 = time.perf_counter()
    with torch.no_grad():
        probs_ckpt_full = runtime.model(x_t, adj_norm_t).cpu().numpy()
    lat_full = (time.perf_counter() - t0) * 1000.0
    pred_base_full = np.argmax(probs_ckpt_full, axis=1)
    base_full_acc = float(accuracy_score(y_true, pred_base_full))

    if (
        runtime.hist_df is not None
        and "actual_category" in runtime.hist_df.columns
        and all(f"{c.lower()}_probability" in runtime.hist_df.columns for c in class_names)
    ):
        hdf = runtime.hist_df
        y_val_ind = np.array([label_to_idx[str(c)] for c in hdf["actual_category"]], dtype=np.int64)
        probs_val_ind = np.column_stack(
            [hdf[f"{c.lower()}_probability"].astype(float).values / 100.0 for c in class_names]
        )
        probs_val_ind = probs_val_ind / np.maximum(probs_val_ind.sum(axis=1, keepdims=True), 1e-12)
        pred_val_ind = np.array([label_to_idx[str(c)] for c in hdf["predicted_category"]], dtype=np.int64)
        results.append(
            {
                "model": "Saved InductiveTwoHopGCN (Disjoint Val + Base Graph)",
                "family": "Inductive-GCN",
                "uses_graph": True,
                "parameters": int(ckpt_params),
                "train_accuracy": round(base_full_acc, 4),
                "val_accuracy": round(float(accuracy_score(y_val_ind, pred_val_ind)), 4),
                "val_macro_f1": round(float(f1_score(y_val_ind, pred_val_ind, average="macro")), 4),
                "val_weighted_f1": round(float(f1_score(y_val_ind, pred_val_ind, average="weighted")), 4),
                "val_roc_auc_ovr": round(float(roc_auc_score(y_val_ind, probs_val_ind, multi_class="ovr")), 4),
                "val_confusion_matrix": confusion_matrix(
                    y_val_ind, pred_val_ind, labels=list(range(len(class_names)))
                ).tolist(),
                "inference_latency_ms": round(lat_full, 3),
                "notes": (
                    f"Train acc on all {len(ids)} base_students.csv nodes; validation metrics on "
                    f"{len(hdf)} disjoint unseen users in historical_predictions.csv (USR20001-USR20300)."
                ),
            }
        )
    else:
        results.append(
            _compute_metrics(
                y_true, probs_ckpt_full, class_names, train_mask, val_mask, lat_full, ckpt_params,
                "Saved InductiveTwoHopGCN (Full Graph)", "Inductive-GCN", True,
                f"Pre-trained weights evaluated on {len(ids)}-node base graph.",
            )
        )

    # 2. Saved InductiveTwoHopGCN ablation on base graph (self-loops only, A=I)
    t0 = time.perf_counter()
    with torch.no_grad():
        probs_no_edges = runtime.model(x_t, adj_eye_t).cpu().numpy()
    lat_eye = (time.perf_counter() - t0) * 1000.0
    results.append(
        _compute_metrics(
            y_true, probs_no_edges, class_names, train_mask, val_mask, lat_eye, ckpt_params,
            "Saved InductiveTwoHopGCN (No Edges Ablation, Base 480/120)", "Inductive-GCN-Ablation", False,
            "Same pre-trained weights on base_students.csv with friendship edges removed (A=I) to measure self-linear capacity.",
        )
    )

    # Leakage-free 287-dim hybrid features fit strictly on the 480 training nodes of base_students.csv
    x_clean = _fit_leakage_free_hybrid_features(runtime, train_mask)
    x_clean_t = torch.tensor(x_clean, device=DEVICE)

    # 3. Logistic Regression (Hybrid features only)
    clf = LogisticRegression(max_iter=1000, random_state=seed)
    clf.fit(x_clean[train_mask], y_true[train_mask])
    t1 = time.perf_counter()
    probs_lr = clf.predict_proba(x_clean)
    lat_lr = (time.perf_counter() - t1) * 1000.0
    lr_params = int(clf.coef_.size + clf.intercept_.size)
    results.append(
        _compute_metrics(
            y_true, probs_lr, class_names, train_mask, val_mask, lat_lr, lr_params,
            "Hybrid Features + Logistic Regression (Train-fit)", "Linear Baseline", False,
            "Linear baseline on 287 hybrid features (47 JSON + 240 train-fit TF-IDF), 480/120 base split.",
        )
    )

    # 4. 2-Layer MLP Baseline
    torch.manual_seed(seed)
    mlp = MLPBaseline(x_clean.shape[1], hid_dim, len(class_names), dropout=0.3).to(DEVICE)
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
            f"Feature-only neural baseline ({x_clean.shape[1]}->{hid_dim}->{hid_dim}->3) on 480/120 base split.",
        )
    )

    # 5. Retrained InductiveTwoHopGCN (480/120 base split)
    torch.manual_seed(seed)
    ind_new = InductiveTwoHopGCN(x_clean.shape[1], hid_dim, len(class_names), dropout=0.4).to(DEVICE)
    ind_new, ind_ep = _train_torch_model(ind_new, x_clean_t, adj_norm_t, y_t, train_mask, val_mask)
    t0 = time.perf_counter()
    with torch.no_grad():
        probs_ind_new = ind_new(x_clean_t, adj_norm_t).cpu().numpy()
    lat = (time.perf_counter() - t0) * 1000.0
    results.append(
        _compute_metrics(
            y_true, probs_ind_new, class_names, train_mask, val_mask, lat,
            sum(p.numel() for p in ind_new.parameters()),
            f"InductiveTwoHopGCN (Retrained 480/120, ep={ind_ep})", "Inductive-GCN", True,
            "Reproducible 2-hop residual gated GCN trained from scratch on the 480/120 base split.",
        )
    )

    # 6. Vanilla 2-Layer GCN (480/120 base split)
    torch.manual_seed(seed)
    gcn_new = GCN(x_clean.shape[1], hid_dim, len(class_names), dropout=0.3).to(DEVICE)
    gcn_new, gcn_ep = _train_torch_model(gcn_new, x_clean_t, adj_norm_t, y_t, train_mask, val_mask)
    t0 = time.perf_counter()
    with torch.no_grad():
        probs_gcn_new = gcn_new(x_clean_t, adj_norm_t).cpu().numpy()
    lat = (time.perf_counter() - t0) * 1000.0
    results.append(
        _compute_metrics(
            y_true, probs_gcn_new, class_names, train_mask, val_mask, lat,
            sum(p.numel() for p in gcn_new.parameters()),
            f"Vanilla 2-Layer GCN (Retrained, ep={gcn_ep})", "GCN", True,
            "Isotropic Kipf & Welling 2-layer ReLU GCN baseline on the 480/120 base split.",
        )
    )

    # 7. GraphSAGE (mean aggregator)
    torch.manual_seed(seed)
    sage = GraphSAGE(x_clean.shape[1], hid_dim, len(class_names), dropout=0.3).to(DEVICE)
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
            "Self+mean-neighbor aggregation baseline trained on the 480/120 base split.",
        )
    )

    # 8. GAT (single-head masked attention)
    torch.manual_seed(seed)
    gat = GAT(x_clean.shape[1], hid_dim, len(class_names), dropout=0.3).to(DEVICE)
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
            "Single-head masked Graph Attention baseline on the 480/120 base split.",
        )
    )

    payload = {
        "evaluated": True,
        "architecture": meta.get("architecture"),
        "dataset": {
            "architecture": meta.get("architecture"),
            "input_features": int(x_ckpt.shape[1]),
            "hidden_features": hid_dim,
            "total_nodes": len(ids),
            "total_edges": len(runtime.base_edges),
            "train_nodes": int(train_mask.sum()),
            "val_nodes": int(val_mask.sum()),
            "disjoint_val_nodes": runtime.hist_count,
            "classes": class_names,
            "class_to_index": runtime.class_to_index,
            "target_column": runtime.target_column,
            "ground_truth_available": True,
            "split_method": "stratified_80_20_plus_disjoint_inductive_val",
            "seed": seed,
        },
        "historical_validation": runtime.hist_summary,
        "models": results,
    }
    BENCHMARK_CACHE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    rt = GraphRuntime()
    rt.load()
    out = run_benchmarks(rt, force=True)
    print(json.dumps(out, indent=2))
