from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from app.models import GCN, InductiveTwoHopGCN

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "social_influence_gcn_model.pth"))
BASE_DATA = Path(os.getenv("BASE_STUDENT_DATA", ROOT / "data" / "base_students.csv"))
EDGE_DATA = Path(os.getenv("BASE_EDGE_DATA", ROOT / "data" / "friendship_edges.csv"))
HIST_DATA = Path(os.getenv("HIST_PRED_DATA", ROOT / "data" / "historical_predictions.csv"))
BENCHMARK_CACHE = Path(os.getenv("BENCHMARK_CACHE", ROOT / "models" / "benchmark_results.json"))

FEATURES = [
    "content_engagement_rate",
    "discussion_participation",
    "knowledge_sharing_frequency",
    "content_creation_rate",
    "interaction_diversity",
    "learning_activity",
]
CLASS_NAMES = ["Catalyst", "Collaborator", "Observer"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_doc(row: dict[str, Any]) -> str:
    return " ".join(f"{c}: {row.get(c, '')}" for c in FEATURES)


def extract_edge_endpoints(edge: dict[str, Any]) -> tuple[str, str]:
    """Extract (source, target) strings supporting source/target or source_id/target_id schemas."""
    s = str(edge.get("source_id", edge.get("source", edge.get("src", "")))).strip()
    t = str(edge.get("target_id", edge.get("target", edge.get("dst", "")))).strip()
    return s, t


def detect_edge_columns(df: pd.DataFrame) -> tuple[str, str]:
    """Detect source and target column names from an edge DataFrame."""
    candidates = [("source_id", "target_id"), ("source", "target"), ("src", "dst")]
    cols = set(df.columns)
    for sc, tc in candidates:
        if sc in cols and tc in cols:
            return sc, tc
    raise ValueError(f"Edge CSV must contain source/target or source_id/target_id columns; found {list(df.columns)}")


def normalized_adjacency(ids: list[str], edges: list[dict[str, Any]]) -> np.ndarray:
    """Compute symmetric normalized adjacency D^(-1/2) (A + I) D^(-1/2) without duplicate edges."""
    n = len(ids)
    idx = {str(v): i for i, v in enumerate(ids)}
    a = np.zeros((n, n), dtype=np.float32)
    for edge in edges:
        s, t = extract_edge_endpoints(edge)
        if s in idx and t in idx and s != t:
            i, j = idx[s], idx[t]
            a[i, j] = 1.0
            a[j, i] = 1.0
    a += np.eye(n, dtype=np.float32)
    degree = a.sum(axis=1)
    inv = np.where(degree > 0, np.power(np.maximum(degree, 1e-12), -0.5, dtype=np.float32), 0.0).astype(np.float32)
    return inv[:, None] * a * inv[None, :]


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if raw is None:
        return {}
    text = str(raw).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return {}
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


class HybridFeaturePreprocessor:
    """Restores checkpoint JSON schema + column-wise TF-IDF preprocessors without leakage."""

    def __init__(
        self,
        json_columns: list[str],
        text_columns: list[str],
        json_schema: dict[str, list[str]],
        tfidf_configs: dict[str, dict[str, Any]],
        expected_dim: int,
    ) -> None:
        self.json_columns = list(json_columns)
        self.text_columns = list(text_columns)
        self.json_schema = {col: [str(k) for k in json_schema[col]] for col in self.json_columns}
        self.expected_dim = int(expected_dim)

        self.vectorizers: dict[str, TfidfVectorizer] = {}
        self.feature_meta: list[dict[str, str]] = []
        self.group_slices: dict[str, tuple[int, int]] = {}
        self.breakdown: dict[str, Any] = {"json": {}, "tfidf": {}, "json_total": 0, "tfidf_total": 0, "total": 0}

        cursor = 0
        for col in self.json_columns:
            keys = self.json_schema[col]
            start = cursor
            for k in keys:
                self.feature_meta.append({"column": col, "label": f"{col}: {k}", "type": "json_value"})
            self.feature_meta.append({"column": col, "label": f"{col}: breadth", "type": "json_stat"})
            self.feature_meta.append({"column": col, "label": f"{col}: entropy", "type": "json_stat"})
            self.feature_meta.append({"column": col, "label": f"{col}: peak", "type": "json_stat"})
            dim = len(keys) + 3
            cursor += dim
            self.group_slices[col] = (start, cursor)
            self.breakdown["json"][col] = {"keys": len(keys), "stats": 3, "total": dim}
            self.breakdown["json_total"] += dim

        for col in self.text_columns:
            cfg = tfidf_configs[col]
            vocab = {str(k): int(v) for k, v in cfg["vocabulary"].items()}
            idf = np.asarray(cfg["idf"], dtype=np.float64)
            if len(vocab) != len(idf):
                raise ValueError(f"TF-IDF vocabulary/idf length mismatch for {col}: {len(vocab)} vs {len(idf)}")
            vec = TfidfVectorizer(vocabulary=vocab, ngram_range=(1, 2), sublinear_tf=True)
            vec.fit([" ".join(vocab.keys())])
            vec.idf_ = idf
            self.vectorizers[col] = vec

            by_idx = {idx: term for term, idx in vocab.items()}
            start = cursor
            for i in range(len(vocab)):
                term = by_idx.get(i, f"dim_{i}")
                self.feature_meta.append({"column": col, "label": f"{col}: {term}", "type": "tfidf"})
            cursor += len(vocab)
            self.group_slices[col] = (start, cursor)
            self.breakdown["tfidf"][col] = len(vocab)
            self.breakdown["tfidf_total"] += len(vocab)

        self.breakdown["total"] = cursor
        if cursor != self.expected_dim:
            raise ValueError(f"Hybrid feature dimension {cursor} does not match checkpoint input_features {self.expected_dim}")

    def transform(self, rows: list[dict[str, Any]]) -> np.ndarray:
        blocks: list[np.ndarray] = []
        for col in self.json_columns:
            keys = self.json_schema[col]
            n_keys = len(keys)
            key_idx = {k: i for i, k in enumerate(keys)}
            block = np.zeros((len(rows), n_keys + 3), dtype=np.float32)
            denom = math.log(max(n_keys, 2))
            for r_i, row in enumerate(rows):
                parsed = _parse_json_dict(row.get(col))
                vals: list[float] = []
                for k, v in parsed.items():
                    if k in key_idx:
                        try:
                            fv = float(v) / 100.0
                        except (TypeError, ValueError):
                            fv = 0.0
                        if not math.isfinite(fv) or fv < 0.0:
                            fv = 0.0
                        block[r_i, key_idx[k]] = fv
                        if fv > 0.0:
                            vals.append(fv)
                if vals:
                    arr = np.asarray(vals, dtype=np.float64)
                    s = float(arr.sum())
                    probs = arr / s if s > 0.0 else arr
                    block[r_i, n_keys] = float(len(vals) / max(n_keys, 1))
                    block[r_i, n_keys + 1] = float(-(probs * np.log(probs + 1e-12)).sum() / denom)
                    block[r_i, n_keys + 2] = float(probs.max())
            blocks.append(block)

        for col in self.text_columns:
            texts = ["" if row.get(col) is None else str(row.get(col)) for row in rows]
            mat = self.vectorizers[col].transform(texts).toarray().astype(np.float32)
            blocks.append(mat)

        x = np.hstack(blocks).astype(np.float32) if blocks else np.zeros((len(rows), 0), dtype=np.float32)
        if np.isnan(x).any() or np.isinf(x).any():
            raise ValueError("Feature extraction produced NaN or Inf values")
        return x


class GraphRuntime:
    """Holds loaded checkpoint, hybrid feature preprocessor, and cached base/historical assets."""

    def __init__(self) -> None:
        self.checkpoint: dict[str, Any] | None = None
        self.model: torch.nn.Module | None = None
        self.preprocessor: HybridFeaturePreprocessor | None = None
        self.vectorizer: TfidfVectorizer | None = None  # legacy fallback
        self.vocab_by_index: dict[int, str] = {}
        self.class_names: list[str] = []
        self.class_to_index: dict[str, int] = {}
        self.target_column: str = "behaviour_category"
        self.model_metadata: dict[str, Any] = {}
        self.load_error: str | None = None

        self.base_ids: list[str] = []
        self.base_id_set: set[str] = set()
        self.base_names: list[str] = []
        self.base_labels: list[str] = []
        self.base_predicted_labels: list[str] = []
        self.has_ground_truth_labels: bool = False
        self.base_x: np.ndarray | None = None
        self.base_edges: list[dict[str, str]] = []
        self.base_edge_columns: tuple[str, str] = ("source", "target")
        self.base_df: pd.DataFrame | None = None

        self.hist_df: pd.DataFrame | None = None
        self.hist_count: int = 0
        self.hist_class_distribution: dict[str, int] = {}
        self.hist_summary: dict[str, Any] = {}

    def _transform_rows(self, rows: list[dict[str, Any]]) -> np.ndarray:
        if self.preprocessor is not None:
            return self.preprocessor.transform(rows)
        if self.vectorizer is not None:
            docs = [make_doc(row) for row in rows]
            return self.vectorizer.transform(docs).toarray().astype(np.float32)
        raise RuntimeError(f"Preprocessor unavailable: {self.load_error}")

    def load(self) -> None:
        try:
            ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
            class_names = [str(c) for c in ckpt["class_names"]]
            if "num_classes" in ckpt and int(ckpt["num_classes"]) != len(class_names):
                raise ValueError("Checkpoint num_classes does not match len(class_names)")

            raw_c2i = ckpt.get("class_to_index")
            if raw_c2i is not None:
                class_to_index = {str(k): int(v) for k, v in raw_c2i.items()}
                expected = {name: idx for idx, name in enumerate(class_names)}
                if class_to_index != expected:
                    raise ValueError(
                        f"Checkpoint class_to_index {class_to_index} disagrees with class_names {class_names}"
                    )
            else:
                class_to_index = {name: idx for idx, name in enumerate(class_names)}

            ckpt_features = ckpt.get("feature_columns")
            if ckpt_features is not None and list(ckpt_features) != FEATURES:
                raise ValueError(
                    f"Checkpoint feature_columns {list(ckpt_features)} do not match expected {FEATURES}"
                )

            in_dim = int(ckpt["input_features"])
            hid_dim = int(ckpt["hidden_features"])
            num_classes = len(class_names)
            dropout = float(ckpt.get("dropout", 0.4))
            arch = str(ckpt.get("architecture", "InductiveTwoHopGCN"))

            if "json_schema" in ckpt and "tfidf_configs" in ckpt:
                model: torch.nn.Module = InductiveTwoHopGCN(
                    in_dim,
                    hid_dim,
                    num_classes,
                    dropout=dropout,
                ).to(DEVICE)
                model.load_state_dict(ckpt["model_state_dict"], strict=True)
                model.eval()

                json_cols = [str(c) for c in ckpt["json_columns"]]
                text_cols = [str(c) for c in ckpt["text_columns"]]
                preprocessor = HybridFeaturePreprocessor(
                    json_cols,
                    text_cols,
                    ckpt["json_schema"],
                    ckpt["tfidf_configs"],
                    in_dim,
                )
                self.preprocessor = preprocessor
                self.vectorizer = None
                self.vocab_by_index = {i: m["label"] for i, m in enumerate(preprocessor.feature_meta)}

                alpha1 = float(torch.sigmoid(model.gcn1.gate_logit).item())
                alpha2 = float(torch.sigmoid(model.gcn2.gate_logit).item())
                learned_gates = {
                    "hop1_self_alpha": round(alpha1, 4),
                    "hop1_neighbor_weight": round(1.0 - alpha1, 4),
                    "hop2_self_alpha": round(alpha2, 4),
                    "hop2_neighbor_weight": round(1.0 - alpha2, 4),
                }
                feature_breakdown = preprocessor.breakdown
                activation = "GELU"
                normalization = "LayerNorm"
                residual_skip = True
                hop_count = 2
            else:
                model = GCN(in_dim, hid_dim, num_classes, dropout=dropout).to(DEVICE)
                model.load_state_dict(ckpt["model_state_dict"], strict=True)
                model.eval()

                vocab = {str(k): int(v) for k, v in ckpt["tfidf_vocabulary"].items()}
                if len(vocab) != in_dim:
                    raise ValueError("Vocabulary dimension does not match checkpoint input_features")
                vectorizer = TfidfVectorizer(vocabulary=vocab, ngram_range=(1, 2), sublinear_tf=True)
                vectorizer.fit([" ".join(vocab.keys())])
                vectorizer.idf_ = np.asarray(ckpt["tfidf_idf"], dtype=np.float64)
                self.preprocessor = None
                self.vectorizer = vectorizer
                self.vocab_by_index = {idx: term for term, idx in vocab.items()}
                learned_gates = {}
                feature_breakdown = {"tfidf_total": in_dim, "json_total": 0, "total": in_dim}
                activation = "ReLU"
                normalization = "None"
                residual_skip = False
                hop_count = 2

            self.checkpoint = ckpt
            self.model = model
            self.class_names = class_names
            self.class_to_index = class_to_index
            self.target_column = str(ckpt.get("target_column", "behaviour_category"))
            self.model_metadata = {
                "architecture": arch,
                "checkpoint": MODEL_PATH.name,
                "layer_dimensions": [in_dim, hid_dim, hid_dim, num_classes],
                "input_features": in_dim,
                "hidden_features": hid_dim,
                "num_classes": num_classes,
                "parameters": int(sum(p.numel() for p in model.parameters())),
                "feature_columns": FEATURES,
                "json_columns": [str(c) for c in ckpt.get("json_columns", [])],
                "text_columns": [str(c) for c in ckpt.get("text_columns", [])],
                "feature_breakdown": feature_breakdown,
                "activation": activation,
                "normalization": normalization,
                "residual_skip": residual_skip,
                "hop_count": hop_count,
                "learned_gates": learned_gates,
                "class_names": class_names,
                "classes": class_names,
                "class_to_index": class_to_index,
                "target_column": self.target_column,
                "metrics": {
                    "best_epoch": ckpt.get("best_epoch"),
                    "train_loss": ckpt.get("train_loss"),
                    "val_loss": ckpt.get("val_loss"),
                    "train_accuracy": ckpt.get("train_accuracy"),
                    "val_accuracy": ckpt.get("val_accuracy"),
                    "val_macro_f1": ckpt.get("val_macro_f1", ckpt.get("macro_f1")),
                    "dropout": dropout,
                    "edge_drop_rate": ckpt.get("edge_drop_rate"),
                    "random_seed": ckpt.get("random_seed"),
                },
            }
            self.load_error = None
        except Exception as exc:
            self.load_error = str(exc)
            self.model = None
            self.preprocessor = None
            self.vectorizer = None

        self._load_base_data()

    def _load_base_data(self) -> None:
        if not BASE_DATA.exists() or (self.preprocessor is None and self.vectorizer is None):
            self.base_df = None
            self.base_ids = []
            self.base_id_set = set()
            self.base_labels = []
            self.base_predicted_labels = []
            self.has_ground_truth_labels = False
            self.base_x = None
            self.base_edges = []
            self._load_historical_predictions()
            return

        df = pd.read_csv(BASE_DATA)
        idcol = "student_id" if "student_id" in df.columns else ("user_id" if "user_id" in df.columns else None)
        if not idcol:
            raise ValueError("Base CSV must contain student_id or user_id")
        missing = [c for c in FEATURES + [idcol] if c not in df.columns]
        if missing:
            raise ValueError(f"Base CSV missing columns: {missing}")

        df[idcol] = df[idcol].astype(str)
        self.base_df = df
        self.base_ids = df[idcol].tolist()
        self.base_id_set = set(self.base_ids)
        self.base_names = df["name"].astype(str).tolist() if "name" in df.columns else self.base_ids
        target_col = self.target_column if self.target_column in df.columns else ("behaviour_category" if "behaviour_category" in df.columns else "")
        self.has_ground_truth_labels = bool(target_col)
        self.base_labels = df[target_col].astype(str).tolist() if self.has_ground_truth_labels else []
        self.base_x = self._transform_rows(df.to_dict("records"))

        if EDGE_DATA.exists():
            edge_df = pd.read_csv(EDGE_DATA)
            sc, tc = detect_edge_columns(edge_df)
            self.base_edge_columns = (sc, tc)
            seen_pairs: set[tuple[str, str]] = set()
            edges_clean: list[dict[str, str]] = []
            for r in edge_df.to_dict("records"):
                s = str(r[sc]).strip()
                t = str(r[tc]).strip()
                if s in self.base_id_set and t in self.base_id_set and s != t:
                    pair = (s, t) if s < t else (t, s)
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        edges_clean.append({"source": s, "target": t})
            self.base_edges = edges_clean
        else:
            self.base_edges = []

        if self.model is not None and self.base_x is not None and self.class_names:
            adj = normalized_adjacency(self.base_ids, self.base_edges)
            with torch.no_grad():
                probs = (
                    self.model(
                        torch.tensor(self.base_x, device=DEVICE),
                        torch.tensor(adj, device=DEVICE),
                    )
                    .cpu()
                    .numpy()
                )
            self.base_predicted_labels = [self.class_names[int(np.argmax(p))] for p in probs]
        else:
            self.base_predicted_labels = []

        self._load_historical_predictions()

    def _load_historical_predictions(self) -> None:
        if not HIST_DATA.exists():
            self.hist_df = None
            self.hist_count = 0
            self.hist_class_distribution = {}
            self.hist_summary = {"present": False, "total_records": 0}
            return

        hdf = pd.read_csv(HIST_DATA)
        self.hist_df = hdf
        self.hist_count = int(len(hdf))
        pred_col = (
            "predicted_category"
            if "predicted_category" in hdf.columns
            else ("predicted_class" if "predicted_class" in hdf.columns else None)
        )
        pred_dist: dict[str, int] = {}
        if pred_col:
            counts = hdf[pred_col].astype(str).value_counts().to_dict()
            pred_dist = {str(k): int(v) for k, v in counts.items()}
        self.hist_class_distribution = pred_dist

        id_col = "user_id" if "user_id" in hdf.columns else ("student_id" if "student_id" in hdf.columns else None)
        hist_ids = set(hdf[id_col].astype(str)) if id_col else set()
        overlap_count = len(hist_ids & self.base_id_set)

        summary: dict[str, Any] = {
            "present": True,
            "total_records": self.hist_count,
            "id_range": {
                "min": str(hdf[id_col].min()) if id_col and len(hdf) else None,
                "max": str(hdf[id_col].max()) if id_col and len(hdf) else None,
            },
            "disjoint_from_base_graph": overlap_count == 0,
            "base_id_overlap_count": overlap_count,
            "columns": list(hdf.columns),
            "classes": self.class_names or CLASS_NAMES,
            "predicted_distribution": pred_dist,
            "has_ground_truth": "actual_category" in hdf.columns,
        }

        if "actual_category" in hdf.columns and pred_col and len(hdf):
            y_true_str = hdf["actual_category"].astype(str).tolist()
            y_pred_str = hdf[pred_col].astype(str).tolist()
            labels = self.class_names or CLASS_NAMES
            actual_counts = hdf["actual_category"].astype(str).value_counts().to_dict()
            acc = float(accuracy_score(y_true_str, y_pred_str))
            macro_f1 = float(f1_score(y_true_str, y_pred_str, labels=labels, average="macro", zero_division=0))
            weighted_f1 = float(f1_score(y_true_str, y_pred_str, labels=labels, average="weighted", zero_division=0))
            prec, rec, f1_arr, sup = precision_recall_fscore_support(
                y_true_str, y_pred_str, labels=labels, zero_division=0
            )
            cm = confusion_matrix(y_true_str, y_pred_str, labels=labels).tolist()
            summary.update(
                {
                    "actual_distribution": {str(k): int(v) for k, v in actual_counts.items()},
                    "correct_count": int(sum(a == b for a, b in zip(y_true_str, y_pred_str))),
                    "accuracy": round(acc, 4),
                    "macro_f1": round(macro_f1, 4),
                    "weighted_f1": round(weighted_f1, 4),
                    "confusion_matrix": cm,
                    "per_class": [
                        {
                            "category": labels[i],
                            "precision": round(float(prec[i]), 4),
                            "recall": round(float(rec[i]), 4),
                            "f1": round(float(f1_arr[i]), 4),
                            "support": int(sup[i]),
                        }
                        for i in range(len(labels))
                    ],
                }
            )
        self.hist_summary = summary

    def get_historical_predictions(self, limit: int = 300) -> dict[str, Any]:
        if self.hist_df is None:
            return {"summary": self.hist_summary, "records": []}
        records = self.hist_df.head(limit).to_dict("records")
        return {"summary": self.hist_summary, "records": records}

    def _build_transductive_inputs(
        self,
        student: dict[str, Any],
        community_students: list[dict[str, Any]],
        edges: list[dict[str, str]],
        kind: str,
    ) -> tuple[list[str], int, np.ndarray, np.ndarray, int, int]:
        if self.model is None or self.checkpoint is None or (self.preprocessor is None and self.vectorizer is None):
            raise RuntimeError(f"Model unavailable: {self.load_error}")
        if self.base_x is None:
            raise FileNotFoundError(
                "Missing original training feature dataset at ml-service/data/base_students.csv"
            )

        sid = str(student.get("student_id", "")).strip()
        if not sid:
            raise ValueError("student.student_id is required")
        if sid in self.base_id_set:
            raise ValueError("New student ID already exists in base dataset; do not append duplicate node")
        for f in FEATURES:
            if f not in student or student[f] is None:
                raise ValueError(f"New student missing feature: {f}")

        extra_students: list[dict[str, Any]] = []
        seen_ids = set(self.base_id_set)

        for peer in community_students:
            pid = str(peer.get("student_id", "")).strip()
            if not pid or pid in seen_ids or pid == sid:
                continue
            if all(f in peer and peer[f] is not None for f in FEATURES):
                seen_ids.add(pid)
                extra_students.append(peer)

        seen_ids.add(sid)
        extra_students.append(student)

        extra_x = self._transform_rows(extra_students)
        ids = self.base_ids + [str(row["student_id"]) for row in extra_students]
        target_idx = len(ids) - 1
        x = np.vstack([self.base_x, extra_x]).astype(np.float32)

        id_set = set(ids)
        active_community_edges: list[dict[str, str]] = []
        if kind == "updated":
            for e in edges:
                s, t = extract_edge_endpoints(e)
                if s in id_set and t in id_set and s != t:
                    active_community_edges.append({"source": s, "target": t})

        direct_student_edges = sum(
            1 for e in active_community_edges if e["source"] == sid or e["target"] == sid
        )
        all_edges = self.base_edges + active_community_edges
        adj = normalized_adjacency(ids, all_edges)
        return ids, target_idx, x, adj, len(active_community_edges), direct_student_edges

    def predict(
        self,
        student: dict[str, Any],
        community_students: list[dict[str, Any]],
        edges: list[dict[str, str]],
        kind: str,
    ) -> dict[str, Any]:
        ids, target_idx, x, adj, community_edges_count, direct_edges = self._build_transductive_inputs(
            student, community_students, edges, kind
        )
        assert self.model is not None and self.checkpoint is not None

        with torch.no_grad():
            probs = (
                self.model(
                    torch.tensor(x, device=DEVICE),
                    torch.tensor(adj, device=DEVICE),
                )[target_idx]
                .cpu()
                .numpy()
            )

        p = {self.class_names[i]: round(float(probs[i]) * 100, 4) for i in range(len(self.class_names))}
        label = self.class_names[int(np.argmax(probs))]
        return {
            "predicted_class": label,
            "predicted_category": label,
            "probabilities": p,
            "kind": kind,
            "model": {
                **self.model_metadata,
                "inference_only": True,
            },
            "graph": {
                "nodes": len(ids),
                "base_edges": len(self.base_edges),
                "community_edges": community_edges_count,
                "additional_edges": direct_edges,
                "normalization": "D^-1/2 (A+I) D^-1/2",
                "undirected": True,
            },
            "limitations": [
                "Predictions are produced by the InductiveTwoHopGCN checkpoint from the 6 engagement features and declared graph context.",
                "Predictions represent statistical associations, not causal effects or permanent descriptions of student identity.",
                "Disjoint validation accuracy (92.00% on USR20001-USR20300) applies to the held-out inductive validation cohort.",
            ],
        }

    def explain(
        self,
        student: dict[str, Any],
        community_students: list[dict[str, Any]],
        edges: list[dict[str, str]],
        kind: str,
    ) -> dict[str, Any]:
        ids, target_idx, x_np, adj_np, community_edges_count, direct_edges = self._build_transductive_inputs(
            student, community_students, edges, kind
        )
        assert self.model is not None

        x_t = torch.tensor(x_np, device=DEVICE, requires_grad=True)
        adj_t = torch.tensor(adj_np, device=DEVICE)

        logits = self.model.forward_logits(x_t, adj_t)
        probs_t = torch.softmax(logits, dim=1)
        pred_idx = int(torch.argmax(probs_t[target_idx]).item())
        pred_class = self.class_names[pred_idx]
        pred_prob_pct = float(probs_t[target_idx, pred_idx].item()) * 100.0

        # Gradient x Input attribution for the target student's own 287-dim hybrid feature vector
        self.model.zero_grad()
        logits[target_idx, pred_idx].backward()
        grad = x_t.grad[target_idx].detach().cpu().numpy()
        student_vec = x_np[target_idx]
        saliency = grad * student_vec

        nonzero_indices = np.where(student_vec > 0)[0]
        ranked = sorted(nonzero_indices, key=lambda idx: abs(float(saliency[idx])), reverse=True)[:12]
        top_features = []
        for idx in ranked:
            meta = (
                self.preprocessor.feature_meta[int(idx)]
                if self.preprocessor is not None and int(idx) < len(self.preprocessor.feature_meta)
                else {"column": "tfidf", "label": self.vocab_by_index.get(int(idx), f"dim_{idx}"), "type": "tfidf"}
            )
            top_features.append(
                {
                    "term": meta["label"],
                    "feature_group": meta["column"],
                    "feature_type": meta["type"],
                    "tfidf_weight": round(float(student_vec[idx]), 4),
                    "value": round(float(student_vec[idx]), 4),
                    "attribution": round(float(saliency[idx]), 5),
                    "direction": "supports" if saliency[idx] >= 0 else "opposes",
                }
            )

        # Group-level attribution + single-feature masking sensitivity across all 6 behavioural attributes
        feature_group_attributions: list[dict[str, Any]] = []
        if self.preprocessor is not None:
            for col in FEATURES:
                if col not in self.preprocessor.group_slices:
                    continue
                start, end = self.preprocessor.group_slices[col]
                slice_sal = saliency[start:end]
                signed_sum = float(slice_sal.sum())
                abs_sum = float(np.abs(slice_sal).sum())

                x_masked = x_np.copy()
                x_masked[target_idx, start:end] = 0.0
                with torch.no_grad():
                    masked_prob_pct = (
                        float(
                            self.model(
                                torch.tensor(x_masked, device=DEVICE),
                                adj_t,
                            )[target_idx, pred_idx].item()
                        )
                        * 100.0
                    )
                drop_pp = round(pred_prob_pct - masked_prob_pct, 4)
                feature_group_attributions.append(
                    {
                        "feature": col,
                        "kind": "json" if col in self.preprocessor.json_columns else "text_tfidf",
                        "dimensions": int(end - start),
                        "grad_input_sum": round(signed_sum, 5),
                        "abs_attribution": round(abs_sum, 5),
                        "mask_sensitivity_pp": drop_pp,
                        "direction": "supports" if drop_pp >= 0 else "opposes",
                    }
                )
            feature_group_attributions.sort(key=lambda item: abs(item["mask_sensitivity_pp"]), reverse=True)

        # Compare baseline (isolated node) vs updated (with community graph)
        baseline_res = self.predict(student, community_students, [], "baseline")
        updated_res = self.predict(student, community_students, edges, "updated") if edges else baseline_res

        sid = str(student["student_id"])
        neighbor_ids = sorted(
            {
                t if s == sid else s
                for s, t in (extract_edge_endpoints(e) for e in edges)
                if s == sid or t == sid
            }
        )

        peer_lookup = {str(p.get("student_id")): p for p in community_students}
        neighbor_summaries = []
        id_to_idx = {nid: i for i, nid in enumerate(ids)}
        with torch.no_grad():
            all_probs = self.model(torch.tensor(x_np, device=DEVICE), adj_t).cpu().numpy()
        for nid in neighbor_ids:
            if nid in id_to_idx:
                n_probs = all_probs[id_to_idx[nid]]
                n_cls = self.class_names[int(np.argmax(n_probs))]
                neighbor_summaries.append(
                    {
                        "student_id": nid,
                        "predicted_class": n_cls,
                        "probabilities": {
                            self.class_names[i]: round(float(n_probs[i]) * 100, 2)
                            for i in range(len(self.class_names))
                        },
                        "in_community_roster": nid in peer_lookup,
                    }
                )

        delta = {
            c: round(updated_res["probabilities"][c] - baseline_res["probabilities"][c], 4)
            for c in self.class_names
        }

        return {
            "student_id": sid,
            "kind": kind,
            "predicted_class": pred_class,
            "predicted_category": pred_class,
            "classes": self.class_names,
            "baseline_probabilities": baseline_res["probabilities"],
            "updated_probabilities": updated_res["probabilities"],
            "graph_shift_delta": delta,
            "learned_gates": self.model_metadata.get("learned_gates", {}),
            "feature_group_attributions": feature_group_attributions,
            "top_feature_attributions": top_features,
            "top_tfidf_attributions": top_features,
            "neighbors": neighbor_summaries,
            "graph": {
                "nodes": len(ids),
                "community_edges": community_edges_count,
                "direct_edges": direct_edges,
            },
        }

    def graph_summary(self, limit: int = 120) -> dict[str, Any]:
        if self.base_df is None or self.base_x is None:
            raise FileNotFoundError("Base dataset is missing")

        active_labels = self.base_labels if self.has_ground_truth_labels else self.base_predicted_labels
        label_source = "ground_truth" if self.has_ground_truth_labels else "model_predictions"

        g = nx.Graph()
        for sid, name, label in zip(self.base_ids, self.base_names, active_labels or [""] * len(self.base_ids)):
            g.add_node(sid, name=name, label=label)
        for e in self.base_edges:
            s, t = extract_edge_endpoints(e)
            if s in self.base_id_set and t in self.base_id_set and s != t:
                g.add_edge(s, t)

        degs = [d for _, d in g.degree()]
        same_label = (
            sum(1 for u, v in g.edges() if g.nodes[u].get("label") == g.nodes[v].get("label"))
            if active_labels
            else 0
        )

        # Pick a connected BFS subgraph starting from highest-degree node for clear visual exploration
        top_hub = max(g.degree(), key=lambda item: item[1])[0]
        bfs_nodes: list[str] = [top_hub]
        seen = {top_hub}
        queue = [top_hub]
        while queue and len(bfs_nodes) < limit:
            curr = queue.pop(0)
            for nbr in sorted(g.neighbors(curr)):
                if nbr not in seen:
                    seen.add(nbr)
                    bfs_nodes.append(nbr)
                    queue.append(nbr)
                    if len(bfs_nodes) >= limit:
                        break

        sub = g.subgraph(bfs_nodes)
        label_counts: dict[str, int] = {c: 0 for c in self.class_names}
        for lbl in active_labels:
            label_counts[lbl] = label_counts.get(lbl, 0) + 1

        assortativity = (
            round(float(nx.attribute_assortativity_coefficient(g, "label")), 4)
            if active_labels
            else None
        )

        return {
            "stats": {
                "nodes": g.number_of_nodes(),
                "edges": g.number_of_edges(),
                "connected_components": nx.number_connected_components(g),
                "density": round(float(nx.density(g)), 5),
                "avg_clustering": round(float(nx.average_clustering(g)), 4),
                "degree_min": int(min(degs)) if degs else 0,
                "degree_median": float(np.median(degs)) if degs else 0.0,
                "degree_mean": round(float(np.mean(degs)), 2) if degs else 0.0,
                "degree_max": int(max(degs)) if degs else 0,
                "edge_homophily": round(same_label / max(g.number_of_edges(), 1), 4),
                "class_assortativity": assortativity,
                "personality_assortativity": assortativity,
                "class_distribution": label_counts,
                "classes": self.class_names,
                "label_source": label_source,
            },
            "sample_subgraph": {
                "node_count": sub.number_of_nodes(),
                "edge_count": sub.number_of_edges(),
                "nodes": [
                    {
                        "id": nid,
                        "label": sub.nodes[nid].get("name", nid),
                        "class": sub.nodes[nid].get("label", ""),
                        "degree": int(g.degree(nid)),
                    }
                    for nid in sub.nodes()
                ],
                "edges": [{"source": u, "target": v} for u, v in sub.edges()],
            },
        }
