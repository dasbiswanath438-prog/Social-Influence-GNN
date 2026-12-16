from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from app.models import GCN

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


def normalized_adjacency(ids: list[str], edges: list[dict[str, Any]]) -> np.ndarray:
    """Compute symmetric normalized adjacency D^(-1/2) (A + I) D^(-1/2)."""
    n = len(ids)
    idx = {str(v): i for i, v in enumerate(ids)}
    a = np.zeros((n, n), dtype=np.float32)
    for edge in edges:
        s = str(edge.get("source_id", edge.get("source", "")))
        t = str(edge.get("target_id", edge.get("target", "")))
        if s in idx and t in idx and s != t:
            i, j = idx[s], idx[t]
            a[i, j] = 1.0
            a[j, i] = 1.0
    a += np.eye(n, dtype=np.float32)
    degree = a.sum(axis=1)
    inv = np.where(degree > 0, np.power(np.maximum(degree, 1e-12), -0.5, dtype=np.float32), 0.0).astype(np.float32)
    return inv[:, None] * a * inv[None, :]


class GraphRuntime:
    """Holds loaded checkpoint, TF-IDF vectorizer, and cached base graph assets."""

    def __init__(self) -> None:
        self.checkpoint: dict[str, Any] | None = None
        self.model: GCN | None = None
        self.vectorizer: TfidfVectorizer | None = None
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
        self.base_df: pd.DataFrame | None = None
        self.hist_df: pd.DataFrame | None = None
        self.hist_count: int = 0
        self.hist_class_distribution: dict[str, int] = {}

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

            dropout = float(ckpt.get("dropout", 0.3))
            model = GCN(
                int(ckpt["input_features"]),
                int(ckpt["hidden_features"]),
                len(class_names),
                dropout=dropout,
            ).to(DEVICE)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            model.eval()

            vocab = {str(k): int(v) for k, v in ckpt["tfidf_vocabulary"].items()}
            if len(vocab) != int(ckpt["input_features"]):
                raise ValueError("Vocabulary dimension does not match checkpoint input_features")

            vectorizer = TfidfVectorizer(vocabulary=vocab, ngram_range=(1, 2), sublinear_tf=True)
            vectorizer.fit([" ".join(vocab.keys())])
            vectorizer.idf_ = np.asarray(ckpt["tfidf_idf"], dtype=np.float64)

            self.checkpoint = ckpt
            self.model = model
            self.vectorizer = vectorizer
            self.vocab_by_index = {idx: term for term, idx in vocab.items()}
            self.class_names = class_names
            self.class_to_index = class_to_index
            self.target_column = str(ckpt.get("target_column", "behaviour_category"))
            self.model_metadata = {
                "checkpoint": MODEL_PATH.name,
                "num_classes": len(class_names),
                "classes": class_names,
                "class_to_index": class_to_index,
                "target_column": self.target_column,
                "dropout": dropout,
                "random_seed": ckpt.get("random_seed"),
                "best_epoch": ckpt.get("best_epoch"),
                "best_validation_loss": ckpt.get("best_validation_loss"),
                "validation_accuracy": ckpt.get("validation_accuracy"),
                "macro_f1": ckpt.get("macro_f1"),
                "adjacency_matrix_shape": list(ckpt["adjacency_matrix_shape"])
                if ckpt.get("adjacency_matrix_shape") is not None
                else None,
            }
            self.load_error = None
        except Exception as exc:
            self.load_error = str(exc)
            self.model = None
            self.vectorizer = None

        self._load_base_data()

    def _load_base_data(self) -> None:
        if not BASE_DATA.exists() or self.vectorizer is None:
            self.base_df = None
            self.base_ids = []
            self.base_id_set = set()
            self.base_labels = []
            self.base_predicted_labels = []
            self.has_ground_truth_labels = False
            self.base_x = None
            self.base_edges = []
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
        self.has_ground_truth_labels = self.target_column in df.columns
        self.base_labels = (
            df[self.target_column].astype(str).tolist() if self.has_ground_truth_labels else []
        )
        docs = [make_doc(row) for row in df.to_dict("records")]
        self.base_x = self.vectorizer.transform(docs).toarray().astype(np.float32)

        if EDGE_DATA.exists():
            edge_df = pd.read_csv(EDGE_DATA)
            self.base_edges = [
                {"source_id": str(r["source_id"]), "target_id": str(r["target_id"])}
                for r in edge_df.to_dict("records")
            ]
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
            return
        hdf = pd.read_csv(HIST_DATA)
        self.hist_df = hdf
        self.hist_count = int(len(hdf))
        pred_col = (
            "predicted_category"
            if "predicted_category" in hdf.columns
            else ("predicted_class" if "predicted_class" in hdf.columns else None)
        )
        if pred_col:
            counts = hdf[pred_col].astype(str).value_counts().to_dict()
            self.hist_class_distribution = {str(k): int(v) for k, v in counts.items()}
        else:
            self.hist_class_distribution = {}

    def _build_transductive_inputs(
        self,
        student: dict[str, Any],
        community_students: list[dict[str, Any]],
        edges: list[dict[str, str]],
        kind: str,
    ) -> tuple[list[str], int, np.ndarray, np.ndarray, int, int]:
        if self.model is None or self.vectorizer is None or self.checkpoint is None:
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

        extra_docs = [make_doc(row) for row in extra_students]
        extra_x = self.vectorizer.transform(extra_docs).toarray().astype(np.float32)

        ids = self.base_ids + [str(row["student_id"]) for row in extra_students]
        target_idx = len(ids) - 1
        x = np.vstack([self.base_x, extra_x]).astype(np.float32)

        id_set = set(ids)
        active_community_edges: list[dict[str, str]] = []
        if kind == "updated":
            for e in edges:
                s = str(e.get("source_id", e.get("source", ""))).strip()
                t = str(e.get("target_id", e.get("target", ""))).strip()
                if s in id_set and t in id_set and s != t:
                    active_community_edges.append({"source_id": s, "target_id": t})

        direct_student_edges = sum(
            1 for e in active_community_edges if e["source_id"] == sid or e["target_id"] == sid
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
            "probabilities": p,
            "kind": kind,
            "model": {
                "architecture": "2-layer GCN",
                "checkpoint": MODEL_PATH.name,
                "input_features": int(self.checkpoint["input_features"]),
                "hidden_features": int(self.checkpoint["hidden_features"]),
                "classes": self.class_names,
                "class_to_index": self.class_to_index,
                "target_column": self.target_column,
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
                "This is transductive inference using the supplied original graph and checkpoint.",
                "Predictions are statistical associations, not causal or diagnostic conclusions.",
                "The training/validation split and model generalisation claims must be reported as in the original study.",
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

        # Gradient x Input attribution for the target student's own feature vector
        self.model.zero_grad()
        logits[target_idx, pred_idx].backward()
        grad = x_t.grad[target_idx].detach().cpu().numpy()
        student_vec = x_np[target_idx]
        saliency = grad * student_vec

        nonzero_indices = np.where(student_vec > 0)[0]
        ranked = sorted(nonzero_indices, key=lambda idx: abs(float(saliency[idx])), reverse=True)[:12]
        top_terms = [
            {
                "term": self.vocab_by_index.get(int(idx), f"dim_{idx}"),
                "tfidf_weight": round(float(student_vec[idx]), 4),
                "attribution": round(float(saliency[idx]), 5),
                "direction": "supports" if saliency[idx] >= 0 else "opposes",
            }
            for idx in ranked
        ]

        # Compare baseline (isolated node) vs updated (with community graph)
        baseline_res = self.predict(student, community_students, [], "baseline")
        updated_res = self.predict(student, community_students, edges, "updated") if edges else baseline_res

        sid = str(student["student_id"])
        neighbor_ids = sorted(
            {
                str(e.get("target_id")) if str(e.get("source_id")) == sid else str(e.get("source_id"))
                for e in edges
                if str(e.get("source_id")) == sid or str(e.get("target_id")) == sid
            }
        )

        # Compute each neighbor's individual prediction inside the community graph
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
            "classes": self.class_names,
            "baseline_probabilities": baseline_res["probabilities"],
            "updated_probabilities": updated_res["probabilities"],
            "graph_shift_delta": delta,
            "top_tfidf_attributions": top_terms,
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
            if e["source_id"] in self.base_id_set and e["target_id"] in self.base_id_set:
                g.add_edge(e["source_id"], e["target_id"])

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
