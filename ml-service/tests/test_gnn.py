import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import main as ml_main
from app.graph_engine import FEATURES, GraphRuntime, normalized_adjacency


class TestSocialInfluenceGNN(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = GraphRuntime()
        cls.runtime.load()
        cls.base_df = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "base_students.csv")

    def test_checkpoint_loaded_and_shapes(self):
        self.assertIsNone(self.runtime.load_error)
        self.assertIsNotNone(self.runtime.model)
        self.assertTrue(self.runtime.has_ground_truth_labels)
        self.assertEqual(self.runtime.target_column, "behaviour_category")
        self.assertEqual(len(self.runtime.base_ids), 600)
        self.assertEqual(len(self.runtime.base_labels), 600)
        self.assertEqual(len(self.runtime.base_edges), 3117)
        self.assertEqual(self.runtime.hist_count, 500)
        self.assertEqual(set(self.runtime.hist_class_distribution.keys()), {"Catalyst", "Collaborator", "Observer"})
        self.assertEqual(self.runtime.base_x.shape, (600, 512))
        self.assertEqual(self.runtime.class_names, ["Catalyst", "Collaborator", "Observer"])
        self.assertEqual(
            self.runtime.class_to_index,
            {"Catalyst": 0, "Collaborator": 1, "Observer": 2},
        )

    def test_normalized_adjacency_properties(self):
        ids = ["A", "B", "C"]
        edges = [{"source_id": "A", "target_id": "B"}, {"source_id": "A", "target_id": "A"}]
        adj = normalized_adjacency(ids, edges)
        self.assertEqual(adj.shape, (3, 3))
        np.testing.assert_allclose(adj, adj.T, atol=1e-6)
        self.assertAlmostEqual(float(adj[2, 2]), 1.0, places=5)  # isolated node keeps self-loop=1.0
        self.assertAlmostEqual(float(adj[0, 1]), 0.5, places=5)

    def test_base_graph_inference_probabilities_and_labels(self):
        adj = normalized_adjacency(self.runtime.base_ids, self.runtime.base_edges)
        with torch.no_grad():
            probs = (
                self.runtime.model(
                    torch.tensor(self.runtime.base_x),
                    torch.tensor(adj),
                )
                .cpu()
                .numpy()
            )
        self.assertEqual(probs.shape, (600, 3))
        self.assertTrue(np.all(np.isfinite(probs)))
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(600), atol=1e-5)
        preds = [self.runtime.class_names[int(np.argmax(p))] for p in probs]
        self.assertTrue(set(preds).issubset({"Catalyst", "Collaborator", "Observer"}))

    def test_community_graph_propagates_between_peers(self):
        # Select two base nodes with different active predicted categories
        target_class = "Collaborator"
        other_class = "Observer"
        target_idx = self.runtime.base_predicted_labels.index(target_class)
        other_idx = self.runtime.base_predicted_labels.index(other_class)
        target_row = self.base_df.iloc[target_idx]
        other_row = self.base_df.iloc[other_idx]

        s1 = {"student_id": "COMM_S1", **{f: str(other_row[f]) for f in FEATURES}}
        s2 = {"student_id": "COMM_S2", **{f: str(target_row[f]) for f in FEATURES}}
        s3 = {"student_id": "COMM_S3", **{f: str(target_row[f]) for f in FEATURES}}

        base_res = self.runtime.predict(s1, [s1, s2, s3], [], "baseline")
        upd_res = self.runtime.predict(
            s1,
            [s1, s2, s3],
            [
                {"source_id": "COMM_S1", "target_id": "COMM_S2"},
                {"source_id": "COMM_S1", "target_id": "COMM_S3"},
            ],
            "updated",
        )
        self.assertEqual(upd_res["graph"]["community_edges"], 2)
        self.assertEqual(upd_res["graph"]["additional_edges"], 2)
        self.assertIn(upd_res["predicted_class"], self.runtime.class_names)
        self.assertEqual(set(upd_res["probabilities"].keys()), set(self.runtime.class_names))
        self.assertGreater(upd_res["probabilities"][target_class], base_res["probabilities"][target_class])
        self.assertAlmostEqual(sum(upd_res["probabilities"].values()), 100.0, places=2)

    def test_explain_graph_summary_and_benchmarks(self):
        row = self.base_df.iloc[0]
        s1 = {"student_id": "EXPL_S1", **{f: str(row[f]) for f in FEATURES}}
        s2 = {"student_id": "EXPL_S2", **{f: str(self.base_df.iloc[1][f]) for f in FEATURES}}
        expl = self.runtime.explain(
            s1,
            [s1, s2],
            [{"source_id": "EXPL_S1", "target_id": "EXPL_S2"}],
            "updated",
        )
        self.assertIn(expl["predicted_class"], self.runtime.class_names)
        self.assertIn("top_tfidf_attributions", expl)
        self.assertGreater(len(expl["top_tfidf_attributions"]), 0)
        self.assertEqual(len(expl["neighbors"]), 1)
        self.assertIn(expl["neighbors"][0]["predicted_class"], self.runtime.class_names)

        summary = self.runtime.graph_summary(limit=50)
        self.assertEqual(summary["stats"]["nodes"], 600)
        self.assertEqual(summary["stats"]["edges"], 3117)
        self.assertEqual(summary["stats"]["label_source"], "ground_truth")
        self.assertEqual(summary["stats"]["classes"], ["Catalyst", "Collaborator", "Observer"])
        self.assertEqual(
            summary["stats"]["class_distribution"],
            {"Catalyst": 186, "Collaborator": 303, "Observer": 111},
        )
        self.assertEqual(summary["sample_subgraph"]["node_count"], 50)

        from app.benchmarks import run_benchmarks
        bench = run_benchmarks(self.runtime, force=False)
        self.assertTrue(bench["evaluated"])
        self.assertEqual(bench["dataset"]["classes"], ["Catalyst", "Collaborator", "Observer"])
        self.assertEqual(len(bench["models"]), 7)
        self.assertGreaterEqual(bench["models"][0]["val_accuracy"], 0.0)
        self.assertLessEqual(bench["models"][0]["val_accuracy"], 1.0)

    def test_fastapi_endpoints_direct(self):
        ml_main.runtime.load()
        health = ml_main.health()
        self.assertTrue(health["model_loaded"])
        self.assertTrue(health["base_dataset_present"])
        self.assertTrue(health["historical_predictions_present"])
        self.assertEqual(health["historical_prediction_count"], 500)
        self.assertEqual(health["classes"], ["Catalyst", "Collaborator", "Observer"])
        self.assertEqual(health["class_to_index"], {"Catalyst": 0, "Collaborator": 1, "Observer": 2})

        bench = ml_main.benchmarks(refresh=False)
        self.assertTrue(bench["evaluated"])
        self.assertEqual(bench["dataset"]["classes"], ["Catalyst", "Collaborator", "Observer"])
        self.assertEqual(len(bench["models"]), 7)

        row = self.base_df.iloc[0]
        req = ml_main.PredictRequest(
            student={"student_id": "API_TEST_S1", **{f: str(row[f]) for f in FEATURES}},
            community_students=[],
            edges=[],
            kind="baseline",
        )
        pred = ml_main.predict(req)
        self.assertIn(pred["predicted_class"], ["Catalyst", "Collaborator", "Observer"])
        self.assertAlmostEqual(sum(pred["probabilities"].values()), 100.0, places=2)


if __name__ == "__main__":
    unittest.main()
