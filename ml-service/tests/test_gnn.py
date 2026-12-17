import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import main as ml_main
from app.benchmarks import run_benchmarks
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
        self.assertEqual(self.runtime.model_metadata["architecture"], "InductiveTwoHopGCN")
        self.assertEqual(self.runtime.model_metadata["layer_dimensions"], [287, 48, 48, 3])
        self.assertEqual(self.runtime.model_metadata["parameters"], 32693)
        self.assertEqual(len(self.runtime.base_ids), 600)
        self.assertEqual(len(self.runtime.base_labels), 600)
        self.assertEqual(len(self.runtime.base_edges), 2802)
        self.assertEqual(self.runtime.hist_count, 300)
        self.assertTrue(self.runtime.hist_summary["disjoint_from_base_graph"])
        self.assertAlmostEqual(self.runtime.hist_summary["accuracy"], 0.92, places=4)
        self.assertEqual(self.runtime.base_x.shape, (600, 287))
        self.assertFalse(np.isnan(self.runtime.base_x).any())
        self.assertEqual(self.runtime.class_names, ["Catalyst", "Collaborator", "Observer"])
        self.assertEqual(
            self.runtime.class_to_index,
            {"Catalyst": 0, "Collaborator": 1, "Observer": 2},
        )

    def test_normalized_adjacency_properties(self):
        ids = ["A", "B", "C"]
        edges = [{"source": "A", "target": "B"}, {"source_id": "A", "target_id": "A"}]
        adj = normalized_adjacency(ids, edges)
        self.assertEqual(adj.shape, (3, 3))
        np.testing.assert_allclose(adj, adj.T, atol=1e-6)
        self.assertAlmostEqual(float(adj[2, 2]), 1.0, places=5)
        self.assertAlmostEqual(float(adj[0, 1]), 0.5, places=5)

    def test_base_graph_inference_matches_checkpoint_train_accuracy(self):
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
        acc = sum(a == b for a, b in zip(preds, self.runtime.base_labels)) / len(preds)
        self.assertAlmostEqual(acc, float(self.runtime.checkpoint["train_accuracy"]), places=4)

    def test_isolated_partial_json_and_community_graph_propagation(self):
        # Isolated student with empty/malformed JSON must not crash
        iso = {
            "student_id": "ISO_PARTIAL_1",
            "content_engagement_rate": "{}",
            "discussion_participation": "Active daily on forums",
            "knowledge_sharing_frequency": "",
            "content_creation_rate": "not-json {",
            "interaction_diversity": "invalid",
            "learning_activity": "{}",
        }
        iso_res = self.runtime.predict(iso, [], [], "baseline")
        self.assertIn(iso_res["predicted_class"], self.runtime.class_names)
        self.assertAlmostEqual(sum(iso_res["probabilities"].values()), 100.0, places=2)

        # Community peer propagation
        cat_row = self.base_df[self.base_df["behaviour_category"] == "Catalyst"].iloc[0]
        obs_row = self.base_df[self.base_df["behaviour_category"] == "Observer"].iloc[0]
        s1 = {"student_id": "COMM_S1", **{f: str(obs_row[f]) for f in FEATURES}}
        s2 = {"student_id": "COMM_S2", **{f: str(cat_row[f]) for f in FEATURES}}
        s3 = {"student_id": "COMM_S3", **{f: str(cat_row[f]) for f in FEATURES}}

        base_res = self.runtime.predict(s1, [s1, s2, s3], [], "baseline")
        upd_res = self.runtime.predict(
            s1,
            [s1, s2, s3],
            [
                {"source": "COMM_S1", "target": "COMM_S2"},
                {"source_id": "COMM_S1", "target_id": "COMM_S3"},
            ],
            "updated",
        )
        self.assertEqual(upd_res["graph"]["community_edges"], 2)
        self.assertEqual(upd_res["graph"]["additional_edges"], 2)
        self.assertGreater(upd_res["probabilities"]["Catalyst"], base_res["probabilities"]["Catalyst"])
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
        self.assertEqual(len(expl["feature_group_attributions"]), 6)
        self.assertGreater(len(expl["top_feature_attributions"]), 0)
        self.assertIn("hop1_self_alpha", expl["learned_gates"])
        self.assertEqual(len(expl["neighbors"]), 1)

        summary = self.runtime.graph_summary(limit=50)
        self.assertEqual(summary["stats"]["nodes"], 600)
        self.assertEqual(summary["stats"]["edges"], 2802)
        self.assertEqual(summary["stats"]["label_source"], "ground_truth")
        self.assertEqual(
            summary["stats"]["class_distribution"],
            {"Catalyst": 189, "Collaborator": 183, "Observer": 228},
        )
        self.assertEqual(summary["sample_subgraph"]["node_count"], 50)

        bench = run_benchmarks(self.runtime, force=False)
        self.assertTrue(bench["evaluated"])
        self.assertEqual(bench["architecture"], "InductiveTwoHopGCN")
        self.assertEqual(bench["dataset"]["input_features"], 287)
        self.assertEqual(len(bench["models"]), 8)
        self.assertAlmostEqual(bench["models"][0]["val_accuracy"], 0.92, places=4)

    def test_fastapi_endpoints_direct(self):
        ml_main.runtime.load()
        health = ml_main.health()
        self.assertTrue(health["model_loaded"])
        self.assertTrue(health["base_dataset_present"])
        self.assertTrue(health["historical_predictions_present"])
        self.assertEqual(health["historical_prediction_count"], 300)
        self.assertEqual(health["layer_dimensions"], [287, 48, 48, 3])
        self.assertEqual(health["classes"], ["Catalyst", "Collaborator", "Observer"])

        info = ml_main.model_info()
        self.assertEqual(info["architecture"], "InductiveTwoHopGCN")
        self.assertEqual(info["feature_breakdown"]["total"], 287)

        hist = ml_main.historical_predictions(limit=10)
        self.assertEqual(len(hist["records"]), 10)
        self.assertEqual(hist["summary"]["total_records"], 300)

        row = self.base_df.iloc[0]
        req = ml_main.PredictRequest(
            student={"student_id": "API_TEST_S1", **{f: str(row[f]) for f in FEATURES}},
            community_students=[],
            edges=[],
            kind="baseline",
        )
        pred = ml_main.predict(req)
        self.assertIn(pred["predicted_category"], ["Catalyst", "Collaborator", "Observer"])
        self.assertAlmostEqual(sum(pred["probabilities"].values()), 100.0, places=2)


if __name__ == "__main__":
    unittest.main()
