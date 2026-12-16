import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import main as ml_main
from app.graph_engine import GraphRuntime, normalized_adjacency


class TestSocialInfluenceGNN(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = GraphRuntime()
        cls.runtime.load()
        cls.base_df = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "base_students.csv")
        cls.hist_df = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "historical_predictions.csv")

    def test_checkpoint_loaded_and_shapes(self):
        self.assertIsNone(self.runtime.load_error)
        self.assertIsNotNone(self.runtime.model)
        self.assertEqual(len(self.runtime.base_ids), 600)
        self.assertEqual(len(self.runtime.base_edges), 3117)
        self.assertEqual(self.runtime.base_x.shape, (600, 512))
        self.assertEqual(self.runtime.class_names, ["good", "bad", "average"])

    def test_normalized_adjacency_properties(self):
        ids = ["A", "B", "C"]
        edges = [{"source_id": "A", "target_id": "B"}, {"source_id": "A", "target_id": "A"}]
        adj = normalized_adjacency(ids, edges)
        self.assertEqual(adj.shape, (3, 3))
        np.testing.assert_allclose(adj, adj.T, atol=1e-6)
        self.assertAlmostEqual(float(adj[2, 2]), 1.0, places=5)  # isolated node keeps self-loop=1.0
        self.assertAlmostEqual(float(adj[0, 1]), 0.5, places=5)

    def test_reproduces_historical_predictions(self):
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
        preds = [self.runtime.class_names[int(np.argmax(p))] for p in probs]
        matches = sum(a == b for a, b in zip(preds, self.hist_df["predicted_class"]))
        self.assertEqual(matches, 600)

    def test_community_graph_propagates_between_peers(self):
        good_row = self.base_df[self.base_df["personality"] == "good"].iloc[0]
        bad_row = self.base_df[self.base_df["personality"] == "bad"].iloc[0]
        features = [
            "content_engagement_rate",
            "discussion_participation",
            "knowledge_sharing_frequency",
            "content_creation_rate",
            "interaction_diversity",
            "learning_activity",
        ]
        s1 = {"student_id": "COMM_S1", **{f: str(bad_row[f]) for f in features}}
        s2 = {"student_id": "COMM_S2", **{f: str(good_row[f]) for f in features}}
        s3 = {"student_id": "COMM_S3", **{f: str(good_row[f]) for f in features}}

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
        self.assertGreater(upd_res["probabilities"]["good"], base_res["probabilities"]["good"])
        self.assertAlmostEqual(sum(upd_res["probabilities"].values()), 100.0, places=2)

    def test_explain_and_graph_summary(self):
        row = self.base_df.iloc[0]
        features = [
            "content_engagement_rate",
            "discussion_participation",
            "knowledge_sharing_frequency",
            "content_creation_rate",
            "interaction_diversity",
            "learning_activity",
        ]
        s1 = {"student_id": "EXPL_S1", **{f: str(row[f]) for f in features}}
        s2 = {"student_id": "EXPL_S2", **{f: str(self.base_df.iloc[1][f]) for f in features}}
        expl = self.runtime.explain(
            s1,
            [s1, s2],
            [{"source_id": "EXPL_S1", "target_id": "EXPL_S2"}],
            "updated",
        )
        self.assertIn("top_tfidf_attributions", expl)
        self.assertGreater(len(expl["top_tfidf_attributions"]), 0)
        self.assertEqual(len(expl["neighbors"]), 1)

        summary = self.runtime.graph_summary(limit=50)
        self.assertEqual(summary["stats"]["nodes"], 600)
        self.assertEqual(summary["stats"]["edges"], 3117)
        self.assertEqual(summary["sample_subgraph"]["node_count"], 50)

    def test_fastapi_endpoints_direct(self):
        ml_main.runtime.load()
        health = ml_main.health()
        self.assertTrue(health["model_loaded"])
        self.assertTrue(health["base_dataset_present"])


if __name__ == "__main__":
    unittest.main()
