"""Pruebas unitarias para las utilidades de agrupamiento semántico y anti-leakage."""

import unittest

import numpy as np

from src.clustering_utils import (
    cluster_purity,
    cosine_threshold_clusters,
    evaluate_clustering,
    normalize_title,
    split_by_cluster_id,
)


class TestClusteringUtils(unittest.TestCase):
    def test_normalize_title(self):
        self.assertEqual(normalize_title("  Samsung   Galaxy\tS24  "), "samsung galaxy s24")

    def test_split_by_cluster_id_has_zero_leakage(self):
        cluster_ids = [10, 10, 20, 20, 30, 30, 40, 40, 50, 60, 70, 80]
        tune_idx, test_idx = split_by_cluster_id(cluster_ids, test_ratio=0.25, seed=42)

        tune_clusters = {cluster_ids[i] for i in tune_idx}
        test_clusters = {cluster_ids[i] for i in test_idx}
        self.assertEqual(len(tune_idx) + len(test_idx), len(cluster_ids))
        self.assertEqual(tune_clusters & test_clusters, set())

    def test_cosine_threshold_clusters_groups_similar_vectors(self):
        emb = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.98, 0.1, 0.0],
                [0.0, 1.0, 0.0],
                [0.05, 0.99, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        labels = cosine_threshold_clusters(emb, threshold=0.90, block_size=2)
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[2], labels[3])
        self.assertNotEqual(labels[0], labels[2])
        self.assertNotEqual(labels[0], labels[4])
        self.assertEqual(len(set(labels)), 3)

    def test_cluster_purity_and_evaluate_clustering(self):
        y_true = ["A", "A", "B", "B", "C"]
        y_pred = [0, 0, 1, 1, -1]
        self.assertAlmostEqual(cluster_purity(y_true, y_pred), 1.0, places=6)

        metrics = evaluate_clustering(y_true, y_pred, include_noise=False)
        self.assertAlmostEqual(metrics["ari"], 1.0, places=6)
        self.assertAlmostEqual(metrics["nmi"], 1.0, places=6)
        self.assertAlmostEqual(metrics["v_measure"], 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
