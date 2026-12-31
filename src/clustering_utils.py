"""Utilidades reutilizables para agrupamiento semántico y resolución de entidades en títulos de productos."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from typing import Iterable

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import (
    adjusted_rand_score,
    completeness_score,
    homogeneity_score,
    normalized_mutual_info_score,
    v_measure_score,
)


def normalize_title(text: str) -> str:
    """Normaliza un título de producto para deduplicación y comparación léxica básica."""
    cleaned = unicodedata.normalize("NFKC", str(text or "")).lower().strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def split_by_cluster_id(
    cluster_ids: Iterable[object],
    test_ratio: float = 0.25,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Divide índices por `cluster_id` completos para evitar fuga de datos entre ajuste y prueba."""
    ids = np.asarray(list(cluster_ids))
    unique_ids = np.unique(ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_ids)

    n_test = max(1, int(round(len(unique_ids) * test_ratio))) if len(unique_ids) > 1 else 0
    test_clusters = set(unique_ids[:n_test])

    test_mask = np.isin(ids, list(test_clusters))
    idx_test = np.where(test_mask)[0]
    idx_tune = np.where(~test_mask)[0]
    return idx_tune, idx_test


def cosine_threshold_clusters(
    embeddings: np.ndarray,
    threshold: float = 0.85,
    block_size: int = 1024,
) -> np.ndarray:
    """Agrupa vectores normalizados L2 conectando pares con similitud coseno >= threshold."""
    emb = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb = emb / norms

    n = emb.shape[0]
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []

    for start in range(0, n, block_size):
        end = min(n, start + block_size)
        sims = emb[start:end] @ emb.T
        r_idx, c_idx = np.where(sims >= threshold)
        global_r = r_idx + start
        keep = global_r < c_idx
        if np.any(keep):
            rows.append(global_r[keep])
            cols.append(c_idx[keep])

    if rows:
        rr = np.concatenate(rows)
        cc = np.concatenate(cols)
        data = np.ones(rr.shape[0], dtype=np.int8)
        graph = csr_matrix((data, (rr, cc)), shape=(n, n))
    else:
        graph = csr_matrix((n, n), dtype=np.int8)

    _, labels = connected_components(graph, directed=False)
    return labels


def cluster_purity(y_true: Iterable[object], y_pred: Iterable[int]) -> float:
    """Calcula la pureza ponderada de los clusters ignorando etiquetas de ruido (-1)."""
    yt = np.asarray(list(y_true))
    yp = np.asarray(list(y_pred))
    valid = yp != -1
    if not np.any(valid):
        return 0.0

    groups: dict[int, list[object]] = defaultdict(list)
    for label_true, label_pred in zip(yt[valid], yp[valid]):
        groups[int(label_pred)].append(label_true)

    correct = 0
    for members in groups.values():
        _, counts = np.unique(members, return_counts=True)
        correct += int(counts.max())
    return correct / int(np.sum(valid))


def evaluate_clustering(
    y_true: Iterable[object],
    y_pred: Iterable[int],
    include_noise: bool = False,
) -> dict[str, float]:
    """Devuelve métricas estándar de evaluación externa de clustering."""
    yt = np.asarray(list(y_true))
    yp = np.asarray(list(y_pred))
    if not include_noise:
        mask = yp != -1
        yt, yp = yt[mask], yp[mask]
    if len(yt) == 0:
        return {"ari": 0.0, "nmi": 0.0, "homogeneity": 0.0, "completeness": 0.0, "v_measure": 0.0, "purity": 0.0}

    return {
        "ari": float(adjusted_rand_score(yt, yp)),
        "nmi": float(normalized_mutual_info_score(yt, yp)),
        "homogeneity": float(homogeneity_score(yt, yp)),
        "completeness": float(completeness_score(yt, yp)),
        "v_measure": float(v_measure_score(yt, yp)),
        "purity": float(cluster_purity(yt, yp)),
    }
