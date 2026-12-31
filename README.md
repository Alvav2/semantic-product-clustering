# Semantic Product Clustering & Entity Resolution

Estudio aplicado de **categorización automática** y **detección de productos duplicados** (*entity resolution*) sobre **30,993 títulos únicos de e-commerce** utilizando embeddings densos de **Sentence-BERT (`all-MiniLM-L6-v2`)**, similitud coseno en grafos, **K-Means**, **DBSCAN** y visualización dimensional con **PCA / UMAP**, con partición estricta libre de fuga de datos (*data leakage*).

[![Python CI](https://github.com/Alvav2/semantic-product-clustering/actions/workflows/python-ci.yml/badge.svg)](https://github.com/Alvav2/semantic-product-clustering/actions/workflows/python-ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## Problema y enfoque metodológico

En catálogos multi-tienda, un mismo producto aparece redactado de formas distintas según el vendedor (*"Moto G6 32GB"* vs *"Motorola Moto G6 Dual SIM"*). El proyecto evalúa dos tareas distintas sobre el mismo espacio vectorial de 384 dimensiones normalizado L2:

1. **Tarea 1 — Categorización macro (10 categorías):** ¿qué algoritmo recupera mejor familias generales de producto?
2. **Tarea 2 — Resolución de duplicados (`cluster_id`):** ¿qué algoritmo agrupa ofertas equivalentes sin mezclar variantes distintas?

**Prevención de fuga de datos:** la partición `tune` / `test` (`8,003` ofertas / `3,320` productos en prueba) se realiza por **`cluster_id` completos**, garantizando intersección cero entre productos de ajuste y de evaluación.

---

## Resultados verificables

### Dataset completo (`30,993` títulos únicos · `12,885` productos · `10` categorías)

| Método | Objetivo evaluado | ARI | NMI / V-measure | Pureza | Observaciones |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **K-Means (`k=10`)** | Categoría real | **`0.594`** | **`0.730`** | **`0.746`** | Silhouette coseno: `0.286` |
| **DBSCAN (`eps=0.10, min_samples=2`, coseno)** | Producto (`cluster_id`) | `0.006` | **`0.820`** | — | `3,112` grupos · `71.3 %` agrupado (`28.7 %` ruido) · Homog. `0.756` / Compl. `0.896` |
| **Umbral coseno + grafo (`connected_components`)** | Producto (`cluster_id`) | `0.002` | `0.747` | — | `9,266` grupos (sujeto a encadenamiento transitivo) |

### Muestra de prueba independiente (`8,003` ofertas · `3,320` productos)

- **Categorías (10 clases):** `K-Means (k=10)` alcanza **`ARI = 0.606`** y **`V-measure = 0.734`**.
- **Duplicados:** `DBSCAN` alcanza **`ARI = 0.092`** frente a `K-Means (k=10)` (`0.005`) y `K-Means (k=3320)` (`0.145`, referencia con `k` exacto conocido).
- **Visualización:** PCA 2D retiene solo **`18.0 %`** de la varianza; **UMAP** separa nítidamente las 10 categorías.
- **Análisis de errores:** los fallos más frecuentes ocurren entre variantes con alta superposición léxica (p. ej. `Moto G6` vs `Moto G6 Play`), donde un embedding genérico sin *fine-tuning* de atributos numéricos/sufijos confunde ambos modelos.

---

## Visualizaciones del experimento

### Comparativa entre tareas (Categorías vs Duplicados)
![Comparación entre algoritmos](assets/algorithm_comparison.png)

### Proyección PCA vs UMAP coloreada por categoría real y K-Means
![PCA vs UMAP](assets/pca_vs_umap_kmeans.png)

### Agrupamiento por densidad (DBSCAN sobre proyección UMAP)
![DBSCAN clusters y ruido](assets/dbscan_clusters_umap.png)

---

## Estructura del repositorio

```text
semantic-product-clustering/
├── .github/workflows/python-ci.yml        # CI automático (unittest en Python 3.12)
├── assets/                                # Gráficas exportadas del experimento
│   ├── algorithm_comparison.png
│   ├── dbscan_clusters_umap.png
│   ├── dataset_distribution.png
│   └── pca_vs_umap_kmeans.png
├── notebooks/
│   └── semantic_product_clustering.ipynb  # Notebook completo reproducible
├── src/
│   └── clustering_utils.py                # Utilidades reutilizables (anti-leakage, grafo coseno, métricas)
├── tests/
│   └── test_clustering.py                 # Pruebas unitarias de utilidades
├── requirements.txt
└── LICENSE
```

## Instalación y pruebas

```bash
git clone https://github.com/Alvav2/semantic-product-clustering.git
cd semantic-product-clustering
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Ejecutar pruebas unitarias de utilidades
python -m unittest discover -s tests -v
```

Para reproducir el análisis completo, abre `notebooks/semantic_product_clustering.ipynb` (descarga automáticamente el dataset público desde UCI con `ucimlrepo`).

## Fuente de datos y atribución

Dataset: **PriceRunner Product Classification and Clustering** (UCI Machine Learning Repository), licenciado bajo **CC BY 4.0**.  
Cita: *Akritidis, L. (2020). Product Classification and Clustering. UCI Machine Learning Repository.*

## Licencia

El código de este repositorio se distribuye bajo licencia [MIT](LICENSE).
