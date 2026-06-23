"""
retrieval.py
-------------
Módulo de indexação e ranqueamento do sistema CBIR.

Implementa:
1. Indexação com FAISS (busca eficiente por similaridade)
2. Ranqueamento ponderado: similaridade visual (cosseno) + IoU espacial
3. Métricas de avaliação: Precision@K, Recall@K, mAP

O score final de ranqueamento é calculado como:
    score_final = α × sim_visual + (1 - α) × score_espacial

onde α é o peso da similaridade visual (padrão: 0.7).
"""

import numpy as np
import faiss
from typing import List, Tuple, Dict, Optional
import os
import cv2

# Importações locais
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.region_proposals import compute_iou, compute_spatial_score, BBox


class CBIRIndex:
    """
    Índice CBIR baseado em FAISS para busca eficiente por similaridade.

    O FAISS (Facebook AI Similarity Search) permite busca eficiente
    em espaços de alta dimensionalidade, sendo adequado para os vetores
    de 2048 dimensões da ResNet50.
    """

    def __init__(self, feature_dim: int = 2048, use_faiss: bool = True):
        """
        Inicializa o índice CBIR.

        Parâmetros
        ----------
        feature_dim : int
            Dimensionalidade dos vetores de características.
        use_faiss : bool
            Se True, usa FAISS para busca eficiente; caso contrário,
            usa busca por força bruta (mais lenta, mas sem dependência).
        """
        self.feature_dim = feature_dim
        self.use_faiss = use_faiss
        self.features = None
        self.metadata = []

        if use_faiss:
            # Índice FAISS para produto interno (equivalente a cosseno para
            # vetores normalizados)
            self.faiss_index = faiss.IndexFlatIP(feature_dim)
        else:
            self.faiss_index = None

    def build(
        self,
        features: np.ndarray,
        metadata: List[Dict],
    ) -> None:
        """
        Constrói o índice a partir de uma matriz de características.

        Parâmetros
        ----------
        features : np.ndarray
            Matriz de características com shape (N, feature_dim).
            Os vetores devem estar normalizados (norma L2 = 1).
        metadata : List[Dict]
            Lista de metadados para cada vetor indexado. Cada entrada deve
            conter pelo menos: 'doc_id', 'bbox', 'image_path'.
        """
        assert features.shape[1] == self.feature_dim, (
            f"Dimensão incorreta: esperado {self.feature_dim}, "
            f"recebido {features.shape[1]}"
        )

        self.features = features.astype(np.float32)
        self.metadata = metadata

        if self.use_faiss and self.faiss_index is not None:
            self.faiss_index.reset()
            self.faiss_index.add(self.features)

        print(f"  [OK] Índice construído com {len(features)} entradas.")

    def search_visual(
        self,
        query_feature: np.ndarray,
        top_k: int = 50,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Busca por similaridade visual (produto interno / cosseno).

        Parâmetros
        ----------
        query_feature : np.ndarray
            Vetor de características da query (1D, normalizado).
        top_k : int
            Número de resultados a retornar.

        Retorna
        -------
        Tuple[np.ndarray, np.ndarray]
            Tupla (scores, indices) dos top_k resultados mais similares.
        """
        query = query_feature.astype(np.float32).reshape(1, -1)

        # Normalizar query
        norm = np.linalg.norm(query)
        if norm > 0:
            query = query / norm

        if self.use_faiss and self.faiss_index is not None:
            scores, indices = self.faiss_index.search(query, min(top_k, len(self.metadata)))
            return scores[0], indices[0]
        else:
            # Busca por força bruta: produto interno
            scores = np.dot(self.features, query.T).flatten()
            indices = np.argsort(scores)[::-1][:top_k]
            return scores[indices], indices


class CBIRRanker:
    """
    Ranqueador CBIR que combina similaridade visual e score espacial (IoU).

    O ranqueamento final pondera dois critérios:
    - Similaridade visual: quão visualmente similar é a região candidata
      à query (baseado nos descritores CNN).
    - Score espacial: quão próxima é a posição da região candidata
      à posição esperada da query no documento (baseado em IoU).
    """

    def __init__(
        self,
        cbir_index: CBIRIndex,
        alpha: float = 0.7,
        spatial_weight: float = 0.3,
    ):
        """
        Inicializa o ranqueador.

        Parâmetros
        ----------
        cbir_index : CBIRIndex
            Índice CBIR já construído.
        alpha : float
            Peso da similaridade visual no score final (0.0 a 1.0).
            O peso do score espacial será (1 - alpha).
        spatial_weight : float
            Peso adicional para o componente espacial (IoU).
        """
        self.index = cbir_index
        self.alpha = alpha
        self.spatial_weight = 1.0 - alpha

    def rank(
        self,
        query_feature: np.ndarray,
        query_bbox: Optional[BBox] = None,
        top_k: int = 25,
        pre_filter_k: int = 100,
    ) -> List[Dict]:
        """
        Ranqueia os documentos mais relevantes para uma query.

        O processo de ranqueamento ocorre em duas etapas:
        1. Pré-filtragem: recupera os top pre_filter_k candidatos
           por similaridade visual usando FAISS.
        2. Re-ranqueamento: reordena os candidatos combinando
           similaridade visual com score espacial (IoU).

        Parâmetros
        ----------
        query_feature : np.ndarray
            Vetor de características da query.
        query_bbox : Optional[BBox]
            Bounding box da query no documento original (x, y, w, h).
            Se fornecido, o score espacial é calculado; caso contrário,
            apenas a similaridade visual é usada.
        top_k : int
            Número de resultados finais a retornar.
        pre_filter_k : int
            Número de candidatos na pré-filtragem visual.

        Retorna
        -------
        List[Dict]
            Lista de dicionários com os resultados ranqueados, contendo:
            - 'rank': posição no ranking
            - 'doc_id': identificador do documento
            - 'bbox': bounding box da região candidata
            - 'visual_score': score de similaridade visual
            - 'spatial_score': score espacial (IoU)
            - 'final_score': score final ponderado
            - 'image_path': caminho da imagem do documento
        """
        # Etapa 1: Pré-filtragem visual
        visual_scores, candidate_indices = self.index.search_visual(
            query_feature, top_k=pre_filter_k
        )

        results = []

        for i, idx in enumerate(candidate_indices):
            if idx < 0 or idx >= len(self.index.metadata):
                continue

            meta = self.index.metadata[idx]
            vis_score = float(visual_scores[i])

            # Etapa 2: Calcular score espacial
            spatial_score = 0.0
            if query_bbox is not None and "bbox" in meta:
                candidate_bbox = meta["bbox"]
                img_size = meta.get("image_size", (1000, 1000))

                spatial_score = compute_spatial_score(
                    candidate_bbox, query_bbox, img_size
                )

            # Score final ponderado
            if query_bbox is not None:
                final_score = (
                    self.alpha * vis_score +
                    self.spatial_weight * spatial_score
                )
            else:
                final_score = vis_score

            results.append({
                "rank": 0,  # será preenchido após ordenação
                "doc_id": meta.get("doc_id", "unknown"),
                "bbox": meta.get("bbox", (0, 0, 0, 0)),
                "visual_score": vis_score,
                "spatial_score": spatial_score,
                "iou": compute_iou(meta.get("bbox", (0, 0, 0, 0)),
                                   query_bbox) if query_bbox else 0.0,
                "final_score": final_score,
                "image_path": meta.get("image_path", ""),
                "category": meta.get("category", "unknown"),
            })

        # Ordenar por score final (decrescente)
        results.sort(key=lambda x: x["final_score"], reverse=True)

        # Remover duplicatas de documentos (manter apenas a melhor região por doc)
        seen_docs = {}
        unique_results = []
        for r in results:
            doc_id = r["doc_id"]
            if doc_id not in seen_docs:
                seen_docs[doc_id] = r
                unique_results.append(r)

        # Atribuir ranks
        for i, r in enumerate(unique_results[:top_k]):
            r["rank"] = i + 1

        return unique_results[:top_k]


def evaluate_retrieval(
    results: List[Dict],
    relevant_doc_id: str,
    k_values: List[int] = [1, 5, 10, 25],
) -> Dict:
    """
    Avalia a qualidade da recuperação usando métricas padrão.

    Parâmetros
    ----------
    results : List[Dict]
        Lista de resultados ranqueados.
    relevant_doc_id : str
        ID do documento relevante (ground truth).
    k_values : List[int]
        Valores de K para calcular Precision@K e Recall@K.

    Retorna
    -------
    Dict
        Dicionário com métricas de avaliação:
        - 'precision_at_k': dict com Precision@K para cada K
        - 'recall_at_k': dict com Recall@K para cada K
        - 'mrr': Mean Reciprocal Rank
        - 'found_at_rank': posição onde o documento relevante foi encontrado
    """
    # Verificar se o documento relevante está nos resultados
    found_at_rank = None
    for r in results:
        if r["doc_id"] == relevant_doc_id:
            found_at_rank = r["rank"]
            break

    # MRR (Mean Reciprocal Rank)
    mrr = 1.0 / found_at_rank if found_at_rank else 0.0

    # Precision@K e Recall@K
    precision_at_k = {}
    recall_at_k = {}

    for k in k_values:
        top_k_docs = [r["doc_id"] for r in results[:k]]
        relevant_in_top_k = sum(1 for d in top_k_docs if d == relevant_doc_id)

        precision_at_k[k] = relevant_in_top_k / k
        recall_at_k[k] = relevant_in_top_k  # 1 doc relevante no total

    return {
        "precision_at_k": precision_at_k,
        "recall_at_k": recall_at_k,
        "mrr": mrr,
        "found_at_rank": found_at_rank,
        "relevant_doc_id": relevant_doc_id,
    }


def print_results_table(results: List[Dict], query_id: str) -> None:
    """Imprime os resultados em formato tabular."""
    print(f"\n{'='*80}")
    print(f"Resultados para Query: {query_id}")
    print(f"{'='*80}")
    print(f"{'Rank':<6} {'Doc ID':<25} {'Categoria':<15} {'Vis.Score':<12} "
          f"{'Esp.Score':<12} {'IoU':<8} {'Final':<10}")
    print(f"{'-'*80}")

    for r in results:
        print(f"{r['rank']:<6} {r['doc_id']:<25} {r['category']:<15} "
              f"{r['visual_score']:<12.4f} {r['spatial_score']:<12.4f} "
              f"{r['iou']:<8.4f} {r['final_score']:<10.4f}")

    print(f"{'='*80}\n")
