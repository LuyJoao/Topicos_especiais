"""
cbir_pipeline.py
-----------------
Pipeline principal do sistema CBIR para o dataset Tobacco-800.

Fluxo de execução:
1. Gerar dataset sintético (se não houver imagens reais)
2. Gerar regiões candidatas para os 25 documentos
3. Extrair descritores ResNet50 de cada região candidata
4. Construir índice FAISS
5. Para cada query, ranquear documentos por (similaridade visual + IoU)
6. Avaliar e visualizar os resultados

Uso:
    python cbir_pipeline.py [--real-data] [--data-dir PATH]

Argumentos:
    --real-data    Usar imagens reais do Tobacco-800 em vez do dataset sintético
    --data-dir     Caminho para o diretório com as imagens reais
"""

import os
import sys
import json
import argparse
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from tqdm import tqdm
from typing import List, Dict, Tuple, Optional

# Adicionar diretório raiz ao path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from src.utils.generate_synthetic_dataset import (
    generate_dataset,
    DOCUMENT_CATEGORIES_MAP,
    QUERY_DEFINITIONS,
)
from src.models.region_proposals import (
    generate_region_proposals,
    visualize_proposals,
    compute_iou,
    BBox,
)
from src.features.feature_extractor import (
    ResNet50Extractor,
    extract_region_features,
    save_index,
    load_index,
)
from src.models.retrieval import (
    CBIRIndex,
    CBIRRanker,
    evaluate_retrieval,
    print_results_table,
)


# ============================================================
# Configurações do Pipeline
# ============================================================
CONFIG = {
    "max_regions_per_doc": 80,     # Máximo de regiões candidatas por documento
    "min_region_area": 500,         # Área mínima das regiões (pixels²)
    "feature_dim": 2048,            # Dimensão dos descritores ResNet50
    "alpha": 0.7,                   # Peso da similaridade visual no ranking
    "top_k_results": 10,            # Número de resultados a exibir
    "pre_filter_k": 50,             # Candidatos na pré-filtragem visual
    "batch_size": 8,                # Tamanho do lote para extração de features
    "index_file": "cbir_index.pkl", # Nome do arquivo de índice
}


def load_query_metadata(queries_dir: str) -> Dict:
    """
    Carrega os metadados das queries (bounding boxes de origem).

    Para o dataset real, esses metadados devem ser fornecidos manualmente
    ou extraídos do groundtruth XML do Tobacco-800.
    """
    # Usar metadados das queries sintéticas como referência
    metadata = {}
    for query_id, info in QUERY_DEFINITIONS.items():
        query_path = os.path.join(queries_dir, f"{query_id}.png")
        if os.path.exists(query_path):
            metadata[query_id] = info
    return metadata


def step1_generate_data(data_dir: str, use_real_data: bool = False) -> Dict:
    """
    Passo 1: Preparar o dataset.

    Se use_real_data=False, gera um dataset sintético.
    Se use_real_data=True, verifica se as imagens reais estão disponíveis.
    """
    raw_dir = os.path.join(data_dir, "raw")
    queries_dir = os.path.join(data_dir, "queries")

    if use_real_data:
        print("\n[PASSO 1] Verificando dataset real do Tobacco-800...")
        images = [f for f in os.listdir(raw_dir)
                  if f.lower().endswith((".png", ".jpg", ".tif", ".tiff"))]
        queries = [f for f in os.listdir(queries_dir)
                   if f.lower().endswith((".png", ".jpg", ".tif", ".tiff"))]

        if len(images) < 25:
            print(f"  [AVISO] Apenas {len(images)} imagens encontradas em {raw_dir}.")
            print("  Gerando dataset sintético como fallback...")
            use_real_data = False
        else:
            print(f"  [OK] {len(images)} documentos e {len(queries)} queries encontrados.")
            return load_query_metadata(queries_dir)

    if not use_real_data:
        print("\n[PASSO 1] Gerando dataset sintético inspirado no Tobacco-800...")
        query_metadata = generate_dataset(raw_dir, queries_dir)
        return query_metadata

    return {}


def step2_generate_proposals(
    raw_dir: str,
    results_dir: str,
    max_regions: int = 80,
) -> Dict[str, List[BBox]]:
    """
    Passo 2: Gerar regiões candidatas para todos os documentos.

    Usa Selective Search para propor regiões que podem conter
    elementos visuais relevantes (assinaturas, logotipos, etc.).
    """
    print("\n[PASSO 2] Gerando regiões candidatas (Selective Search)...")

    proposals_dir = os.path.join(results_dir, "proposals")
    os.makedirs(proposals_dir, exist_ok=True)

    all_proposals = {}
    image_files = sorted([
        f for f in os.listdir(raw_dir)
        if f.lower().endswith((".png", ".jpg", ".tif", ".tiff"))
    ])

    for img_file in tqdm(image_files, desc="  Gerando regiões"):
        doc_id = os.path.splitext(img_file)[0]
        img_path = os.path.join(raw_dir, img_file)

        try:
            image, regions = generate_region_proposals(
                img_path,
                method="selective_search",
                max_regions=max_regions,
                min_area=CONFIG["min_region_area"],
            )

            all_proposals[doc_id] = {
                "regions": regions,
                "image_path": img_path,
                "image_size": (image.shape[1], image.shape[0]),
            }

            # Visualizar primeiros 3 documentos
            if len(all_proposals) <= 3:
                vis_path = os.path.join(proposals_dir, f"{doc_id}_proposals.png")
                visualize_proposals(image, regions, vis_path, max_display=20)

        except Exception as e:
            print(f"  [ERRO] {doc_id}: {e}")
            continue

    print(f"  [OK] Regiões geradas para {len(all_proposals)} documentos.")
    return all_proposals


def step3_extract_and_index(
    all_proposals: Dict,
    index_path: str,
    batch_size: int = 8,
) -> Tuple[CBIRIndex, List[Dict]]:
    """
    Passo 3: Extrair descritores e construir o índice FAISS.

    Para cada região candidata de cada documento, extrai um vetor
    de características ResNet50 e adiciona ao índice.
    """
    print("\n[PASSO 3] Extraindo descritores e indexando...")

    # Verificar se índice já existe
    if os.path.exists(index_path):
        print(f"  [INFO] Índice existente encontrado: {index_path}")
        features, metadata = load_index(index_path)
        cbir_index = CBIRIndex(feature_dim=features.shape[1])
        cbir_index.build(features, metadata)
        return cbir_index, metadata

    # Inicializar extrator ResNet50
    extractor = ResNet50Extractor(device="cpu")

    all_features = []
    all_metadata = []

    for doc_id, doc_info in tqdm(all_proposals.items(), desc="  Extraindo features"):
        regions = doc_info["regions"]
        img_path = doc_info["image_path"]
        img_size = doc_info["image_size"]

        if not regions:
            continue

        # Carregar imagem
        image = cv2.imread(img_path)
        if image is None:
            continue

        # Extrair características de todas as regiões
        features = extract_region_features(
            image, regions, extractor, batch_size=batch_size
        )

        # Criar metadados para cada região
        category = DOCUMENT_CATEGORIES_MAP.get(doc_id, "unknown")
        for i, (bbox, feat) in enumerate(zip(regions, features)):
            # Filtrar regiões com features zeradas (inválidas)
            if np.sum(feat) == 0:
                continue

            all_features.append(feat)
            all_metadata.append({
                "doc_id": doc_id,
                "region_id": i,
                "bbox": bbox,
                "image_path": img_path,
                "image_size": img_size,
                "category": category,
            })

    if not all_features:
        raise ValueError("Nenhuma feature extraída. Verifique as imagens.")

    # Construir matriz de features
    features_matrix = np.vstack(all_features).astype(np.float32)
    print(f"  [OK] {len(all_features)} regiões indexadas, dim={features_matrix.shape[1]}")

    # Salvar índice
    save_index(features_matrix, all_metadata, index_path)

    # Construir índice FAISS
    cbir_index = CBIRIndex(feature_dim=features_matrix.shape[1])
    cbir_index.build(features_matrix, all_metadata)

    return cbir_index, all_metadata


def step4_query_and_rank(
    queries_dir: str,
    query_metadata: Dict,
    cbir_index: CBIRIndex,
    results_dir: str,
) -> Dict[str, List[Dict]]:
    """
    Passo 4: Processar queries e ranquear resultados.

    Para cada query, extrai o descritor e ranqueia os documentos
    combinando similaridade visual (α=0.7) e score espacial IoU (1-α=0.3).
    """
    print("\n[PASSO 4] Processando queries e ranqueando resultados...")

    extractor = ResNet50Extractor(device="cpu")
    ranker = CBIRRanker(cbir_index, alpha=CONFIG["alpha"])

    query_results = {}
    all_metrics = []

    query_files = sorted([
        f for f in os.listdir(queries_dir)
        if f.lower().endswith((".png", ".jpg", ".tif", ".tiff"))
    ])

    for query_file in query_files:
        query_id = os.path.splitext(query_file)[0]
        query_path = os.path.join(queries_dir, query_file)

        print(f"\n  Processando: {query_id}")

        # Carregar e extrair features da query
        query_img = cv2.imread(query_path)
        if query_img is None:
            print(f"  [ERRO] Não foi possível carregar: {query_path}")
            continue

        query_feature = extractor.extract(query_img)

        # Obter bounding box da query (se disponível)
        query_bbox = None
        relevant_doc = None
        if query_id in query_metadata:
            meta = query_metadata[query_id]
            query_bbox = meta.get("bbox")
            # Suporta tanto 'source' quanto 'source_doc'
            relevant_doc = meta.get("source") or meta.get("source_doc")

        # Ranquear documentos
        results = ranker.rank(
            query_feature,
            query_bbox=query_bbox,
            top_k=CONFIG["top_k_results"],
            pre_filter_k=CONFIG["pre_filter_k"],
        )

        query_results[query_id] = results
        print_results_table(results, query_id)

        # Avaliar se o documento relevante é conhecido
        if relevant_doc:
            metrics = evaluate_retrieval(results, relevant_doc)
            all_metrics.append(metrics)
            print(f"  Ground Truth: {relevant_doc}")
            print(f"  Encontrado na posição: {metrics['found_at_rank']}")
            print(f"  MRR: {metrics['mrr']:.4f}")
            print(f"  Precision@1: {metrics['precision_at_k'].get(1, 0):.4f}")
            print(f"  Precision@5: {metrics['precision_at_k'].get(5, 0):.4f}")

    # Calcular métricas globais
    if all_metrics:
        mean_mrr = np.mean([m["mrr"] for m in all_metrics])
        mean_p1 = np.mean([m["precision_at_k"].get(1, 0) for m in all_metrics])
        mean_p5 = np.mean([m["precision_at_k"].get(5, 0) for m in all_metrics])
        mean_p10 = np.mean([m["precision_at_k"].get(10, 0) for m in all_metrics])

        print(f"\n{'='*60}")
        print("MÉTRICAS GLOBAIS (média sobre todas as queries)")
        print(f"{'='*60}")
        print(f"  Mean Reciprocal Rank (MRR):  {mean_mrr:.4f}")
        print(f"  Mean Precision@1:            {mean_p1:.4f}")
        print(f"  Mean Precision@5:            {mean_p5:.4f}")
        print(f"  Mean Precision@10:           {mean_p10:.4f}")
        print(f"{'='*60}")

        # Salvar métricas em JSON
        metrics_path = os.path.join(results_dir, "metrics.json")
        with open(metrics_path, "w") as f:
            json.dump({
                "mean_mrr": float(mean_mrr),
                "mean_precision_at_1": float(mean_p1),
                "mean_precision_at_5": float(mean_p5),
                "mean_precision_at_10": float(mean_p10),
                "per_query": all_metrics,
            }, f, indent=2)
        print(f"\n  [OK] Métricas salvas em: {metrics_path}")

    return query_results


def step5_visualize_results(
    queries_dir: str,
    query_results: Dict[str, List[Dict]],
    query_metadata: Dict,
    results_dir: str,
) -> None:
    """
    Passo 5: Visualizar os resultados do ranqueamento.

    Gera imagens mostrando a query e os documentos recuperados,
    com destaque para as regiões candidatas mais similares.
    """
    print("\n[PASSO 5] Gerando visualizações dos resultados...")

    vis_dir = os.path.join(results_dir, "visualizations")
    os.makedirs(vis_dir, exist_ok=True)

    for query_id, results in query_results.items():
        if not results:
            continue

        query_path = os.path.join(queries_dir, f"{query_id}.png")
        if not os.path.exists(query_path):
            continue

        query_img = cv2.imread(query_path)
        query_rgb = cv2.cvtColor(query_img, cv2.COLOR_BGR2RGB)

        # Número de resultados a exibir
        n_show = min(5, len(results))
        fig, axes = plt.subplots(1, n_show + 1, figsize=(4 * (n_show + 1), 5))

        # Exibir query
        axes[0].imshow(query_rgb)
        axes[0].set_title(f"QUERY\n{query_id}", fontsize=8, fontweight="bold",
                          color="blue")
        axes[0].axis("off")

        # Exibir resultados
        for i, result in enumerate(results[:n_show]):
            ax = axes[i + 1]
            doc_img = cv2.imread(result["image_path"])

            if doc_img is None:
                ax.text(0.5, 0.5, "Imagem\nnão\nencontrada",
                        ha="center", va="center", transform=ax.transAxes)
                ax.axis("off")
                continue

            doc_rgb = cv2.cvtColor(doc_img, cv2.COLOR_BGR2RGB)

            # Recortar a região candidata para exibição
            x, y, w, h = result["bbox"]
            x = max(0, x)
            y = max(0, y)
            x2 = min(doc_rgb.shape[1], x + w)
            y2 = min(doc_rgb.shape[0], y + h)

            if x2 > x and y2 > y:
                region_img = doc_rgb[y:y2, x:x2]
                ax.imshow(region_img)
            else:
                ax.imshow(doc_rgb)

            # Cor do título: verde se for o documento correto
            meta = query_metadata.get(query_id, {})
            correct_doc = meta.get("source", "")
            title_color = "green" if result["doc_id"] == correct_doc else "black"

            ax.set_title(
                f"#{result['rank']} {result['doc_id']}\n"
                f"Vis:{result['visual_score']:.3f} "
                f"IoU:{result['iou']:.3f}\n"
                f"Final:{result['final_score']:.3f}",
                fontsize=7,
                color=title_color,
            )
            ax.axis("off")

        plt.suptitle(
            f"CBIR - Tobacco-800 | Query: {query_id}\n"
            f"α={CONFIG['alpha']} (visual) + {1-CONFIG['alpha']:.1f} (espacial/IoU)",
            fontsize=10,
            fontweight="bold",
        )
        plt.tight_layout()

        vis_path = os.path.join(vis_dir, f"{query_id}_results.png")
        plt.savefig(vis_path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"  [OK] Visualização salva: {vis_path}")

    # Gerar gráfico de scores comparativo
    _plot_score_comparison(query_results, vis_dir, query_metadata)


def _plot_score_comparison(
    query_results: Dict[str, List[Dict]],
    vis_dir: str,
    query_metadata: Dict,
) -> None:
    """Gera gráfico comparativo de scores visuais vs. espaciais."""
    fig, axes = plt.subplots(len(query_results), 1,
                              figsize=(10, 4 * len(query_results)))

    if len(query_results) == 1:
        axes = [axes]

    for ax, (query_id, results) in zip(axes, query_results.items()):
        if not results:
            continue

        doc_ids = [r["doc_id"] for r in results]
        vis_scores = [r["visual_score"] for r in results]
        spatial_scores = [r["spatial_score"] for r in results]
        final_scores = [r["final_score"] for r in results]

        x = np.arange(len(doc_ids))
        width = 0.25

        bars1 = ax.bar(x - width, vis_scores, width, label="Visual (CNN)",
                       color="steelblue", alpha=0.8)
        bars2 = ax.bar(x, spatial_scores, width, label="Espacial (IoU)",
                       color="darkorange", alpha=0.8)
        bars3 = ax.bar(x + width, final_scores, width, label="Final Ponderado",
                       color="green", alpha=0.8)

        # Destacar o documento correto
        meta_q = query_metadata.get(query_id, {})
        correct_doc = meta_q.get("source") or meta_q.get("source_doc", "")
        for i, doc_id in enumerate(doc_ids):
            if doc_id == correct_doc:
                ax.axvspan(i - 0.5, i + 0.5, alpha=0.1, color="gold",
                           label="Doc. Correto")
                break

        ax.set_xlabel("Documentos Recuperados")
        ax.set_ylabel("Score")
        ax.set_title(f"Scores por Componente - {query_id}")
        ax.set_xticks(x)
        ax.set_xticklabels(doc_ids, rotation=45, ha="right", fontsize=8)
        ax.legend(loc="upper right", fontsize=8)
        ax.set_ylim(0, 1.1)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(vis_dir, "score_comparison.png")
    plt.savefig(plot_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [OK] Gráfico comparativo salvo: {plot_path}")


def main():
    """Função principal do pipeline CBIR."""
    parser = argparse.ArgumentParser(
        description="Sistema CBIR para o dataset Tobacco-800"
    )
    parser.add_argument("--real-data", action="store_true",
                        help="Usar imagens reais do Tobacco-800")
    parser.add_argument("--data-dir", type=str,
                        default=os.path.join(BASE_DIR, "data"),
                        help="Diretório com os dados")
    parser.add_argument("--results-dir", type=str,
                        default=os.path.join(BASE_DIR, "results"),
                        help="Diretório para salvar resultados")
    args = parser.parse_args()

    data_dir = args.data_dir
    results_dir = args.results_dir
    os.makedirs(results_dir, exist_ok=True)

    raw_dir = os.path.join(data_dir, "raw")
    queries_dir = os.path.join(data_dir, "queries")
    index_path = os.path.join(results_dir, CONFIG["index_file"])

    print("=" * 60)
    print("SISTEMA CBIR - TOBACCO-800")
    print("=" * 60)
    print(f"  Dados:     {data_dir}")
    print(f"  Resultados: {results_dir}")
    print(f"  Alpha (visual): {CONFIG['alpha']}")
    print(f"  Max regiões/doc: {CONFIG['max_regions_per_doc']}")

    # Passo 1: Preparar dados
    query_metadata = step1_generate_data(data_dir, args.real_data)

    # Passo 2: Gerar regiões candidatas
    all_proposals = step2_generate_proposals(
        raw_dir, results_dir,
        max_regions=CONFIG["max_regions_per_doc"]
    )

    # Passo 3: Extrair descritores e indexar
    cbir_index, all_metadata = step3_extract_and_index(
        all_proposals, index_path,
        batch_size=CONFIG["batch_size"]
    )

    # Passo 4: Processar queries e ranquear
    query_results = step4_query_and_rank(
        queries_dir, query_metadata, cbir_index, results_dir
    )

    # Passo 5: Visualizar resultados
    step5_visualize_results(
        queries_dir, query_results, query_metadata, results_dir
    )

    print("\n" + "=" * 60)
    print("Pipeline CBIR concluído com sucesso!")
    print(f"Resultados disponíveis em: {results_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
