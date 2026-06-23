"""
region_proposals.py
--------------------
Módulo de geração de regiões candidatas (Region Proposals) para o sistema CBIR.

Implementa dois métodos:
1. Selective Search (via OpenCV) - método principal
2. Grid-based Sliding Window - método alternativo/fallback

Para o dataset Tobacco-800, as regiões candidatas representam possíveis
localizações de assinaturas, logotipos, carimbos e outros elementos visuais.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
import os


# Tipo para bounding box: (x, y, w, h)
BBox = Tuple[int, int, int, int]


def selective_search(
    image: np.ndarray,
    mode: str = "fast",
    max_regions: int = 200,
    min_area: int = 500,
    max_area_ratio: float = 0.5,
) -> List[BBox]:
    """
    Gera regiões candidatas usando o algoritmo Selective Search.

    O Selective Search combina estratégias de segmentação baseadas em cor,
    textura, tamanho e forma para propor regiões que provavelmente contêm
    objetos de interesse.

    Parâmetros
    ----------
    image : np.ndarray
        Imagem de entrada em formato BGR (OpenCV).
    mode : str
        Modo de operação: 'fast' (mais rápido, menos regiões) ou
        'quality' (mais lento, mais regiões).
    max_regions : int
        Número máximo de regiões a retornar.
    min_area : int
        Área mínima (em pixels²) para filtrar regiões muito pequenas.
    max_area_ratio : float
        Proporção máxima da área da imagem para filtrar regiões muito grandes.

    Retorna
    -------
    List[BBox]
        Lista de bounding boxes no formato (x, y, w, h).
    """
    # Criar objeto Selective Search
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(image)

    if mode == "fast":
        ss.switchToSelectiveSearchFast()
    else:
        ss.switchToSelectiveSearchQuality()

    # Executar Selective Search
    rects = ss.process()

    img_area = image.shape[0] * image.shape[1]
    max_area = img_area * max_area_ratio

    # Filtrar regiões por tamanho
    filtered = []
    for (x, y, w, h) in rects:
        area = w * h
        if min_area <= area <= max_area:
            filtered.append((int(x), int(y), int(w), int(h)))
        if len(filtered) >= max_regions:
            break

    return filtered


def sliding_window(
    image: np.ndarray,
    window_sizes: List[Tuple[int, int]] = None,
    stride: int = 50,
    max_regions: int = 200,
) -> List[BBox]:
    """
    Gera regiões candidatas usando uma janela deslizante em múltiplas escalas.

    Este método é usado como fallback quando o Selective Search não está
    disponível ou para garantir cobertura uniforme da imagem.

    Parâmetros
    ----------
    image : np.ndarray
        Imagem de entrada.
    window_sizes : List[Tuple[int, int]]
        Lista de tamanhos de janela (largura, altura). Se None, usa padrões.
    stride : int
        Passo da janela deslizante em pixels.
    max_regions : int
        Número máximo de regiões a retornar.

    Retorna
    -------
    List[BBox]
        Lista de bounding boxes no formato (x, y, w, h).
    """
    h, w = image.shape[:2]

    if window_sizes is None:
        # Tamanhos de janela adaptados ao tamanho da imagem
        window_sizes = [
            (w // 4, h // 4),
            (w // 3, h // 3),
            (w // 2, h // 2),
            (w // 5, h // 6),
            (w // 6, h // 5),
        ]

    regions = []
    for (win_w, win_h) in window_sizes:
        if win_w <= 0 or win_h <= 0:
            continue
        for y in range(0, h - win_h, stride):
            for x in range(0, w - win_w, stride):
                regions.append((x, y, win_w, win_h))
                if len(regions) >= max_regions:
                    return regions

    return regions


def generate_region_proposals(
    image_path: str,
    method: str = "selective_search",
    max_regions: int = 150,
    min_area: int = 400,
) -> Tuple[np.ndarray, List[BBox]]:
    """
    Função principal para geração de regiões candidatas.

    Tenta usar Selective Search primeiro; se não disponível, usa
    Sliding Window como fallback.

    Parâmetros
    ----------
    image_path : str
        Caminho para a imagem de entrada.
    method : str
        Método preferido: 'selective_search' ou 'sliding_window'.
    max_regions : int
        Número máximo de regiões a retornar.
    min_area : int
        Área mínima das regiões em pixels².

    Retorna
    -------
    Tuple[np.ndarray, List[BBox]]
        Tupla contendo (imagem_bgr, lista_de_bboxes).
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Imagem não encontrada: {image_path}")

    if method == "selective_search":
        try:
            regions = selective_search(
                image,
                mode="fast",
                max_regions=max_regions,
                min_area=min_area,
            )
            if len(regions) == 0:
                raise ValueError("Selective Search retornou 0 regiões.")
        except (cv2.error, AttributeError, ValueError) as e:
            print(f"  [AVISO] Selective Search falhou ({e}). Usando Sliding Window.")
            regions = sliding_window(image, max_regions=max_regions)
    else:
        regions = sliding_window(image, max_regions=max_regions)

    return image, regions


def compute_iou(box_a: BBox, box_b: BBox) -> float:
    """
    Calcula a Interseção sobre União (IoU) entre dois bounding boxes.

    A IoU é uma métrica espacial que mede o grau de sobreposição entre
    duas regiões. Valores próximos de 1.0 indicam alta sobreposição
    (mesma localização), enquanto valores próximos de 0.0 indicam
    regiões distantes ou sem sobreposição.

    Parâmetros
    ----------
    box_a : BBox
        Primeiro bounding box no formato (x, y, w, h).
    box_b : BBox
        Segundo bounding box no formato (x, y, w, h).

    Retorna
    -------
    float
        Valor de IoU entre 0.0 e 1.0.
    """
    xa1, ya1, wa, ha = box_a
    xb1, yb1, wb, hb = box_b

    xa2, ya2 = xa1 + wa, ya1 + ha
    xb2, yb2 = xb1 + wb, yb1 + hb

    # Coordenadas da interseção
    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)

    # Área da interseção
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    # Área da união
    area_a = wa * ha
    area_b = wb * hb
    union_area = area_a + area_b - inter_area

    if union_area == 0:
        return 0.0

    return float(inter_area) / float(union_area)


def compute_spatial_score(
    candidate_box: BBox,
    query_box: BBox,
    image_size: Tuple[int, int],
) -> float:
    """
    Calcula um score espacial combinando IoU e distância normalizada entre centros.

    O score espacial pondera tanto a sobreposição geométrica (IoU) quanto
    a proximidade dos centros das regiões, proporcionando uma medida mais
    robusta da compatibilidade espacial.

    Parâmetros
    ----------
    candidate_box : BBox
        Bounding box da região candidata no documento (x, y, w, h).
    query_box : BBox
        Bounding box da query (posição esperada) (x, y, w, h).
    image_size : Tuple[int, int]
        Tamanho da imagem (largura, altura) para normalização.

    Retorna
    -------
    float
        Score espacial entre 0.0 e 1.0.
    """
    iou = compute_iou(candidate_box, query_box)

    # Centros dos bounding boxes
    cx_a = candidate_box[0] + candidate_box[2] / 2
    cy_a = candidate_box[1] + candidate_box[3] / 2
    cx_b = query_box[0] + query_box[2] / 2
    cy_b = query_box[1] + query_box[3] / 2

    # Distância normalizada entre centros
    img_w, img_h = image_size
    diagonal = np.sqrt(img_w ** 2 + img_h ** 2)
    dist = np.sqrt((cx_a - cx_b) ** 2 + (cy_a - cy_b) ** 2)
    normalized_dist = dist / diagonal

    # Score de proximidade (1 = mesmo centro, 0 = extremos opostos)
    proximity_score = max(0.0, 1.0 - normalized_dist)

    # Score espacial combinado: 60% IoU + 40% proximidade
    spatial_score = 0.6 * iou + 0.4 * proximity_score

    return float(spatial_score)


def visualize_proposals(
    image: np.ndarray,
    regions: List[BBox],
    output_path: str,
    max_display: int = 30,
    query_box: Optional[BBox] = None,
) -> None:
    """
    Visualiza as regiões candidatas sobre a imagem.

    Parâmetros
    ----------
    image : np.ndarray
        Imagem original em BGR.
    regions : List[BBox]
        Lista de bounding boxes das regiões candidatas.
    output_path : str
        Caminho para salvar a imagem com as regiões visualizadas.
    max_display : int
        Número máximo de regiões a exibir.
    query_box : Optional[BBox]
        Se fornecido, desenha a query box em vermelho.
    """
    vis_img = image.copy()

    # Desenhar regiões candidatas em verde
    for i, (x, y, w, h) in enumerate(regions[:max_display]):
        cv2.rectangle(vis_img, (x, y), (x + w, y + h),
                      (0, 200, 0), 1)

    # Desenhar query box em vermelho (se fornecida)
    if query_box is not None:
        x, y, w, h = query_box
        cv2.rectangle(vis_img, (x, y), (x + w, y + h),
                      (0, 0, 255), 3)
        cv2.putText(vis_img, "Query Region", (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cv2.imwrite(output_path, vis_img)
    print(f"  [OK] Visualização salva em: {output_path}")
