"""
feature_extractor.py
---------------------
Módulo de extração de descritores visuais para o sistema CBIR.

Implementa extração de características usando:
1. ResNet50 pré-treinado no ImageNet (camada penúltima - 2048 dims)
2. Histogramas de cor HSV (fallback rápido)
3. Descritores HOG (Histogram of Oriented Gradients)

Para o dataset Tobacco-800, os descritores são extraídos de regiões
candidatas (bounding boxes) dentro dos documentos.
"""

import os
import numpy as np
import cv2
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from typing import List, Tuple, Optional, Dict
import pickle


# Tipo para bounding box: (x, y, w, h)
BBox = Tuple[int, int, int, int]


class ResNet50Extractor:
    """
    Extrator de características baseado na ResNet50 pré-treinada.

    Utiliza a camada de pooling global (avgpool) da ResNet50, produzindo
    vetores de 2048 dimensões que capturam características semânticas de
    alto nível das regiões de imagem.
    """

    def __init__(self, device: str = "cpu"):
        """
        Inicializa o modelo ResNet50.

        Parâmetros
        ----------
        device : str
            Dispositivo de computação: 'cpu' ou 'cuda'.
        """
        self.device = torch.device(device)
        print(f"  [INFO] Carregando ResNet50 pré-treinada (device={device})...")

        # Carregar ResNet50 com pesos do ImageNet
        self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

        # Remover a camada de classificação final (fc)
        # Mantemos até o avgpool para obter vetor de 2048 dims
        self.model = torch.nn.Sequential(*list(self.model.children())[:-1])
        self.model.eval()
        self.model.to(self.device)

        # Pipeline de pré-processamento padrão do ImageNet
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

        print("  [OK] ResNet50 carregada com sucesso.")

    def extract(self, image_patch: np.ndarray) -> np.ndarray:
        """
        Extrai o vetor de características de um patch de imagem.

        Parâmetros
        ----------
        image_patch : np.ndarray
            Patch de imagem em formato BGR (OpenCV) ou RGB.

        Retorna
        -------
        np.ndarray
            Vetor de características normalizado com 2048 dimensões.
        """
        # Converter BGR para RGB se necessário
        if len(image_patch.shape) == 3 and image_patch.shape[2] == 3:
            rgb_patch = cv2.cvtColor(image_patch, cv2.COLOR_BGR2RGB)
        else:
            rgb_patch = image_patch

        # Garantir tamanho mínimo
        h, w = rgb_patch.shape[:2]
        if h < 10 or w < 10:
            return np.zeros(2048, dtype=np.float32)

        # Converter para PIL e aplicar transformações
        pil_img = Image.fromarray(rgb_patch)
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        # Extrair características
        with torch.no_grad():
            features = self.model(tensor)

        # Flatten e normalizar
        feat_vec = features.squeeze().cpu().numpy().flatten()
        norm = np.linalg.norm(feat_vec)
        if norm > 0:
            feat_vec = feat_vec / norm

        return feat_vec.astype(np.float32)

    def extract_batch(
        self,
        patches: List[np.ndarray],
        batch_size: int = 16,
    ) -> np.ndarray:
        """
        Extrai características de múltiplos patches em lote.

        Parâmetros
        ----------
        patches : List[np.ndarray]
            Lista de patches de imagem.
        batch_size : int
            Tamanho do lote para processamento.

        Retorna
        -------
        np.ndarray
            Matriz de características com shape (N, 2048).
        """
        all_features = []

        for i in range(0, len(patches), batch_size):
            batch = patches[i:i + batch_size]
            tensors = []

            for patch in batch:
                if len(patch.shape) == 3 and patch.shape[2] == 3:
                    rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
                else:
                    rgb = patch

                h, w = rgb.shape[:2]
                if h < 10 or w < 10:
                    tensors.append(torch.zeros(3, 224, 224))
                    continue

                pil_img = Image.fromarray(rgb)
                tensors.append(self.transform(pil_img))

            if not tensors:
                continue

            batch_tensor = torch.stack(tensors).to(self.device)

            with torch.no_grad():
                feats = self.model(batch_tensor)

            feats = feats.squeeze(-1).squeeze(-1).cpu().numpy()

            # Normalizar cada vetor
            norms = np.linalg.norm(feats, axis=1, keepdims=True)
            norms = np.where(norms > 0, norms, 1.0)
            feats = feats / norms

            all_features.append(feats)

        if not all_features:
            return np.zeros((len(patches), 2048), dtype=np.float32)

        return np.vstack(all_features).astype(np.float32)


class ColorHistogramExtractor:
    """
    Extrator de descritores baseado em histogramas de cor HSV.

    Método mais simples e rápido, útil como baseline ou para comparação.
    Produz vetores de 512 dimensões (8 bins H × 8 bins S × 8 bins V).
    """

    def __init__(self, bins: int = 8):
        self.bins = bins
        self.feature_dim = bins ** 3

    def extract(self, image_patch: np.ndarray) -> np.ndarray:
        """Extrai histograma de cor HSV normalizado."""
        if len(image_patch.shape) == 2:
            image_patch = cv2.cvtColor(image_patch, cv2.COLOR_GRAY2BGR)

        hsv = cv2.cvtColor(image_patch, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist(
            [hsv], [0, 1, 2],
            None,
            [self.bins, self.bins, self.bins],
            [0, 180, 0, 256, 0, 256]
        )
        hist = hist.flatten().astype(np.float32)
        norm = np.sum(hist)
        if norm > 0:
            hist = hist / norm
        return hist


class HOGExtractor:
    """
    Extrator de descritores HOG (Histogram of Oriented Gradients).

    Captura informações sobre bordas e gradientes, sendo especialmente
    útil para documentos que contêm texto e elementos estruturais.
    """

    def __init__(self, target_size: Tuple[int, int] = (64, 128)):
        self.target_size = target_size
        self.hog = cv2.HOGDescriptor(
            _winSize=target_size,
            _blockSize=(16, 16),
            _blockStride=(8, 8),
            _cellSize=(8, 8),
            _nbins=9,
        )

    def extract(self, image_patch: np.ndarray) -> np.ndarray:
        """Extrai descritor HOG normalizado."""
        if len(image_patch.shape) == 3:
            gray = cv2.cvtColor(image_patch, cv2.COLOR_BGR2GRAY)
        else:
            gray = image_patch

        resized = cv2.resize(gray, self.target_size)
        hog_feat = self.hog.compute(resized)

        if hog_feat is None:
            return np.zeros(3780, dtype=np.float32)

        feat = hog_feat.flatten().astype(np.float32)
        norm = np.linalg.norm(feat)
        if norm > 0:
            feat = feat / norm
        return feat


def extract_region_features(
    image: np.ndarray,
    regions: List[BBox],
    extractor,
    batch_size: int = 16,
) -> np.ndarray:
    """
    Extrai características de todas as regiões candidatas de uma imagem.

    Parâmetros
    ----------
    image : np.ndarray
        Imagem completa em formato BGR.
    regions : List[BBox]
        Lista de bounding boxes (x, y, w, h).
    extractor : objeto extrator
        Instância de ResNet50Extractor, ColorHistogramExtractor ou HOGExtractor.
    batch_size : int
        Tamanho do lote para extração em batch (apenas ResNet50).

    Retorna
    -------
    np.ndarray
        Matriz de características com shape (N, feature_dim).
    """
    patches = []
    valid_indices = []

    for i, (x, y, w, h) in enumerate(regions):
        # Garantir que o recorte está dentro dos limites da imagem
        x = max(0, x)
        y = max(0, y)
        x2 = min(image.shape[1], x + w)
        y2 = min(image.shape[0], y + h)

        if x2 - x < 5 or y2 - y < 5:
            continue

        patch = image[y:y2, x:x2]
        patches.append(patch)
        valid_indices.append(i)

    if not patches:
        return np.zeros((len(regions), 2048), dtype=np.float32)

    # Usar extração em batch para ResNet50
    if isinstance(extractor, ResNet50Extractor):
        features = extractor.extract_batch(patches, batch_size=batch_size)
    else:
        features = np.array([extractor.extract(p) for p in patches])

    # Criar matriz completa (incluindo regiões inválidas como zeros)
    feat_dim = features.shape[1] if len(features.shape) > 1 else len(features[0])
    full_features = np.zeros((len(regions), feat_dim), dtype=np.float32)
    for i, valid_idx in enumerate(valid_indices):
        full_features[valid_idx] = features[i]

    return full_features


def save_index(
    features: np.ndarray,
    metadata: List[Dict],
    output_path: str,
) -> None:
    """
    Salva o índice de características em disco.

    Parâmetros
    ----------
    features : np.ndarray
        Matriz de características com shape (N, D).
    metadata : List[Dict]
        Lista de metadados para cada região indexada.
    output_path : str
        Caminho do arquivo de saída (.pkl).
    """
    index_data = {
        "features": features,
        "metadata": metadata,
        "feature_dim": features.shape[1],
        "num_entries": len(features),
    }
    with open(output_path, "wb") as f:
        pickle.dump(index_data, f)
    print(f"  [OK] Índice salvo: {output_path} ({len(features)} entradas, dim={features.shape[1]})")


def load_index(index_path: str) -> Tuple[np.ndarray, List[Dict]]:
    """
    Carrega o índice de características do disco.

    Parâmetros
    ----------
    index_path : str
        Caminho do arquivo de índice (.pkl).

    Retorna
    -------
    Tuple[np.ndarray, List[Dict]]
        Tupla (features, metadata).
    """
    with open(index_path, "rb") as f:
        data = pickle.load(f)
    print(f"  [OK] Índice carregado: {data['num_entries']} entradas, dim={data['feature_dim']}")
    return data["features"], data["metadata"]
