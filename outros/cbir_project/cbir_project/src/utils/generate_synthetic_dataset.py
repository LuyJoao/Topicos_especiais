"""
generate_synthetic_dataset.py
------------------------------
Gera um dataset sintético inspirado no Tobacco-800 para fins de demonstração
do sistema CBIR quando o dataset real não está disponível.

O dataset real pode ser baixado de:
- https://www.kaggle.com/datasets/sprytte/tobacco-800-dataset
- https://tc11.cvc.uab.es/datasets/Tobacco800_1

Quando o dataset real for fornecido, substitua as imagens em data/raw/
e as queries em data/queries/ pelos arquivos reais.
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import random

# Semente para reprodutibilidade
random.seed(42)
np.random.seed(42)

# Categorias de documentos do Tobacco-800
DOCUMENT_CATEGORIES = [
    "ADVE",       # Anúncios publicitários
    "Email",      # E-mails digitalizados
    "Form",       # Formulários
    "Letter",     # Cartas
    "Memo",       # Memorandos
    "News",       # Recortes de notícias
    "Note",       # Notas manuscritas
    "Report",     # Relatórios
    "Resume",     # Currículos
    "Scientific", # Artigos científicos
]

# Mapeamento de 25 documentos para categorias
DOCUMENT_CATEGORIES_MAP = {
    "doc_01": "Letter",     "doc_02": "Memo",       "doc_03": "Form",
    "doc_04": "Report",     "doc_05": "Email",      "doc_06": "Letter",
    "doc_07": "ADVE",       "doc_08": "Memo",       "doc_09": "Form",
    "doc_10": "Scientific", "doc_11": "News",       "doc_12": "Note",
    "doc_13": "Resume",     "doc_14": "Report",     "doc_15": "Letter",
    "doc_16": "Email",      "doc_17": "Form",       "doc_18": "Memo",
    "doc_19": "ADVE",       "doc_20": "Scientific", "doc_21": "News",
    "doc_22": "Note",       "doc_23": "Resume",     "doc_24": "Letter",
    "doc_25": "Report",
}

# Queries e seus documentos de origem + bounding boxes (x, y, w, h)
QUERY_DEFINITIONS = {
    "query_doc_01": {"source": "doc_01", "bbox": (1066, 84, 371, 273)},
    "query_doc_02": {"source": "doc_02", "bbox": (52, 27, 1043, 164)},
    "query_doc_03": {"source": "doc_03", "bbox": (925, 1817, 993, 359)},
    "query_doc_04": {"source": "doc_04", "bbox": (80, 61, 1933, 364)},
    "query_doc_05": {"source": "doc_05", "bbox": (181, 125, 1266, 316)},
}



def draw_document_content(draw, width, height, category, seed):
    """Desenha conteúdo sintético representando diferentes tipos de documentos."""
    rng = random.Random(seed)

    # Fundo branco já garantido pela criação da imagem
    # Cabeçalho
    draw.rectangle([20, 20, width - 20, 80], outline="black", width=2)
    draw.rectangle([25, 25, width - 25, 75], fill=(230, 230, 230))

    # Título do documento (simulado com linhas)
    for i in range(3):
        x1 = rng.randint(40, 80)
        x2 = rng.randint(width // 2, width - 40)
        y = 35 + i * 12
        draw.line([(x1, y), (x2, y)], fill="black", width=rng.randint(1, 3))

    # Corpo do documento
    y_start = 100
    if category in ["Letter", "Memo", "Email"]:
        # Parágrafos de texto
        for para in range(rng.randint(3, 6)):
            y_para = y_start + para * 80
            for line in range(rng.randint(3, 5)):
                x1 = rng.randint(30, 60)
                x2 = rng.randint(width - 80, width - 30)
                y_line = y_para + line * 14
                if y_line < height - 50:
                    draw.line([(x1, y_line), (x2, y_line)],
                              fill="black", width=1)

    elif category in ["Form"]:
        # Campos de formulário
        for row in range(rng.randint(4, 8)):
            y_row = y_start + row * 60
            if y_row < height - 80:
                draw.rectangle([30, y_row, width - 30, y_row + 40],
                                outline="black", width=1)
                draw.line([(30, y_row + 20), (width - 30, y_row + 20)],
                          fill="gray", width=1)

    elif category in ["Report", "Scientific"]:
        # Seções com títulos e texto
        for sec in range(rng.randint(3, 5)):
            y_sec = y_start + sec * 120
            if y_sec < height - 100:
                # Título da seção
                draw.rectangle([30, y_sec, 200, y_sec + 16],
                                fill=(200, 200, 200))
                # Texto
                for line in range(rng.randint(3, 5)):
                    x1 = 30
                    x2 = rng.randint(width - 100, width - 30)
                    y_line = y_sec + 25 + line * 14
                    if y_line < height - 50:
                        draw.line([(x1, y_line), (x2, y_line)],
                                  fill="black", width=1)

    elif category in ["ADVE"]:
        # Anúncio com elementos gráficos
        draw.rectangle([50, y_start, width - 50, y_start + 150],
                        outline="black", width=3)
        draw.ellipse([width // 2 - 60, y_start + 10,
                      width // 2 + 60, y_start + 130],
                     fill=(180, 180, 180))
        for line in range(4):
            y_line = y_start + 170 + line * 20
            draw.line([(50, y_line), (width - 50, y_line)],
                      fill="black", width=2)

    elif category in ["News"]:
        # Colunas de jornal
        col_width = (width - 60) // 3
        for col in range(3):
            x_col = 30 + col * (col_width + 10)
            for line in range(rng.randint(8, 15)):
                y_line = y_start + line * 16
                if y_line < height - 50:
                    draw.line([(x_col, y_line),
                               (x_col + col_width - 5, y_line)],
                              fill="black", width=1)

    else:
        # Genérico
        for line in range(rng.randint(10, 20)):
            x1 = rng.randint(30, 60)
            x2 = rng.randint(width - 80, width - 30)
            y_line = y_start + line * 20
            if y_line < height - 50:
                draw.line([(x1, y_line), (x2, y_line)],
                          fill="black", width=1)

    # Assinatura (presente em vários tipos de documentos)
    if category in ["Letter", "Memo", "Form", "Report"]:
        sig_x = rng.randint(50, width // 2)
        sig_y = height - 120
        # Simular assinatura cursiva com linhas curvas
        for i in range(rng.randint(3, 6)):
            pts = [(sig_x + j * 8 + rng.randint(-3, 3),
                    sig_y + rng.randint(-10, 10))
                   for j in range(10)]
            for j in range(len(pts) - 1):
                draw.line([pts[j], pts[j + 1]], fill="black", width=2)

    # Logotipo (presente em alguns documentos)
    if category in ["ADVE", "Report", "Letter"]:
        logo_x = width - 150
        logo_y = 90
        draw.rectangle([logo_x, logo_y, logo_x + 100, logo_y + 50],
                        outline="black", width=2, fill=(210, 210, 210))
        draw.line([(logo_x + 10, logo_y + 25),
                   (logo_x + 90, logo_y + 25)],
                  fill="black", width=3)

    # Rodapé
    draw.line([(20, height - 40), (width - 20, height - 40)],
              fill="black", width=1)
    for i in range(3):
        x1 = 30 + i * (width // 3)
        draw.line([(x1, height - 30), (x1 + 80, height - 30)],
                  fill="gray", width=1)


def generate_dataset(output_dir_raw, output_dir_queries):
    """Gera o dataset sintético completo."""
    os.makedirs(output_dir_raw, exist_ok=True)
    os.makedirs(output_dir_queries, exist_ok=True)

    print("Gerando 25 documentos sintéticos inspirados no Tobacco-800...")
    generated_images = {}

    for doc_id, category in DOCUMENT_CATEGORIES_MAP.items():
        # Dimensões variadas como no Tobacco-800 (1200x1600 a 2500x3200)
        # Usamos tamanhos menores para facilitar processamento
        width = random.randint(600, 900)
        height = random.randint(800, 1200)

        img = Image.new("RGB", (width, height), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)

        seed = int(doc_id.split("_")[1])
        draw_document_content(draw, width, height, category, seed)

        # Adicionar ruído leve para simular digitalização
        img_array = np.array(img)
        noise = np.random.normal(0, 5, img_array.shape).astype(np.int16)
        img_array = np.clip(img_array.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(img_array)

        filepath = os.path.join(output_dir_raw, f"{doc_id}.png")
        img.save(filepath)
        generated_images[doc_id] = img
        print(f"  [OK] {doc_id}.png ({category}) - {width}x{height}px")

    print("\nGerando 5 queries (recortes de documentos)...")
    query_metadata = {}

    for query_id, info in QUERY_DEFINITIONS.items():
        source_doc = info["source"]
        bbox = info["bbox"]  # (x, y, w, h)
        x, y, w, h = bbox

        source_img = generated_images[source_doc]
        img_w, img_h = source_img.size

        # Ajustar bbox para não ultrapassar os limites da imagem
        x = min(x, img_w - w - 10)
        y = min(y, img_h - h - 10)
        x = max(x, 0)
        y = max(y, 0)

        # Recortar a região de interesse
        query_img = source_img.crop((x, y, x + w, y + h))

        filepath = os.path.join(output_dir_queries, f"{query_id}.png")
        query_img.save(filepath)

        query_metadata[query_id] = {
            "source_doc": source_doc,
            "bbox": (x, y, w, h),
            "category": DOCUMENT_CATEGORIES_MAP[source_doc],
        }
        print(f"  [OK] {query_id}.png <- {source_doc} @ bbox({x},{y},{w},{h})")

    return query_metadata


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    raw_dir = os.path.join(base_dir, "data", "raw")
    queries_dir = os.path.join(base_dir, "data", "queries")

    metadata = generate_dataset(raw_dir, queries_dir)
    print(f"\nDataset gerado com sucesso!")
    print(f"  - 25 documentos em: {raw_dir}")
    print(f"  - 5 queries em:     {queries_dir}")
    print("\nMetadados das queries:")
    for qid, meta in metadata.items():
        print(f"  {qid}: {meta}")
