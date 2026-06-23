# Sistema CBIR - Content-Based Image Retrieval com Tobacco-800

## Visão Geral

Este projeto implementa um sistema de **Content-Based Image Retrieval (CBIR)** que recupera imagens relevantes considerando tanto o **contexto visual** quanto a **localização espacial** de objetos e regiões nos documentos. O sistema é aplicado ao dataset **Tobacco-800**, uma coleção de 1290 imagens de documentos digitalizados.

## Estrutura do Projeto

```
cbir_project/
├── data/
│   ├── raw/            # 25 documentos do Tobacco-800 (coloque aqui as imagens reais)
│   ├── processed/      # Imagens pré-processadas
│   └── queries/        # 5 imagens de consulta (queries)
├── src/
│   ├── cbir_pipeline.py          # Pipeline principal (ponto de entrada)
│   ├── features/
│   │   └── feature_extractor.py  # Extração de descritores (ResNet50, HOG, Cor)
│   ├── models/
│   │   ├── region_proposals.py   # Geração de regiões candidatas (Selective Search)
│   │   └── retrieval.py          # Indexação FAISS e ranqueamento
│   └── utils/
│       └── generate_synthetic_dataset.py  # Gerador de dataset sintético
├── results/            # Resultados das buscas e visualizações
├── docs/               # Documentação e relatório PDF
├── requirements.txt
└── README.md
```

## Como Organizar as Pastas (Dataset Real)

### Passo 1: Baixar o Tobacco-800
Acesse um dos links abaixo e baixe o dataset:
- [Kaggle - Tobacco 800 Dataset](https://www.kaggle.com/datasets/sprytte/tobacco-800-dataset)
- [TC-11 UAB](https://tc11.cvc.uab.es/datasets/Tobacco800_1)

### Passo 2: Selecionar os 25 Documentos
1. Extraia o dataset baixado
2. Escolha **25 imagens variadas** (diferentes categorias: Letter, Memo, Form, Report, etc.)
3. Copie essas 25 imagens para `data/raw/`
4. Renomeie para o padrão: `doc_01.png`, `doc_02.png`, ..., `doc_25.png`

### Passo 3: Selecionar as 5 Queries
1. Escolha **5 documentos** dentre os 25 selecionados
2. Para cada um, identifique uma região de interesse (assinatura, logotipo, carimbo)
3. Recorte essa região usando qualquer editor de imagem
4. Salve em `data/queries/` com o padrão: `query_01_from_doc_XX.png`
5. **Anote as coordenadas (x, y, w, h)** de onde cada query foi recortada

### Passo 4: Atualizar os Metadados das Queries
Edite o arquivo `src/utils/generate_synthetic_dataset.py` e atualize o dicionário `QUERY_DEFINITIONS` com os nomes reais dos arquivos e as coordenadas das bounding boxes.

## Instalação

```bash
# Clonar o repositório
git clone <URL_DO_REPOSITORIO>
cd cbir_project

# Instalar dependências
pip install -r requirements.txt

# Instalar opencv-contrib (necessário para Selective Search)
pip install opencv-contrib-python
```

## Execução

### Com Dataset Sintético (demonstração)
```bash
cd cbir_project
python src/cbir_pipeline.py
```

### Com Dataset Real do Tobacco-800
```bash
cd cbir_project
python src/cbir_pipeline.py --real-data --data-dir /caminho/para/data
```

## Metodologia

### 1. Geração de Regiões Candidatas
O sistema utiliza o algoritmo **Selective Search** para propor regiões candidatas em cada documento. O Selective Search combina estratégias de segmentação baseadas em cor, textura, tamanho e forma, gerando até 80 regiões por documento.

### 2. Extração de Descritores
Para cada região candidata, extrai-se um vetor de características usando a **ResNet50** pré-treinada no ImageNet. A camada de pooling global (avgpool) produz vetores de **2048 dimensões** que capturam características semânticas de alto nível.

### 3. Indexação
Os vetores de características são indexados usando **FAISS** (Facebook AI Similarity Search), que permite busca eficiente por similaridade em espaços de alta dimensionalidade.

### 4. Ranqueamento Ponderado
O score final de ranqueamento combina dois critérios:

```
score_final = α × sim_visual + (1 - α) × score_espacial
```

Onde:
- `sim_visual`: similaridade do cosseno entre os descritores CNN (α = 0.7)
- `score_espacial`: combinação de IoU e proximidade de centros (1-α = 0.3)
- `IoU`: Interseção sobre União entre a bounding box candidata e a query

### Fórmula do Score Espacial
```
score_espacial = 0.6 × IoU + 0.4 × (1 - distância_normalizada)
```

## Categorias do Tobacco-800

| Categoria   | Descrição                          |
|-------------|-------------------------------------|
| ADVE        | Anúncios publicitários              |
| Email       | E-mails digitalizados               |
| Form        | Formulários                         |
| Letter      | Cartas comerciais                   |
| Memo        | Memorandos internos                 |
| News        | Recortes de notícias                |
| Note        | Notas manuscritas                   |
| Report      | Relatórios                          |
| Resume      | Currículos                          |
| Scientific  | Artigos científicos                 |

## Métricas de Avaliação

- **Precision@K**: Proporção de documentos relevantes nos top-K resultados
- **Recall@K**: Proporção de documentos relevantes recuperados nos top-K
- **MRR (Mean Reciprocal Rank)**: Média do recíproco da posição do primeiro resultado relevante

## Referências

1. D. Lewis et al., "Building a test collection for complex document information processing," SIGIR 2006.
2. G. Zhu et al., "Multi-scale Structural Saliency for Signature Detection," CVPR 2007.
3. J. Uijlings et al., "Selective Search for Object Recognition," IJCV 2013.
4. K. He et al., "Deep Residual Learning for Image Recognition," CVPR 2016.
5. J. Johnson et al., "Billion-scale similarity search with GPUs," IEEE Trans. Big Data 2021.
