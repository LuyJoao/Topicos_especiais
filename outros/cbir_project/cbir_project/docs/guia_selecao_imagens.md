# Guia de Organização e Seleção de Imagens - Dataset Tobacco-800

## 1. Organização de Pastas do Projeto

Para manter o projeto estruturado e facilitar a execução do sistema CBIR, recomendamos a seguinte organização de diretórios:

```text
cbir_project/
│
├── data/                   # Dados do projeto
│   ├── raw/                # Imagens originais do dataset Tobacco-800 (25 documentos selecionados)
│   ├── processed/          # Imagens pré-processadas (se necessário)
│   └── queries/            # As 5 imagens de consulta (queries) recortadas
│
├── src/                    # Código fonte
│   ├── features/           # Scripts para extração de características (descritores)
│   ├── models/             # Scripts para geração de regiões e ranqueamento
│   └── utils/              # Funções auxiliares (cálculo de IoU, leitura de imagens)
│
├── notebooks/              # Jupyter Notebooks para experimentação e visualização
│
├── results/                # Resultados das buscas (imagens ranqueadas, métricas)
│
└── docs/                   # Documentação e relatório final em PDF
```

## 2. Passo a Passo para Seleção de Imagens

O dataset Tobacco-800 contém 1290 imagens de documentos com assinaturas e logotipos. Para este trabalho, precisamos selecionar 25 documentos e 5 queries.

### Passo 2.1: Seleção dos 25 Documentos (Base de Dados)
1. Acesse o dataset Tobacco-800 (você pode baixar do Kaggle ou do repositório oficial).
2. Navegue pelas imagens e selecione **25 documentos variados**. É recomendável escolher documentos que contenham elementos visuais distintos, como assinaturas, logotipos de empresas, carimbos ou tabelas.
3. Copie essas 25 imagens para a pasta `data/raw/`.
4. Renomeie as imagens para facilitar a identificação (ex: `doc_01.tif`, `doc_02.tif`, ..., `doc_25.tif`).

### Passo 2.2: Seleção das 5 Queries (Consultas)
1. Escolha 5 documentos dentre os 25 selecionados no passo anterior.
2. Para cada um desses 5 documentos, identifique uma região de interesse (ROI) específica, como uma assinatura, um logotipo ou um bloco de texto específico.
3. Recorte essas regiões de interesse. Você pode usar ferramentas de edição de imagem simples ou um script Python para fazer o recorte (crop).
4. Salve essas 5 imagens recortadas na pasta `data/queries/`.
5. Renomeie as queries para associá-las aos documentos originais (ex: `query_01_from_doc_03.tif`, `query_02_from_doc_12.tif`, etc.).
6. **Importante:** Anote as coordenadas (bounding boxes) de onde essas queries foram extraídas nos documentos originais. Isso será fundamental para calcular a Interseção sobre União (IoU) espacial durante o ranqueamento.

## 3. Próximos Passos na Implementação

Com as imagens organizadas, o sistema CBIR seguirá o seguinte fluxo:
1. **Geração de Regiões Candidatas:** Usaremos algoritmos como Selective Search ou EdgeBoxes para propor regiões nos 25 documentos.
2. **Extração de Descritores:** Aplicaremos um modelo pré-treinado (ex: ResNet50 ou VGG16) para extrair vetores de características tanto das queries quanto das regiões candidatas.
3. **Indexação e Ranqueamento:** Calcularemos a similaridade do cosseno entre os descritores visuais e ponderaremos esse valor com a IoU espacial (se a posição esperada for conhecida ou estimada).

---
*Este guia foi gerado para auxiliar na estruturação inicial do trabalho prático de CBIR.*
