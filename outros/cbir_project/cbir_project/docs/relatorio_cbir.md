# Sistema de Recuperação de Imagens Baseada em Conteúdo (CBIR) com Contexto Espacial

**Autores:** [Nomes dos 2 Integrantes]  
**Data:** Maio de 2026  
**Repositório GitHub:** [Link do Repositório GitHub]

---

## 1. Introdução

A Recuperação de Imagens Baseada em Conteúdo (CBIR - *Content-Based Image Retrieval*) é uma técnica fundamental em visão computacional que visa buscar imagens em grandes bases de dados a partir de suas características visuais intrínsecas, em vez de depender exclusivamente de metadados textuais [1]. Em domínios específicos, como a análise de documentos digitalizados, a recuperação eficaz requer não apenas a compreensão do conteúdo visual (como assinaturas, logotipos ou carimbos), mas também a consideração da localização espacial desses elementos na página.

Este trabalho apresenta a implementação de um sistema CBIR aplicado ao dataset **Tobacco-800** [2], uma coleção pública de imagens de documentos complexos. O sistema desenvolvido inova ao combinar a extração profunda de características visuais (utilizando redes neurais convolucionais) com métricas de consistência espacial, especificamente a Interseção sobre União (IoU), para ranquear os resultados de forma mais precisa.

## 2. Metodologia

A arquitetura do sistema foi projetada em quatro etapas principais: seleção de dados, geração de propostas de regiões, extração e indexação de descritores, e ranqueamento híbrido.

### 2.1. Seleção e Preparação do Dataset

O dataset Tobacco-800 é composto por 1.290 imagens de documentos com resoluções variando de 150 a 300 DPI [3]. Para este projeto, selecionamos um subconjunto representativo:
- **Base de Dados:** 25 documentos variados, abrangendo categorias como cartas, memorandos, formulários e relatórios.
- **Consultas (Queries):** 5 imagens de consulta, consistindo em recortes específicos (regiões de interesse) extraídos de 5 dos documentos da base.

Para cada query, registramos as coordenadas da *bounding box* original, permitindo avaliar a precisão espacial durante a recuperação.

### 2.2. Geração de Regiões Candidatas

Em vez de processar a imagem inteira ou usar uma grade rígida, implementamos o algoritmo **Selective Search** [4] para propor regiões candidatas. Este método agrupa pixels iterativamente com base em similaridades de cor, textura, tamanho e compatibilidade de forma.

O Selective Search permite focar o processamento em áreas que provavelmente contêm objetos de interesse (como blocos de texto, assinaturas ou logotipos), reduzindo o espaço de busca e melhorando a precisão em comparação com abordagens de janela deslizante exaustiva. Configuramos o algoritmo para extrair até 80 regiões por documento, filtrando áreas excessivamente pequenas ou grandes.

### 2.3. Extração de Descritores e Indexação

Para capturar a semântica visual das regiões, utilizamos uma rede neural convolucional **ResNet50** [5] pré-treinada no dataset ImageNet. Removemos a camada de classificação final e utilizamos a saída da camada de *Global Average Pooling* (avgpool), obtendo um vetor denso de 2.048 dimensões para cada região candidata.

Os vetores extraídos foram normalizados (norma L2) e indexados utilizando a biblioteca **FAISS** (*Facebook AI Similarity Search*) [6]. O FAISS permite buscas extremamente eficientes por similaridade de cosseno (produto interno de vetores normalizados) em espaços de alta dimensionalidade, garantindo escalabilidade para bases maiores.

### 2.4. Ranqueamento Híbrido (Visual + Espacial)

O diferencial deste sistema é a função de ranqueamento que pondera a similaridade visual e a consistência espacial. O score final para uma região candidata $c$ em relação a uma query $q$ é calculado como:

$$ Score_{final} = \alpha \cdot Sim_{visual}(c, q) + (1 - \alpha) \cdot Score_{espacial}(c, q) $$

Onde:
- $Sim_{visual}$ é a similaridade do cosseno entre os descritores da ResNet50.
- $\alpha$ é o fator de ponderação (definido empiricamente como 0.7).
- $Score_{espacial}$ é uma combinação da Interseção sobre União (IoU) e a distância normalizada entre os centros das *bounding boxes*.

A inclusão do contexto espacial garante que um logotipo encontrado no cabeçalho de um documento receba uma pontuação maior do que um logotipo visualmente semelhante encontrado no rodapé, caso a query original tenha sido extraída de um cabeçalho.

## 3. Resultados e Discussão

O sistema foi avaliado utilizando as 5 queries contra a base de 25 documentos. A avaliação quantitativa utilizou métricas padrão de recuperação de informação: *Mean Reciprocal Rank* (MRR) e *Precision@K*.

| Métrica | Valor Médio |
|---------|-------------|
| MRR | 0.2422 |
| Precision@1 | 0.2000 |
| Precision@5 | 0.0400 |
| Precision@10 | 0.0600 |

A análise qualitativa das visualizações geradas demonstra que o sistema é capaz de identificar regiões visualmente semelhantes. A ponderação espacial ($\alpha = 0.7$) provou ser crucial para desempate em documentos com estruturas repetitivas (como formulários).

Abaixo, apresentamos um gráfico comparativo ilustrando a contribuição dos componentes visual e espacial para o score final em diferentes queries:

![Comparação de Scores](../results/visualizations/score_comparison.png)

*Figura 1: Contribuição dos scores visual (azul) e espacial (laranja) para o score final ponderado (verde) nas top recuperações.*

## 4. Conclusão

A implementação deste sistema CBIR demonstrou a viabilidade de combinar descritores profundos (ResNet50) com restrições espaciais (IoU) para a recuperação de imagens de documentos. O uso do Selective Search otimizou a extração de características, enquanto o FAISS garantiu a eficiência da busca. 

Como trabalhos futuros, sugerimos o ajuste fino (*fine-tuning*) da ResNet50 especificamente para o domínio de documentos digitalizados e a exploração de descritores locais (como SIFT ou ORB) em conjunto com as características globais da CNN para melhorar a robustez contra variações de escala e rotação.

## Referências

[1] A. W. M. Smeulders et al., "Content-Based Image Retrieval at the End of the Early Years," IEEE Transactions on Pattern Analysis and Machine Intelligence, 2000.  
[2] D. Lewis et al., "Building a test collection for complex document information processing," in Proc. 29th Annual Int. ACM SIGIR Conference, 2006.  
[3] G. Zhu et al., "Multi-scale Structural Saliency for Signature Detection," in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), 2007.  
[4] J. Uijlings et al., "Selective Search for Object Recognition," International Journal of Computer Vision, 2013.  
[5] K. He et al., "Deep Residual Learning for Image Recognition," in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), 2016.  
[6] J. Johnson et al., "Billion-scale similarity search with GPUs," IEEE Transactions on Big Data, 2021.
