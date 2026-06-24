import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

docs = [
    {
        "id": "A",
        "titulo": "Portal de Robotica",
        "texto": "portal com noticias e cursos sobre robotica industrial robotica educacional e robotica de pesquisa",
        "links": ["B", "C", "D", "G"]
    },
    {
        "id": "B",
        "titulo": "Robotica Industrial",
        "texto": "robos industriais automacao de fabricas bracos roboticos para linhas de montagem e manufatura",
        "links": ["J"]
    },
    {
        "id": "C",
        "titulo": "Robotica Educacional",
        "texto": "kits de robotica educacional para escolas com sensores motores e programacao para iniciantes",
        "links": ["I"]
    },
    {
        "id": "D",
        "titulo": "Proteses e Exoesqueletos Roboticos",
        "texto": "proteses roboticas e exoesqueletos com sensores e atuadores para reabilitacao e auxilio de pessoas com deficiencia",
        "links": ["E", "G"]
    },
    {
        "id": "E",
        "titulo": "Sensores e Atuadores para Robos",
        "texto": "sensores e atuadores para robos como servo motores potenciometros e sensores de distancia",
        "links": ["D"]
    },
    {
        "id": "F",
        "titulo": "Drones e VANTs",
        "texto": "drones e veiculos aereos nao tripulados para inspecao agricultura e mapeamento aereo",
        "links": ["G"]
    },
    {
        "id": "G",
        "titulo": "Inteligencia Artificial em Robotica",
        "texto": "inteligencia artificial visao computacional e aprendizado de maquina aplicados a robos autonomos",
        "links": ["F", "H"]
    },
    {
        "id": "H",
        "titulo": "Robos Moveis Autonomos",
        "texto": "robos moveis autonomos navegacao localizacao e mapeamento para veiculos e robos de servico",
        "links": ["G"]
    },
    {
        "id": "I",
        "titulo": "Competicoes de Robotica",
        "texto": "competicoes de robotica como robocup e olimpiada brasileira de robotica para estudantes",
        "links": ["C"]
    },
    {
        "id": "J",
        "titulo": "Programacao de Robos com ROS",
        "texto": "programacao de robos usando ROS robot operating system simulacao e controle de robos industriais",
        "links": ["B", "H"]
    },
    {
        "id": "K",
        "titulo": "Pagina Spam de Robotica",
        "texto": "robo barato robo gratis promocao comprar robo agora sensores atuadores robo industrial robo robo robo melhor robo",
        "links": ["B", "C"]
    },
]

df_paginas = pd.DataFrame(docs)

print("\n1) paginas da mini-web de robotica")
print(df_paginas[["id", "titulo", "texto", "links"]].to_string(index=False))

consultas = [
    {
        "texto": "robos industriais para automacao de fabricas",
        "relevantes": {"B", "J"}
    },
    {
        "texto": "sensores e atuadores para robos",
        "relevantes": {"E", "D"}
    },
]

print("\n2) consultas utilizadas")
for c in consultas:
    print(f"- '{c['texto']}'  | relevantes: {sorted(c['relevantes'])}")

indice = {}
for doc in docs:
    for palavra in doc["texto"].lower().split():
        indice.setdefault(palavra, set()).add(doc["id"])

print("\n3) exemplo de indice invertido")
for palavra in ["robos", "robotica", "sensores", "atuadores", "industrial", "robo"]:
    print(f"{palavra}: {sorted(indice.get(palavra, []))}")


G = nx.DiGraph()
for doc in docs:
    G.add_node(doc["id"], titulo=doc["titulo"])
    for destino in doc["links"]:
        G.add_edge(doc["id"], destino)

df_links = pd.DataFrame(list(G.edges()), columns=["origem", "destino"])

print("\n4) links da mini-web")
print(df_links.to_string(index=False))

df_links_recebidos = pd.DataFrame({
    "id": list(dict(G.in_degree()).keys()),
    "links_recebidos": list(dict(G.in_degree()).values())
})
df_links_recebidos = df_links_recebidos.merge(df_paginas[["id", "titulo"]], on="id")
df_links_recebidos = df_links_recebidos[["id", "titulo", "links_recebidos"]]
df_links_recebidos = df_links_recebidos.sort_values("links_recebidos", ascending=False).reset_index(drop=True)

print("\n4.1) links recebidos por pagina")
print(df_links_recebidos.to_string(index=False))

# figura do grafo
plt.figure(figsize=(10, 8))
pos = nx.spring_layout(G, seed=7, k=1.4)
cores = ["#d9534f" if n == "K" else "#4a90d9" for n in G.nodes()]

nx.draw_networkx_edges(
    G, pos,
    arrows=True,
    arrowstyle="-|>",
    arrowsize=22,
    width=1.6,
    edge_color="#555555",
    node_size=1700,
    connectionstyle="arc3,rad=0.12",
    min_source_margin=15,
    min_target_margin=15,
)
nx.draw_networkx_nodes(G, pos, node_size=1700, node_color=cores, edgecolors="black", linewidths=1.5)
nx.draw_networkx_labels(G, pos, font_size=12, font_weight="bold", font_color="white")

plt.title("Grafo de links da mini-web de robotica (vermelho = pagina spam)", fontsize=13)
plt.axis("off")
plt.tight_layout()
plt.savefig("grafo_links_robotica.png", dpi=200, bbox_inches="tight")
plt.close()
print("\n[figura salva em grafo_links_robotica.png]")

pagerank = nx.pagerank(G, alpha=0.85)
df_pr = pd.DataFrame({"id": list(pagerank.keys()), "pagerank": list(pagerank.values())})
df_pr = df_pr.merge(df_paginas[["id", "titulo"]], on="id")
df_pr = df_pr[["id", "titulo", "pagerank"]].sort_values("pagerank", ascending=False).reset_index(drop=True)
df_pr["posicao_pagerank"] = df_pr.index + 1

print("\n5) ranking por pagerank")
print(df_pr.round(6).to_string(index=False))

hubs, authorities = nx.hits(G, max_iter=1000, normalized=True)
df_hits = pd.DataFrame({
    "id": [d["id"] for d in docs],
    "titulo": [d["titulo"] for d in docs],
    "hub": [hubs[d["id"]] for d in docs],
    "authority": [authorities[d["id"]] for d in docs],
})
for col in ["hub", "authority"]:
    df_hits[col] = df_hits[col].apply(lambda x: 0 if abs(x) < 1e-7 else x)

ranking_authorities = df_hits.sort_values("authority", ascending=False).reset_index(drop=True)
ranking_authorities["posicao_authority"] = ranking_authorities.index + 1
ranking_hubs = df_hits.sort_values("hub", ascending=False).reset_index(drop=True)
ranking_hubs["posicao_hub"] = ranking_hubs.index + 1

print("\n5.1) hits - ranking de authorities")
print(ranking_authorities[["posicao_authority", "id", "titulo", "authority"]].round(6).to_string(index=False))
print("\n5.2) hits - ranking de hubs")
print(ranking_hubs[["posicao_hub", "id", "titulo", "hub"]].round(6).to_string(index=False))

LIMIAR_REPETICAO = 0.25
LIMIAR_AUTHORITY = 0.30
LIMIAR_TEXTO = 0.50
LIMIAR_PAGERANK = 0.30
PENALIDADE_SPAM = 0.70
BONUS_POUCO_LINKADA = 0.15

def calcular_taxa_repeticao(texto):
    palavras = texto.lower().split()
    if not palavras:
        return 0.0
    freq_max = max(palavras.count(p) for p in set(palavras))
    return freq_max / len(palavras)

df_repeticao = pd.DataFrame({
    "id": [d["id"] for d in docs],
    "taxa_repeticao": [calcular_taxa_repeticao(d["texto"]) for d in docs],
})

print("\n6) taxa de repeticao de palavras por pagina (deteccao de keyword stuffing)")
print(df_repeticao.round(4).to_string(index=False))

def normalizar_coluna(df, coluna):
    maior_valor = df[coluna].max()
    if maior_valor == 0:
        return 0
    return df[coluna] / maior_valor

textos = [doc["texto"] for doc in docs]
vectorizer = TfidfVectorizer(lowercase=True)
X = vectorizer.fit_transform(textos)

resumo_consultas = []

for idx_consulta, consulta_info in enumerate(consultas, start=1):
    consulta = consulta_info["texto"]
    relevantes = consulta_info["relevantes"]

    print("\n" + "=" * 80)
    print(f"CONSULTA {idx_consulta}: '{consulta}'")
    print("=" * 80)

    q = vectorizer.transform([consulta])
    scores_texto = cosine_similarity(q, X).flatten()

    ranking_texto = pd.DataFrame({
        "id": [d["id"] for d in docs],
        "titulo": [d["titulo"] for d in docs],
        "score_texto": scores_texto,
    }).sort_values("score_texto", ascending=False).reset_index(drop=True)
    ranking_texto["posicao_texto"] = ranking_texto.index + 1
    ranking_texto["relevante"] = ranking_texto["id"].isin(relevantes)

    print(f"\n[{idx_consulta}.1] ranking textual")
    print(ranking_texto[["posicao_texto", "id", "titulo", "score_texto", "relevante"]]
          .round(6).to_string(index=False))

    df_rank = ranking_texto[["id", "titulo", "score_texto"]].merge(df_pr[["id", "pagerank"]], on="id")
    df_rank = df_rank.merge(df_hits[["id", "hub", "authority"]], on="id")
    df_rank = df_rank.merge(df_repeticao, on="id")

    for col in ["score_texto", "pagerank", "authority"]:
        df_rank[col + "_norm"] = normalizar_coluna(df_rank, col)
    df_rank["pagerank_norm_real"] = normalizar_coluna(df_rank, "pagerank")  # alias claro p/ regra 2

    peso_texto, peso_pagerank, peso_authority = 0.60, 0.25, 0.15
    df_rank["score_final"] = (
        peso_texto * df_rank["score_texto_norm"]
        + peso_pagerank * df_rank["pagerank_norm"]
        + peso_authority * df_rank["authority_norm"]
    )

    ranking_antes = df_rank.sort_values("score_final", ascending=False).reset_index(drop=True)
    ranking_antes["posicao_antes"] = ranking_antes.index + 1
    ranking_antes["relevante"] = ranking_antes["id"].isin(relevantes)

    print(f"\n[{idx_consulta}.2] ranking final ANTES da melhoria (texto + links normalizados)")
    print(ranking_antes[["posicao_antes", "id", "titulo", "score_texto_norm", "pagerank_norm",
                          "authority_norm", "score_final", "relevante"]]
          .round(6).to_string(index=False))

    df_rank["spam_suspeito"] = (
        (df_rank["taxa_repeticao"] > LIMIAR_REPETICAO) & (df_rank["authority_norm"] < LIMIAR_AUTHORITY)
    ).astype(int)

    df_rank["pouco_linkada_relevante"] = (
        (df_rank["score_texto_norm"] >= LIMIAR_TEXTO) & (df_rank["pagerank_norm"] < LIMIAR_PAGERANK)
    ).astype(int)

    df_rank["score_final_melhorado"] = df_rank["score_final"]
    df_rank.loc[df_rank["spam_suspeito"] == 1, "score_final_melhorado"] *= (1 - PENALIDADE_SPAM)
    df_rank.loc[df_rank["pouco_linkada_relevante"] == 1, "score_final_melhorado"] *= (1 + BONUS_POUCO_LINKADA)

    ranking_depois = df_rank.sort_values("score_final_melhorado", ascending=False).reset_index(drop=True)
    ranking_depois["posicao_depois"] = ranking_depois.index + 1
    ranking_depois["relevante"] = ranking_depois["id"].isin(relevantes)

    print(f"\n[{idx_consulta}.3] ranking final DEPOIS da melhoria (anti-spam automatico + bonus)")
    print(ranking_depois[["posicao_depois", "id", "titulo", "score_final", "spam_suspeito",
                           "pouco_linkada_relevante", "score_final_melhorado", "relevante"]]
          .round(6).to_string(index=False))

    comparacao = ranking_antes[["id", "titulo", "posicao_antes"]].merge(
        ranking_depois[["id", "posicao_depois", "spam_suspeito", "pouco_linkada_relevante"]], on="id")
    comparacao["mudanca"] = comparacao["posicao_antes"] - comparacao["posicao_depois"]
    comparacao = comparacao.sort_values("posicao_depois").reset_index(drop=True)

    print(f"\n[{idx_consulta}.4] comparacao de posicoes antes/depois")
    print(comparacao.to_string(index=False))

    def precision_3(tabela, coluna_id="id"):
        top3 = tabela.head(3)[coluna_id].tolist()
        acertos = sum(p in relevantes for p in top3)
        return top3, acertos, acertos / 3

    top3_texto, acertos_texto, p3_texto = precision_3(ranking_texto)
    top3_antes, acertos_antes, p3_antes = precision_3(ranking_antes)
    top3_depois, acertos_depois, p3_depois = precision_3(ranking_depois)

    print(f"\n[{idx_consulta}.5] Precision@3")
    print(f"  somente texto      : top3={top3_texto} | acertos={acertos_texto} | P@3={p3_texto:.4f}")
    print(f"  texto+links (antes): top3={top3_antes} | acertos={acertos_antes} | P@3={p3_antes:.4f}")
    print(f"  com melhoria (depois): top3={top3_depois} | acertos={acertos_depois} | P@3={p3_depois:.4f}")

    resumo_consultas.append({
        "consulta": consulta,
        "relevantes": sorted(relevantes),
        "top3_texto": top3_texto, "p3_texto": p3_texto,
        "top3_antes": top3_antes, "p3_antes": p3_antes,
        "top3_depois": top3_depois, "p3_depois": p3_depois,
        "spam_no_top3_antes": "K" in top3_antes,
        "spam_no_top3_depois": "K" in top3_depois,
    })

print("\n" + "=" * 80)
print("RESUMO GERAL")
print("=" * 80)
df_resumo = pd.DataFrame(resumo_consultas)
print(df_resumo.round(4).to_string(index=False))

import json

export = {
    "paginas": df_paginas.to_dict(orient="records"),
    "links": df_links.to_dict(orient="records"),
    "links_recebidos": df_links_recebidos.to_dict(orient="records"),
    "pagerank": df_pr[["posicao_pagerank", "id", "titulo", "pagerank"]].to_dict(orient="records"),
    "authorities": ranking_authorities[["posicao_authority", "id", "titulo", "authority"]].to_dict(orient="records"),
    "hubs": ranking_hubs[["posicao_hub", "id", "titulo", "hub"]].to_dict(orient="records"),
    "taxa_repeticao": df_repeticao.to_dict(orient="records"),
    "consultas": [],
}

for idx_consulta, consulta_info in enumerate(consultas, start=1):
    consulta = consulta_info["texto"]
    relevantes = consulta_info["relevantes"]

    q = vectorizer.transform([consulta])
    scores_texto = cosine_similarity(q, X).flatten()
    ranking_texto = pd.DataFrame({
        "id": [d["id"] for d in docs], "titulo": [d["titulo"] for d in docs], "score_texto": scores_texto,
    }).sort_values("score_texto", ascending=False).reset_index(drop=True)
    ranking_texto["posicao_texto"] = ranking_texto.index + 1
    ranking_texto["relevante"] = ranking_texto["id"].isin(relevantes)

    df_rank = ranking_texto[["id", "titulo", "score_texto"]].merge(df_pr[["id", "pagerank"]], on="id")
    df_rank = df_rank.merge(df_hits[["id", "hub", "authority"]], on="id")
    df_rank = df_rank.merge(df_repeticao, on="id")
    for col in ["score_texto", "pagerank", "authority"]:
        df_rank[col + "_norm"] = normalizar_coluna(df_rank, col)

    peso_texto, peso_pagerank, peso_authority = 0.60, 0.25, 0.15
    df_rank["score_final"] = (
        peso_texto * df_rank["score_texto_norm"] + peso_pagerank * df_rank["pagerank_norm"]
        + peso_authority * df_rank["authority_norm"]
    )
    ranking_antes = df_rank.sort_values("score_final", ascending=False).reset_index(drop=True)
    ranking_antes["posicao_antes"] = ranking_antes.index + 1
    ranking_antes["relevante"] = ranking_antes["id"].isin(relevantes)

    df_rank["spam_suspeito"] = (
        (df_rank["taxa_repeticao"] > LIMIAR_REPETICAO) & (df_rank["authority_norm"] < LIMIAR_AUTHORITY)
    ).astype(int)
    df_rank["pouco_linkada_relevante"] = (
        (df_rank["score_texto_norm"] >= LIMIAR_TEXTO) & (df_rank["pagerank_norm"] < LIMIAR_PAGERANK)
    ).astype(int)
    df_rank["score_final_melhorado"] = df_rank["score_final"]
    df_rank.loc[df_rank["spam_suspeito"] == 1, "score_final_melhorado"] *= (1 - PENALIDADE_SPAM)
    df_rank.loc[df_rank["pouco_linkada_relevante"] == 1, "score_final_melhorado"] *= (1 + BONUS_POUCO_LINKADA)

    ranking_depois = df_rank.sort_values("score_final_melhorado", ascending=False).reset_index(drop=True)
    ranking_depois["posicao_depois"] = ranking_depois.index + 1
    ranking_depois["relevante"] = ranking_depois["id"].isin(relevantes)

    comparacao = ranking_antes[["id", "titulo", "posicao_antes"]].merge(
        ranking_depois[["id", "posicao_depois", "spam_suspeito", "pouco_linkada_relevante"]], on="id")
    comparacao["mudanca"] = comparacao["posicao_antes"] - comparacao["posicao_depois"]
    comparacao = comparacao.sort_values("posicao_depois").reset_index(drop=True)

    def precision_3(tabela, coluna_id="id"):
        top3 = tabela.head(3)[coluna_id].tolist()
        acertos = sum(p in relevantes for p in top3)
        return top3, acertos, acertos / 3

    top3_texto, acertos_texto, p3_texto = precision_3(ranking_texto)
    top3_antes, acertos_antes, p3_antes = precision_3(ranking_antes)
    top3_depois, acertos_depois, p3_depois = precision_3(ranking_depois)

    export["consultas"].append({
        "consulta": consulta,
        "relevantes": sorted(relevantes),
        "ranking_texto": ranking_texto[["posicao_texto", "id", "titulo", "score_texto", "relevante"]].to_dict(orient="records"),
        "ranking_antes": ranking_antes[["posicao_antes", "id", "titulo", "score_texto_norm", "pagerank_norm",
                                          "authority_norm", "score_final", "relevante"]].to_dict(orient="records"),
        "ranking_depois": ranking_depois[["posicao_depois", "id", "titulo", "score_final", "spam_suspeito",
                                            "pouco_linkada_relevante", "score_final_melhorado", "relevante"]].to_dict(orient="records"),
        "comparacao": comparacao.to_dict(orient="records"),
        "precision": {
            "top3_texto": top3_texto, "p3_texto": p3_texto,
            "top3_antes": top3_antes, "p3_antes": p3_antes,
            "top3_depois": top3_depois, "p3_depois": p3_depois,
        },
    })

with open("resultados.json", "w", encoding="utf-8") as f:
    json.dump(export, f, ensure_ascii=False, indent=2)

print("\n[resultados exportados para resultados.json]")