# -*- coding: utf-8 -*-
"""
Machine Learning II - CTeSP em Desenvolvimento de Aplicações de Inteligência Artificial - ISLA Gaia - 2026/2027
Tema 8 - "Deteção de falhas ou manutenção preditiva"
Etapa 1 de 3 - Compreensão dos dados e análise exploratória (CRISP-DM: compreensão do negócio e dos dados)

Estudante: Giuliana Avelar Finochio (A22502185)
Dataset: AI4I 2020 Predictive Maintenance Dataset (UCI Machine Learning Repository), em data/ai4i2020.csv

Esta etapa usa o módulo comum src/preparacao.py (leitura dos dados e variáveis criadas).
Guarda as figuras em figuras/ e as tabelas principais em resultados/.
A seguir: 02_preparacao_modelos.py.
"""

# ---------------------------------------------------------------
# 1. Importação das bibliotecas
# ---------------------------------------------------------------
import sys                                                   # caminho do projeto (para encontrar src/)
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))     # funciona no Spyder, no terminal e no main.py
import pandas as pd                # leitura e manipulação de tabelas
import numpy as np                 # operações numéricas
import matplotlib.pyplot as plt    # gráficos
import seaborn as sns              # gráficos estatísticos (por cima do matplotlib)

from src.preparacao import (carregar_dados, criar_variaveis, guardar_tabela,
                            MODOS, PASTA_FIG)   # módulo comum do projeto

sns.set_theme(style="whitegrid")             # estilo visual dos gráficos

# ---------------------------------------------------------------
# 2. Leitura do dataset
# ---------------------------------------------------------------
# carregar_dados(remover_colunas=False) mantém todas as colunas (aqui queremos ver tudo,
# incluindo os identificadores e os tipos de avaria) e troca os nomes por nomes curtos.
df = carregar_dados(remover_colunas=False)
print("Dimensão:", df.shape)                 # n.º de linhas e colunas
print(df.head())                             # primeiras 5 linhas
print(df.dtypes)                             # tipo de dados de cada coluna

# ---------------------------------------------------------------
# 3. Qualidade dos dados
# ---------------------------------------------------------------
print("\nValores omissos por coluna:\n", df.isna().sum())     # contagem de nulos
print("Linhas duplicadas:", df.duplicated().sum())           # linhas repetidas
print("UDI único:", df["UDI"].is_unique)                     # identificador sem repetições

# ---------------------------------------------------------------
# 4. Estatística descritiva das variáveis numéricas
# ---------------------------------------------------------------
num = ["temp_ar", "temp_processo", "velocidade", "binario", "desgaste"]   # features numéricas
NOMES = {                                                    # nomes legíveis para os gráficos
    "temp_ar": "Temperatura do ar [K]", "temp_processo": "Temperatura do processo [K]",
    "velocidade": "Velocidade de rotação [rpm]", "binario": "Binário [Nm]",
    "desgaste": "Desgaste da ferramenta [min]", "dif_temp": "Diferença de temperaturas [K]",
    "potencia": "Potência [W]", "falha": "Falha",
}
descritiva = df[num].describe().T.round(2)                 # média, desvio-padrão, quartis...
print("\nEstatística descritiva:\n", descritiva)
guardar_tabela(descritiva, "01_estatistica_descritiva")    # guarda em resultados/

# ---------------------------------------------------------------
# 5. Variável-alvo e desequilíbrio de classes
# ---------------------------------------------------------------
print("\nDistribuição do alvo:\n", df["falha"].value_counts())
print("Taxa de falha (%):", round(df["falha"].mean() * 100, 2))

modos = MODOS                                                # tipos de falha (NÃO são features)
print("\nOcorrências por modo de falha:\n", df[modos].sum())

# Verificação de consistência entre o alvo e os modos de falha
soma_modos = df[modos].sum(axis=1)                           # n.º de modos ativos por linha
print("Falhas sem modo identificado:", ((df["falha"] == 1) & (soma_modos == 0)).sum())
print("Modo ativo mas falha = 0:", ((df["falha"] == 0) & (soma_modos > 0)).sum())
print("Falhas com mais de um modo:", (soma_modos > 1).sum())

# Taxa de falha por tipo de produto (L, M, H)
print("\nTaxa de falha por tipo (%):\n",
      (df.groupby("tipo")["falha"].mean() * 100).round(2))
print("Contagem por tipo:\n", df["tipo"].value_counts())

# ---------------------------------------------------------------
# 6. Features derivadas (com significado físico)
# ---------------------------------------------------------------
# As mesmas 3 variáveis que o modelo vai usar, definidas no módulo comum:
# dif_temp (falha HDF), potencia (falha PWF) e desgaste_x_binario (falha OSF).
df = criar_variaveis(df)

medias = df.groupby("falha")[num + ["dif_temp", "potencia", "desgaste_x_binario"]].mean().T.round(1)
print("\nMédias por classe (0 = sem falha, 1 = falha):\n", medias)
guardar_tabela(medias, "01_medias_por_classe")

# ---------------------------------------------------------------
# 7. Gráficos
# ---------------------------------------------------------------
# 7.1 Distribuição do alvo
fig, ax = plt.subplots(figsize=(6, 4))
cont = df["falha"].value_counts().sort_index()
ax.bar(["Sem falha (0)", "Falha (1)"], cont.values, color=["#4C72B0", "#C44E52"])
for i, v in enumerate(cont.values):
    ax.text(i, v + 100, f"{v} ({v / len(df):.1%})", ha="center")   # rótulo com n.º e %
ax.set_title("Distribuição da variável-alvo")
ax.set_ylabel("N.º de registos")
plt.tight_layout(); plt.savefig(PASTA_FIG / "fig1_alvo.png", dpi=200); plt.show()

# 7.2 Modos de falha
fig, ax = plt.subplots(figsize=(6, 4))
df[modos].sum().sort_values(ascending=False).plot.bar(ax=ax, color="#C44E52")
ax.set_title("Ocorrências por modo de falha")
ax.set_ylabel("N.º de ocorrências"); ax.set_xlabel("")
plt.xticks(rotation=0)
plt.tight_layout(); plt.savefig(PASTA_FIG / "fig2_modos.png", dpi=200); plt.show()

# 7.3 Histogramas das features numéricas
fig, axes = plt.subplots(2, 3, figsize=(12, 7))
for ax, col in zip(axes.flat, num):
    sns.histplot(df[col], bins=40, ax=ax, color="#4C72B0")
    ax.set_title(NOMES[col]); ax.set_xlabel(""); ax.set_ylabel("Frequência")
axes.flat[-1].axis("off")                                     # 6.º painel vazio
plt.tight_layout(); plt.savefig(PASTA_FIG / "fig3_histogramas.png", dpi=200); plt.show()

# 7.4 Boxplots por classe (comparar falha vs. sem falha)
#     dif_temp e potencia são calculadas na secção 6 apenas para exploração
cols_box = ["velocidade", "binario", "desgaste", "dif_temp", "potencia", "temp_ar"]
fig, axes = plt.subplots(2, 3, figsize=(12, 7))
for ax, col in zip(axes.flat, cols_box):
    sns.boxplot(data=df, x="falha", y=col, ax=ax, hue="falha",
                palette=["#4C72B0", "#C44E52"], legend=False)
    ax.set_title(NOMES[col]); ax.set_xlabel("Falha (0 = não, 1 = sim)"); ax.set_ylabel("")
plt.tight_layout(); plt.savefig(PASTA_FIG / "fig4_boxplots.png", dpi=200); plt.show()

# 7.5 Matriz de correlação
fig, ax = plt.subplots(figsize=(9, 7))
corr = df[num + ["dif_temp", "potencia", "falha"]].corr().rename(index=NOMES, columns=NOMES)
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
ax.set_title("Matriz de correlação (Pearson)")
plt.tight_layout(); plt.savefig(PASTA_FIG / "fig5_correlacao.png", dpi=200); plt.show()

# 7.6 Binário vs. velocidade, colorido por falha
fig, ax = plt.subplots(figsize=(7, 5))
ok, ko = df[df["falha"] == 0], df[df["falha"] == 1]
ax.scatter(ok["velocidade"], ok["binario"], s=4, alpha=0.3, label="Sem falha", color="#4C72B0")
ax.scatter(ko["velocidade"], ko["binario"], s=12, alpha=0.9, label="Falha", color="#C44E52")
ax.set_xlabel("Velocidade de rotação [rpm]"); ax.set_ylabel("Binário [Nm]")
ax.set_title("Binário vs. velocidade: as falhas concentram-se nos extremos")
ax.legend()
plt.tight_layout(); plt.savefig(PASTA_FIG / "fig6_binario_velocidade.png", dpi=200); plt.show()

# 7.7 Taxa de falha por tipo de produto
fig, ax = plt.subplots(figsize=(5, 4))
(df.groupby("tipo")["falha"].mean().reindex(["L", "M", "H"]) * 100).plot.bar(ax=ax, color="#DD8452")
ax.set_ylabel("Taxa de falha (%)"); ax.set_xlabel("Tipo de produto")
ax.set_title("Taxa de falha por tipo de produto")
plt.xticks(rotation=0)
plt.tight_layout(); plt.savefig(PASTA_FIG / "fig7_tipo.png", dpi=200); plt.show()

# ---------------------------------------------------------------
# 8. Observações registadas para a preparação dos dados
# ---------------------------------------------------------------
# - UDI e product_id são identificadores: não têm valor preditivo.
# - TWF, HDF, PWF, OSF e RNF descrevem a falha já ocorrida: não podem ser usadas como preditoras.
# - O alvo está muito desequilibrado (cerca de 3,4% de falhas), o que terá de ser considerado na modelação.
# Próxima etapa: 02_preparacao_modelos.py
