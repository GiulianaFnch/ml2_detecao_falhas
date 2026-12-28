# -*- coding: utf-8 -*-
"""
Machine Learning II - CTeSP em Desenvolvimento de Aplicações de Inteligência Artificial - ISLA Gaia - 2026/2027
Tema 8 - "Deteção de falhas ou manutenção preditiva"
Etapa 2 de 3 - Preparação dos dados, pipeline e primeiros modelos (CRISP-DM: preparação dos dados e modelação)

Estudante: Giuliana Avelar Finochio (A22502185)
Dataset: AI4I 2020 Predictive Maintenance Dataset (UCI Machine Learning Repository)
Dados em data/ai4i2020.csv. Usa o módulo comum src/preparacao.py.
Vem depois de: 01_analise_exploratoria.py   |   A seguir: 03_modelacao_avancada.py
Guarda as tabelas em resultados/ (lidas pelo script 03 e pelo notebook de apresentação).

Nota: neste script o conjunto de TESTE é separado mas NÃO é usado.
Os modelos são comparados no conjunto de VALIDAÇÃO. O teste fica guardado
para a avaliação final (script 03), para não "espreitarmos" os dados finais.
"""

# ---------------------------------------------------------------
# 1. Importação das bibliotecas
# ---------------------------------------------------------------
import sys                                                   # caminho do projeto (para encontrar src/)
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))     # funciona no Spyder, no terminal e no main.py
import pandas as pd                                          # tabelas de dados
import matplotlib.pyplot as plt                              # gráficos
import seaborn as sns                                        # gráficos estatísticos

from sklearn.feature_selection import mutual_info_classif    # mede a informação de cada variável sobre o alvo
from sklearn.dummy import DummyClassifier                    # modelo "preguiçoso" de referência
from sklearn.linear_model import LogisticRegression          # Regressão Logística
from sklearn.tree import DecisionTreeClassifier              # Árvore de Decisão
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier  # métodos de ensemble
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)  # métricas

# Módulo comum: leitura, variáveis criadas, divisão e pipeline (iguais nas 3 etapas)
from src.preparacao import (carregar_dados, criar_variaveis, dividir, criar_pipeline, pesos,
                            guardar_tabela, SEED, NUM_ORIGINAIS, DERIVADAS, CAT, NOMES, PASTA_FIG)

pd.set_option("display.width", 200)                          # mostra as tabelas completas na consola
pd.set_option("display.max_columns", None)
sns.set_theme(style="whitegrid")                             # estilo dos gráficos

# ---------------------------------------------------------------
# 2. Leitura dos dados e remoção de colunas que não podem ser usadas
# ---------------------------------------------------------------
# carregar_dados() lê o CSV, troca os nomes e retira:
#   UDI e product_id -> identificadores, não têm informação sobre avarias;
#   TWF, HDF, PWF, OSF, RNF -> dizem o tipo de avaria: fuga de dados (já contêm a resposta).
df = carregar_dados()
print("Dimensão:", df.shape)
print("Colunas que ficam:", list(df.columns))

# ---------------------------------------------------------------
# 4. Valores omissos
# ---------------------------------------------------------------
print("\nValores omissos por coluna:\n", df.isna().sum())   # confirma que não há nulos
# Mesmo sem nulos, o Pipeline inclui um SimpleImputer (mediana): se no futuro chegarem
# dados com valores em falta, o modelo continua a funcionar. A mediana é aprendida só no treino.

# ---------------------------------------------------------------
# 5. Outliers (método IQR)
# ---------------------------------------------------------------
num_orig = NUM_ORIGINAIS                                     # 5 numéricas originais
linhas = []                                                  # guarda o resumo por variável
for col in num_orig:
    q1, q3 = df[col].quantile([0.25, 0.75])                  # 1.º e 3.º quartis
    iqr = q3 - q1                                            # amplitude interquartil
    lim_inf, lim_sup = q1 - 1.5 * iqr, q3 + 1.5 * iqr        # limites do método IQR
    mask = (df[col] < lim_inf) | (df[col] > lim_sup)         # registos fora dos limites
    taxa = df.loc[mask, "falha"].mean() * 100 if mask.sum() else 0   # % de avarias nesses registos
    linhas.append([col, round(lim_inf, 1), round(lim_sup, 1), int(mask.sum()), round(taxa, 1)])
outliers = pd.DataFrame(linhas, columns=["variavel", "lim_inf", "lim_sup", "n_outliers", "taxa_falha_%"])
print("\nOutliers (IQR):\n", outliers)
guardar_tabela(outliers.set_index("variavel"), "02_outliers")
# Decisão: NÃO remover. Os valores extremos são fisicamente possíveis e é precisamente
# aí que acontecem muitas avarias (ex.: binário alto). Removê-los apagava exemplos de falha.

# Gráfico: boxplots das variáveis com outliers
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sns.boxplot(data=df, x="falha", y="velocidade", hue="falha", palette=["#4C72B0", "#C44E52"], legend=False, ax=axes[0])
sns.boxplot(data=df, x="falha", y="binario", hue="falha", palette=["#4C72B0", "#C44E52"], legend=False, ax=axes[1])
axes[0].set_title("Velocidade de rotação [rpm]"); axes[1].set_title("Binário [Nm]")
for ax in axes: ax.set_xlabel("Falha (0 = não, 1 = sim)"); ax.set_ylabel("")
plt.tight_layout(); plt.savefig(PASTA_FIG / "f2_fig1_outliers.png", dpi=200); plt.show()

# ---------------------------------------------------------------
# 6. Construção de novas variáveis (feature engineering)
# ---------------------------------------------------------------
# Cálculos linha a linha (não aprendem nada com os dados), por isso podem ser feitos antes da divisão.
# dif_temp -> avaria HDF; potencia -> avaria PWF; desgaste_x_binario -> avaria OSF (ver src/preparacao.py)
df = criar_variaveis(df)
derivadas = DERIVADAS

# ---------------------------------------------------------------
# 7. Separação X / y e divisão treino / validação / teste (70/15/15)
# ---------------------------------------------------------------
# dividir(): 1.º corte 70% treino / 30% temporário; 2.º corte o temporário ao meio
# -> 15% validação e 15% teste. stratify mantém a % de avarias em cada parte.
X_treino, X_val, X_teste, y_treino, y_val, y_teste = dividir(df)

divisao = pd.DataFrame({
    "registos": [len(y_treino), len(y_val), len(y_teste)],
    "avarias": [int(y_treino.sum()), int(y_val.sum()), int(y_teste.sum())],
    "taxa_%": [round(y_treino.mean() * 100, 2), round(y_val.mean() * 100, 2), round(y_teste.mean() * 100, 2)],
}, index=["treino", "validacao", "teste"])
print("\nDivisão dos dados:\n", divisao)
guardar_tabela(divisao, "02_divisao")

# ---------------------------------------------------------------
# 8. Seleção de características (só com o TREINO)
# ---------------------------------------------------------------
# Informação mútua: mede quanto cada variável "diz" sobre a avaria, mesmo em relações não lineares.
X_mi = X_treino.copy()
X_mi["tipo"] = X_mi["tipo"].map({"L": 0, "M": 1, "H": 2})   # codificação simples só para este cálculo
mi = mutual_info_classif(X_mi, y_treino, discrete_features=[c == "tipo" for c in X_mi.columns],
                         random_state=SEED)
mi = pd.Series(mi, index=X_mi.columns).sort_values(ascending=False)
print("\nInformação mútua (treino):\n", mi.round(4))
guardar_tabela(mi.rename("informacao_mutua").to_frame(), "02_informacao_mutua")
fig, ax = plt.subplots(figsize=(7, 4))
mi.rename(index=NOMES).sort_values().plot.barh(ax=ax, color="#4C72B0")
ax.set_xlabel("Informação mútua com a avaria"); ax.set_title("Importância das variáveis (conjunto de treino)")
plt.tight_layout(); plt.savefig(PASTA_FIG / "f2_fig2_informacao_mutua.png", dpi=200); plt.show()

# Dois conjuntos de variáveis a comparar
cat = CAT                                                    # variável categórica (tipo)
conj_originais = num_orig                                    # 5 numéricas originais (+ tipo)
conj_completo = num_orig + derivadas                         # originais + 3 derivadas (+ tipo)

# ---------------------------------------------------------------
# 9. Pipeline de pré-processamento
# ---------------------------------------------------------------
# Definido em src/preparacao.py (criar_preprocessamento / criar_pipeline):
#   numéricas -> mediana (SimpleImputer) + normalização (StandardScaler);
#   tipo -> one-hot (L, M, H -> 3 colunas de 0/1).
# Tudo é aprendido SÓ no treino (fit) e depois aplicado à validação (transform).

# ---------------------------------------------------------------
# 10. Primeiros modelos (parâmetros por defeito)
# ---------------------------------------------------------------
# class_weight="balanced": dá mais peso aos erros na classe rara (avaria).
modelos = {
    "Baseline (classe mais frequente)": DummyClassifier(strategy="most_frequent"),
    "Regressão Logística": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
    "Árvore de Decisão": DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
    "Random Forest": RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),   # não tem class_weight -> usamos sample_weight
}

def avaliar(nome, modelo, colunas_num):
    """Treina o pipeline no treino e avalia na validação. Devolve métricas e o pipeline treinado."""
    pipe = criar_pipeline(modelo, colunas_num)                         # pré-processamento + modelo
    Xtr, Xv = X_treino[colunas_num + cat], X_val[colunas_num + cat]   # só as colunas do conjunto escolhido
    pipe.fit(Xtr, y_treino, **pesos(modelo, y_treino))                 # fit SÓ no treino (GB usa sample_weight)
    prev = pipe.predict(Xv)                                            # previsões na validação
    return {
        "modelo": nome,
        "accuracy": accuracy_score(y_val, prev),
        "precision": precision_score(y_val, prev, zero_division=0),
        "recall": recall_score(y_val, prev),
        "f1": f1_score(y_val, prev),
        "avarias_detetadas": f"{int(((prev == 1) & (y_val == 1)).sum())}/{int(y_val.sum())}",
        "alarmes_falsos": int(((prev == 1) & (y_val == 0)).sum()),
    }, pipe, prev

# 10.1 Experiência 1: os 5 modelos com as variáveis originais
res1, pipes1, prevs1 = [], {}, {}
for nome, modelo in modelos.items():
    r, p, pv = avaliar(nome, modelo, conj_originais)
    res1.append(r); pipes1[nome] = p; prevs1[nome] = pv
res1 = pd.DataFrame(res1).set_index("modelo")
print("\nExperiência 1 - variáveis originais (validação):\n", res1.round(3))

# 10.2 Experiência 2: os mesmos modelos com as variáveis derivadas
res2, pipes2, prevs2 = [], {}, {}
for nome, modelo in modelos.items():
    if nome.startswith("Baseline"):
        continue                                                       # o baseline não muda
    r, p, pv = avaliar(nome, modelo, conj_completo)
    res2.append(r); pipes2[nome] = p; prevs2[nome] = pv
res2 = pd.DataFrame(res2).set_index("modelo")
print("\nExperiência 2 - originais + derivadas (validação):\n", res2.round(3))

# 10.3 Comparação do F1 nas duas experiências
comp = pd.DataFrame({"F1 originais": res1["f1"].drop(res1.index[0]),
                     "F1 com derivadas": res2["f1"]})
print("\nComparação do F1:\n", comp.round(3))

# Guarda as duas experiências numa só tabela (usada pelo script 03 e pelo notebook)
res_val = pd.concat([res1.assign(experiencia="E1 originais"), res2.assign(experiencia="E2 com derivadas")])
guardar_tabela(res_val, "02_resultados_validacao")

# Gráfico: recall e F1 por modelo (experiência 2)
fig, ax = plt.subplots(figsize=(8, 4))
plot = pd.concat([res1.loc[[res1.index[0]], ["recall", "f1"]], res2[["recall", "f1"]]])
plot.rename(columns={"recall": "Recall", "f1": "F1-score"}).plot.bar(ax=ax, color=["#C44E52", "#4C72B0"])
ax.set_ylim(0, 1.1); ax.set_ylabel("Valor na validação"); ax.set_xlabel("")
ax.set_title("Primeiros modelos: recall e F1 (com variáveis derivadas)")
for cont in ax.containers:
    ax.bar_label(cont, fmt="%.2f", fontsize=8, padding=2)          # escreve o valor em cima de cada barra
plt.xticks(rotation=15, ha="right")
plt.tight_layout(); plt.savefig(PASTA_FIG / "f2_fig3_comparacao.png", dpi=200); plt.show()

# Matrizes de confusão de TODOS os modelos (experiência 2; o baseline é igual nas duas)
melhor = res2["f1"].idxmax()                                           # modelo com maior F1
print("\nMelhor modelo na validação (F1):", melhor)
todas = [("Baseline", prevs1[res1.index[0]])] + [(n, prevs2[n]) for n in res2.index]
fig, axes = plt.subplots(2, 3, figsize=(13, 8))                          # grelha 2 x 3
for ax, (titulo, prev) in zip(axes.flat, todas):
    ConfusionMatrixDisplay(confusion_matrix(y_val, prev), display_labels=["Sem avaria", "Avaria"]).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(titulo); ax.set_xlabel("Previsto"); ax.set_ylabel("Real"); ax.grid(False)
axes.flat[-1].axis("off")                                              # 6.º espaço vazio
plt.tight_layout(); plt.savefig(PASTA_FIG / "f2_fig4_matrizes.png", dpi=200); plt.show()

# ---------------------------------------------------------------
# 11. Notas para a modelação avançada (próxima etapa: 03_modelacao_avancada.py)
# ---------------------------------------------------------------
# - Validação cruzada estratificada (StratifiedKFold) para resultados mais estáveis.
# - Otimização de hiperparâmetros (GridSearchCV) do melhor modelo.
# - Ajuste do limiar de decisão e avaliação final, UMA vez, no conjunto de teste.
# - Interpretação: importância das variáveis e erros por tipo de avaria.
