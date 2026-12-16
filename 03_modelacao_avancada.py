# -*- coding: utf-8 -*-
"""
Machine Learning II - CTeSP em Desenvolvimento de Aplicações de Inteligência Artificial - ISLA Gaia - 2026/2027
Tema 8 - "Deteção de falhas ou manutenção preditiva"
Etapa 3 - Modelação avançada e avaliação (CRISP-DM: modelação e avaliação)

Estudante: Giuliana Avelar Finochio (A22502185)
Dataset: AI4I 2020 Predictive Maintenance Dataset (UCI Machine Learning Repository)
Ficheiro esperado na mesma pasta do script: ai4i2020.csv

O que este script faz:
  1. repete a preparação dos dados (mesma divisão e mesmo pipeline do script 02);
  2. compara os modelos com validação cruzada estratificada (5 folds);
  3. otimiza os hiperparâmetros com GridSearchCV;
  4. analisa overfitting/underfitting (treino vs. validação cruzada e curvas);
  5. escolhe o limiar de decisão SEM usar o teste;
  6. avalia o modelo final UMA única vez no conjunto de teste;
  7. interpreta o modelo (importância por permutação e erros por tipo de avaria).

Protocolo experimental (definido antes de ver os resultados):
  - métrica principal: F1 da classe "avaria";
  - restrição: recall >= 0,80 (detetar pelo menos 80% das avarias);
  - referência: baseline que prevê sempre "sem avaria";
  - um modelo só é considerado melhor se a diferença de F1 for maior do que o desvio-padrão entre folds.

Tempo de execução aproximado: 5 a 10 minutos (por causa do GridSearchCV).
"""

# ---------------------------------------------------------------
# 1. Bibliotecas
# ---------------------------------------------------------------
import os                                                    # pastas
import time                                                  # medir tempos de treino
import numpy as np                                           # contas
import pandas as pd                                          # tabelas
import matplotlib.pyplot as plt                              # gráficos
import seaborn as sns                                        # gráficos estatísticos

from sklearn.model_selection import (train_test_split, StratifiedKFold, cross_validate,
                                     cross_val_predict, GridSearchCV, learning_curve,
                                     validation_curve)       # divisão, validação cruzada e curvas
from sklearn.compose import ColumnTransformer                # numéricas e categóricas em separado
from sklearn.pipeline import Pipeline                        # pré-processamento + modelo num só objeto
from sklearn.impute import SimpleImputer                     # valores omissos (mediana)
from sklearn.preprocessing import StandardScaler, OneHotEncoder   # normalização e codificação
from sklearn.dummy import DummyClassifier                    # baseline
from sklearn.linear_model import LogisticRegression          # Regressão Logística
from sklearn.tree import DecisionTreeClassifier              # Árvore de Decisão
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier   # ensembles
from sklearn.utils.class_weight import compute_sample_weight # pesos por amostra (Gradient Boosting)
from sklearn.inspection import permutation_importance        # importância por permutação
from sklearn.metrics import (f1_score, recall_score, precision_score, accuracy_score,
                             roc_auc_score, average_precision_score, precision_recall_curve,
                             confusion_matrix, ConfusionMatrixDisplay, make_scorer)   # métricas

SEED = 42                                                    # resultados reproduzíveis
pd.set_option("display.width", 200)                          # tabelas completas na consola
pd.set_option("display.max_columns", None)
sns.set_theme(style="whitegrid")                             # estilo dos gráficos
PASTA_FIG = "figuras"                                        # pasta das figuras
os.makedirs(PASTA_FIG, exist_ok=True)
RECALL_MIN = 0.80                                            # restrição de recall do protocolo

# ---------------------------------------------------------------
# 2. Preparação dos dados (igual ao script 02)
# ---------------------------------------------------------------
df_orig = pd.read_csv("ai4i2020.csv")                        # dados originais (guardados para a interpretação)
df = df_orig.rename(columns={
    "Product ID": "product_id", "Type": "tipo",
    "Air temperature [K]": "temp_ar", "Process temperature [K]": "temp_processo",
    "Rotational speed [rpm]": "velocidade", "Torque [Nm]": "binario",
    "Tool wear [min]": "desgaste", "Machine failure": "falha",
})
modos = ["TWF", "HDF", "PWF", "OSF", "RNF"]                  # tipos de avaria (só para interpretar)
df = df.drop(columns=["UDI", "product_id"] + modos)          # identificadores e fuga de dados
df["dif_temp"] = df["temp_processo"] - df["temp_ar"]         # variáveis derivadas (script 02)
df["potencia"] = df["binario"] * df["velocidade"] * 2 * np.pi / 60
df["desgaste_x_binario"] = df["desgaste"] * df["binario"]

num = ["temp_ar", "temp_processo", "velocidade", "binario", "desgaste",
       "dif_temp", "potencia", "desgaste_x_binario"]         # 8 numéricas (conjunto completo)
cat = ["tipo"]                                               # 1 categórica
X = df[num + cat]                                            # preditoras
y = df["falha"]                                              # alvo

# Mesma divisão 70/15/15 do script 02 (mesma semente -> mesmos registos em cada conjunto)
X_treino, X_temp, y_treino, y_temp = train_test_split(X, y, test_size=0.30, random_state=SEED, stratify=y)
X_val, X_teste, y_val, y_teste = train_test_split(X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp)

# Na modelação avançada a validação cruzada substitui o conjunto de validação:
# juntamos treino + validação (85%) para treinar e validar com 5 folds. O teste continua guardado.
X_dev = pd.concat([X_treino, X_val])
y_dev = pd.concat([y_treino, y_val])
print(f"Treino+validação: {len(y_dev)} registos ({y_dev.sum()} avarias) | Teste: {len(y_teste)} ({y_teste.sum()} avarias)")

def criar_preprocessamento():
    """Numéricas -> mediana + normalização; tipo -> one-hot (aprendido só nos dados de treino de cada fold)."""
    return ColumnTransformer([
        ("num", Pipeline([("imputacao", SimpleImputer(strategy="median")),
                          ("normalizacao", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])

def criar_pipeline(modelo):
    """Junta o pré-processamento e o modelo num só Pipeline."""
    return Pipeline([("pre", criar_preprocessamento()), ("modelo", modelo)])

def pesos(modelo, y_):
    """O Gradient Boosting não tem class_weight: usamos sample_weight com o mesmo efeito."""
    if isinstance(modelo, GradientBoostingClassifier):
        return {"modelo__sample_weight": compute_sample_weight("balanced", y_)}
    return {}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)   # 5 folds com a mesma % de avarias
metricas = {"f1": "f1", "recall": "recall", "roc_auc": "roc_auc",
            "precision": make_scorer(precision_score, zero_division=0)}   # zero_division evita avisos no baseline

# ---------------------------------------------------------------
# 3. Validação cruzada dos modelos com parâmetros por defeito
# ---------------------------------------------------------------
modelos = {
    "Baseline": DummyClassifier(strategy="most_frequent"),
    "Regressão Logística": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
    "Árvore de Decisão": DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
    "Random Forest": RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
}

def validar(nome, modelo):
    """Validação cruzada de 5 folds; devolve média e desvio-padrão no teste de cada fold e o F1 no treino."""
    inicio = time.time()
    r = cross_validate(criar_pipeline(modelo), X_dev, y_dev, cv=cv, scoring=metricas,
                       return_train_score=True, params=pesos(modelo, y_dev))
    linha = {"modelo": nome}
    for m in metricas:
        linha[m] = r[f"test_{m}"].mean()                     # média nos 5 folds
        linha[m + "_dp"] = r[f"test_{m}"].std()              # desvio-padrão entre folds
    linha["f1_treino"] = r["train_f1"].mean()                # F1 nos dados de treino de cada fold
    linha["tempo_s"] = time.time() - inicio
    return linha

res_cv = pd.DataFrame([validar(n, m) for n, m in modelos.items()]).set_index("modelo")
print("\nValidação cruzada (5 folds) - parâmetros por defeito:\n", res_cv.round(3))

# ---------------------------------------------------------------
# 4. Otimização de hiperparâmetros (GridSearchCV, scoring = F1)
# ---------------------------------------------------------------
grelhas = {
    "Regressão Logística": {"modelo__C": [0.01, 0.1, 1, 10]},
    "Árvore de Decisão": {"modelo__max_depth": [4, 6, 8, 10, None],
                          "modelo__min_samples_leaf": [1, 5, 10]},
    "Random Forest": {"modelo__n_estimators": [100, 300],
                      "modelo__max_depth": [10, 20, None],
                      "modelo__min_samples_leaf": [1, 3, 5]},
    "Gradient Boosting": {"modelo__n_estimators": [100, 200],
                          "modelo__learning_rate": [0.05, 0.1, 0.2],
                          "modelo__max_depth": [3, 5]},
}
otimizados, melhores_param = {}, {}
for nome, grelha in grelhas.items():
    inicio = time.time()
    gs = GridSearchCV(criar_pipeline(modelos[nome]), grelha, scoring="f1", cv=cv, n_jobs=-1)
    gs.fit(X_dev, y_dev, **pesos(modelos[nome], y_dev))      # procura a melhor combinação
    otimizados[nome] = gs.best_estimator_.named_steps["modelo"]   # modelo com os melhores parâmetros
    melhores_param[nome] = {k.replace("modelo__", ""): v for k, v in gs.best_params_.items()}
    print(f"{nome}: melhores parâmetros {melhores_param[nome]} | F1 (CV) = {gs.best_score_:.3f} "
          f"| {len(gs.cv_results_['params'])} combinações em {time.time() - inicio:.0f} s")

# Validação cruzada dos modelos otimizados (mesmos folds -> comparação justa)
res_opt = pd.DataFrame([validar(n, m) for n, m in otimizados.items()]).set_index("modelo")
comparacao = pd.DataFrame({
    "F1 por defeito": res_cv.loc[res_opt.index, "f1"],
    "F1 otimizado": res_opt["f1"],
    "dp otimizado": res_opt["f1_dp"],
    "Recall otimizado": res_opt["recall"],
    "Precisão otimizada": res_opt["precision"],
    "ROC-AUC otimizado": res_opt["roc_auc"],
})
print("\nAntes e depois da otimização (validação cruzada):\n", comparacao.round(3))

# Gráfico: F1 (média ± desvio-padrão) por modelo, antes e depois da otimização
fig, ax = plt.subplots(figsize=(9, 4.5))
nomes = list(res_opt.index)
xpos = np.arange(len(nomes))
ax.bar(xpos - 0.2, res_cv.loc[nomes, "f1"], 0.4, yerr=res_cv.loc[nomes, "f1_dp"], capsize=4,
       color="#9DB4D8", label="Parâmetros por defeito")
ax.bar(xpos + 0.2, res_opt["f1"], 0.4, yerr=res_opt["f1_dp"], capsize=4, color="#4C72B0", label="Otimizado")
for i, n in enumerate(nomes):
    ax.text(i + 0.2, res_opt.loc[n, "f1"] + res_opt.loc[n, "f1_dp"] + 0.02, f"{res_opt.loc[n, 'f1']:.2f}",
            ha="center", fontsize=9)
ax.set_xticks(xpos); ax.set_xticklabels(nomes)
ax.set_ylim(0, 1.05); ax.set_ylabel("F1 (média dos 5 folds)")
ax.set_title("Validação cruzada: F1 antes e depois da otimização (barras de erro = desvio-padrão)")
ax.legend(loc="upper left")
plt.tight_layout(); plt.savefig(f"{PASTA_FIG}/f3_fig1_cv_otimizacao.png", dpi=200); plt.show()

# Escolha do modelo final (regra do protocolo):
#  - o modelo com maior F1 só "ganha" se a vantagem for maior do que o desvio-padrão entre folds;
#  - se vários modelos estiverem dentro dessa margem (empate técnico), desempata o recall,
#    porque neste problema deixar passar uma avaria é o erro mais grave.
ordem = res_opt["f1"].sort_values(ascending=False)
topo = ordem.index[0]
margem = res_opt.loc[topo, "f1_dp"]                                    # variação entre folds do 1.º
empatados = [m for m in ordem.index if ordem.iloc[0] - ordem[m] <= margem]   # modelos equivalentes
final_nome = res_opt.loc[empatados, "recall"].idxmax()                 # desempate pelo recall
print(f"\nMaior F1: {topo} ({ordem.iloc[0]:.3f}, dp = {margem:.3f}). Modelos equivalentes: {empatados}")
print(f"Modelo final (desempate pelo recall): {final_nome} | F1 = {res_opt.loc[final_nome, 'f1']:.3f}, "
      f"recall = {res_opt.loc[final_nome, 'recall']:.3f}")

# ---------------------------------------------------------------
# 5. Overfitting / underfitting
# ---------------------------------------------------------------
# 5.1 F1 no treino vs. F1 na validação cruzada (diferença grande = overfitting)
gap = pd.DataFrame({
    "F1 treino (defeito)": res_cv.loc[nomes, "f1_treino"], "F1 CV (defeito)": res_cv.loc[nomes, "f1"],
    "F1 treino (otimizado)": res_opt["f1_treino"], "F1 CV (otimizado)": res_opt["f1"],
})
gap["diferença (defeito)"] = gap["F1 treino (defeito)"] - gap["F1 CV (defeito)"]
gap["diferença (otimizado)"] = gap["F1 treino (otimizado)"] - gap["F1 CV (otimizado)"]
print("\nTreino vs. validação cruzada (F1):\n", gap.round(3))

# 5.2 Curva de validação: profundidade da Árvore de Decisão (mostra underfitting e overfitting)
profundidades = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]
tr, va = validation_curve(criar_pipeline(DecisionTreeClassifier(class_weight="balanced", random_state=SEED)),
                          X_dev, y_dev, param_name="modelo__max_depth", param_range=profundidades,
                          cv=cv, scoring="f1", n_jobs=-1)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(profundidades, tr.mean(axis=1), "o-", color="#C44E52", label="Treino")
axes[0].plot(profundidades, va.mean(axis=1), "o-", color="#4C72B0", label="Validação cruzada")
axes[0].fill_between(profundidades, va.mean(1) - va.std(1), va.mean(1) + va.std(1), color="#4C72B0", alpha=0.15)
axes[0].set_xlabel("Profundidade máxima da árvore (max_depth)"); axes[0].set_ylabel("F1")
axes[0].set_title("Curva de validação - Árvore de Decisão"); axes[0].legend(); axes[0].set_ylim(0, 1.05)
curva_val = pd.DataFrame({"max_depth": profundidades, "F1 treino": tr.mean(1), "F1 CV": va.mean(1)})
print("\nCurva de validação (Árvore de Decisão):\n", curva_val.round(3))

# 5.3 Curva de aprendizagem do modelo final (o desempenho melhora com mais dados?)
tamanhos, tr_lc, va_lc = learning_curve(
    criar_pipeline(otimizados[final_nome]), X_dev, y_dev, cv=cv, scoring="f1",
    train_sizes=np.linspace(0.1, 1.0, 6), n_jobs=-1, params=pesos(otimizados[final_nome], y_dev))
axes[1].plot(tamanhos, tr_lc.mean(1), "o-", color="#C44E52", label="Treino")
axes[1].plot(tamanhos, va_lc.mean(1), "o-", color="#4C72B0", label="Validação cruzada")
axes[1].fill_between(tamanhos, va_lc.mean(1) - va_lc.std(1), va_lc.mean(1) + va_lc.std(1), color="#4C72B0", alpha=0.15)
axes[1].set_xlabel("N.º de registos de treino"); axes[1].set_ylabel("F1")
axes[1].set_title(f"Curva de aprendizagem - {final_nome}"); axes[1].legend(); axes[1].set_ylim(0, 1.05)
plt.tight_layout(); plt.savefig(f"{PASTA_FIG}/f3_fig2_overfitting.png", dpi=200); plt.show()
curva_apr = pd.DataFrame({"registos": tamanhos, "F1 treino": tr_lc.mean(1), "F1 CV": va_lc.mean(1)})
print("\nCurva de aprendizagem:\n", curva_apr.round(3))

# ---------------------------------------------------------------
# 6. Limiar de decisão (escolhido SEM usar o teste)
# ---------------------------------------------------------------
# Probabilidades "fora do fold": cada registo é previsto por um modelo que não o viu no treino.
modelo_final = otimizados[final_nome]
prob_oof = cross_val_predict(criar_pipeline(modelo_final), X_dev, y_dev, cv=cv, method="predict_proba",
                             params=pesos(modelo_final, y_dev))[:, 1]
prec, rec, lim = precision_recall_curve(y_dev, prob_oof)
f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)       # F1 para cada limiar possível
validos = rec[:-1] >= RECALL_MIN                                       # limiares que cumprem recall >= 0,80
i_best = np.argmax(np.where(validos, f1s, -1))                         # melhor F1 entre os válidos
limiar = float(lim[i_best])
limiar_txt = f"{limiar:.2f}".replace(".", ",")                         # texto com vírgula decimal (PT)
print(f"\nLimiar escolhido: {limiar:.3f} | na validação cruzada: F1 = {f1s[i_best]:.3f}, "
      f"recall = {rec[i_best]:.3f}, precisão = {prec[i_best]:.3f}")
prev_05 = (prob_oof >= 0.5).astype(int)
print(f"Com o limiar 0,5: F1 = {f1_score(y_dev, prev_05):.3f}, recall = {recall_score(y_dev, prev_05):.3f}, "
      f"precisão = {precision_score(y_dev, prev_05):.3f}")

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(lim, prec[:-1], color="#4C72B0", label="Precisão")
ax.plot(lim, rec[:-1], color="#C44E52", label="Recall")
ax.plot(lim, f1s, color="#55A868", label="F1")
ax.axvline(0.5, color="grey", ls=":", label="Limiar 0,5")
ax.axvline(limiar, color="black", ls="--", label=f"Limiar escolhido ({limiar_txt})")
ax.axhline(RECALL_MIN, color="#C44E52", ls=":", alpha=0.5)
ax.set_xlabel("Limiar de decisão (probabilidade de avaria)"); ax.set_ylabel("Valor")
ax.set_title(f"Precisão, recall e F1 por limiar - {final_nome} (validação cruzada)")
ax.legend(loc="lower left", fontsize=8); ax.set_ylim(0, 1.05)
plt.tight_layout(); plt.savefig(f"{PASTA_FIG}/f3_fig3_limiar.png", dpi=200); plt.show()

# ---------------------------------------------------------------
# 7. Avaliação final no TESTE (uma única vez)
# ---------------------------------------------------------------
final = criar_pipeline(modelo_final)
final.fit(X_dev, y_dev, **pesos(modelo_final, y_dev))                 # treino com treino + validação
prob_teste = final.predict_proba(X_teste)[:, 1]
prev_teste = (prob_teste >= limiar).astype(int)                       # aplica o limiar escolhido
prev_teste_05 = (prob_teste >= 0.5).astype(int)
baseline = criar_pipeline(DummyClassifier(strategy="most_frequent")).fit(X_dev, y_dev)
prev_base = baseline.predict(X_teste)

def resumo(nome, y_real, prev, prob=None):
    """Métricas de uma previsão no teste."""
    tn, fp, fn, tp = confusion_matrix(y_real, prev).ravel()
    return {"modelo": nome, "accuracy": accuracy_score(y_real, prev),
            "precision": precision_score(y_real, prev, zero_division=0), "recall": recall_score(y_real, prev),
            "f1": f1_score(y_real, prev), "roc_auc": roc_auc_score(y_real, prob) if prob is not None else np.nan,
            "pr_auc": average_precision_score(y_real, prob) if prob is not None else np.nan,
            "avarias_detetadas": f"{tp}/{tp + fn}", "alarmes_falsos": fp}

res_teste = pd.DataFrame([
    resumo("Baseline", y_teste, prev_base),
    resumo(f"{final_nome} (limiar 0,5)", y_teste, prev_teste_05, prob_teste),
    resumo(f"{final_nome} (limiar {limiar_txt})", y_teste, prev_teste, prob_teste),
]).set_index("modelo")
print("\nResultados no TESTE:\n", res_teste.round(3))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (titulo, prev) in zip(axes, [("Baseline", prev_base), (f"{final_nome} (limiar {limiar_txt})", prev_teste)]):
    ConfusionMatrixDisplay(confusion_matrix(y_teste, prev), display_labels=["Sem avaria", "Avaria"]).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(titulo); ax.set_xlabel("Previsto"); ax.set_ylabel("Real"); ax.grid(False)
plt.tight_layout(); plt.savefig(f"{PASTA_FIG}/f3_fig4_teste.png", dpi=200); plt.show()

# ---------------------------------------------------------------
# 8. Interpretação
# ---------------------------------------------------------------
# 8.1 Importância por permutação no teste: quanto cai o F1 quando baralhamos cada variável
imp = permutation_importance(final, X_teste, y_teste, scoring="f1", n_repeats=10, random_state=SEED, n_jobs=-1)
NOMES = {"temp_ar": "Temperatura do ar", "temp_processo": "Temperatura do processo",
         "velocidade": "Velocidade de rotação", "binario": "Binário", "desgaste": "Desgaste",
         "tipo": "Tipo de produto", "dif_temp": "Diferença de temperaturas",
         "potencia": "Potência", "desgaste_x_binario": "Desgaste × binário"}
importancia = pd.DataFrame({"media": imp.importances_mean, "dp": imp.importances_std},
                           index=X_teste.columns).sort_values("media", ascending=False)
print("\nImportância por permutação (queda do F1 no teste):\n", importancia.round(3))
fig, ax = plt.subplots(figsize=(7, 4))
imp_plot = importancia.rename(index=NOMES).sort_values("media")
ax.barh(imp_plot.index, imp_plot["media"], xerr=imp_plot["dp"], color="#4C72B0", capsize=3)
ax.set_xlabel("Queda do F1 quando a variável é baralhada"); ax.set_title(f"Importância por permutação - {final_nome} (teste)")
plt.tight_layout(); plt.savefig(f"{PASTA_FIG}/f3_fig5_importancia.png", dpi=200); plt.show()

# 8.2 Recall por tipo de avaria no teste (as colunas TWF... só são usadas aqui, para analisar)
modos_teste = df_orig.loc[X_teste.index, modos]
por_modo = []
for m in modos:
    mask = (modos_teste[m] == 1) & (y_teste == 1)            # só avarias reais (há RNF com falha = 0, ver análise exploratória)
    por_modo.append({"tipo": m, "casos_no_teste": int(mask.sum()),
                     "detetadas": int(prev_teste[mask.values].sum()),
                     "recall": prev_teste[mask.values].mean() if mask.sum() else np.nan})
por_modo = pd.DataFrame(por_modo).set_index("tipo")
print("\nRecall por tipo de avaria (teste):\n", por_modo.round(3))
print("Registos RNF no teste com falha = 0 (inconsistência das etiquetas):",
      int(((modos_teste["RNF"] == 1) & (y_teste == 0)).sum()))
sem_modo = (y_teste.values == 1) & (modos_teste.sum(axis=1).values == 0)
print("Avarias no teste sem tipo indicado:", int(sem_modo.sum()), "| detetadas:", int(prev_teste[sem_modo].sum()))

# 8.3 Erros: avarias falhadas (falsos negativos) e falsos alarmes, com as condições de funcionamento
erros = X_teste.copy()
erros["real"], erros["previsto"], erros["prob"] = y_teste.values, prev_teste, prob_teste.round(3)
falhadas = erros[(erros.real == 1) & (erros.previsto == 0)].join(modos_teste)
print("\nAvarias que o modelo falhou (falsos negativos):\n", falhadas.round(2))
falsos = erros[(erros.real == 0) & (erros.previsto == 1)]
print("\nFalsos alarmes:", len(falsos))
