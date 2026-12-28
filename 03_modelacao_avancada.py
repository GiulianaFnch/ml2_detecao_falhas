# -*- coding: utf-8 -*-
"""
Machine Learning II - CTeSP em Desenvolvimento de Aplicações de Inteligência Artificial - ISLA Gaia - 2026/2027
Tema 8 - "Deteção de falhas ou manutenção preditiva"
Etapa 3 de 3 - Modelação avançada e avaliação (CRISP-DM: modelação e avaliação)

Estudante: Giuliana Avelar Finochio (A22502185)
Dataset: AI4I 2020 Predictive Maintenance Dataset (UCI Machine Learning Repository)
Dados em data/ai4i2020.csv. Usa o módulo comum src/preparacao.py.
Vem depois de: 02_preparacao_modelos.py (lê os resultados dele em resultados/).

O que este script faz:
  1. usa a mesma preparação dos dados do script 02 (módulo comum: mesma divisão e mesmo pipeline);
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

Tempo de execução: cerca de 3 a 4 minutos (por causa do GridSearchCV).
Modo rápido:  python 03_modelacao_avancada.py --rapido
  -> não repete o GridSearchCV e usa os melhores parâmetros guardados em resultados/melhores_parametros.json
     (útil na apresentação; os resultados são os mesmos).

Tudo o que este script calcula fica guardado em resultados/ (tabelas .csv, limiar e modelo final .joblib).
"""

# ---------------------------------------------------------------
# 1. Bibliotecas
# ---------------------------------------------------------------
import sys                                                   # caminho do projeto (para encontrar src/)
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))     # funciona no Spyder, no terminal e no main.py
import time                                                  # medir tempos de treino
import joblib                                                # guardar o modelo final num ficheiro
import numpy as np                                           # contas
import pandas as pd                                          # tabelas
import matplotlib.pyplot as plt                              # gráficos
import seaborn as sns                                        # gráficos estatísticos

from sklearn.model_selection import (StratifiedKFold, cross_validate, cross_val_predict,
                                     GridSearchCV, learning_curve, validation_curve)   # validação cruzada e curvas
from sklearn.dummy import DummyClassifier                    # baseline
from sklearn.linear_model import LogisticRegression          # Regressão Logística
from sklearn.tree import DecisionTreeClassifier              # Árvore de Decisão
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier   # ensembles
from sklearn.inspection import permutation_importance        # importância por permutação
from sklearn.metrics import (f1_score, recall_score, precision_score, accuracy_score,
                             roc_auc_score, average_precision_score, precision_recall_curve,
                             confusion_matrix, ConfusionMatrixDisplay, make_scorer)   # métricas

# Módulo comum: leitura, variáveis criadas, divisão e pipeline (iguais nas 3 etapas)
from src.preparacao import (carregar_dados, criar_variaveis, dividir, criar_pipeline, pesos,
                            guardar_tabela, ler_tabela, guardar_json, ler_json,
                            SEED, NUM, CAT, MODOS, NOMES, PASTA_FIG, PASTA_RES)

pd.set_option("display.width", 200)                          # tabelas completas na consola
pd.set_option("display.max_columns", None)
sns.set_theme(style="whitegrid")                             # estilo dos gráficos
RECALL_MIN = 0.80                                            # restrição de recall do protocolo
RAPIDO = "--rapido" in sys.argv                              # True -> salta o GridSearchCV (no Spyder: RAPIDO = True)
num, cat, modos = NUM, CAT, MODOS                            # 8 numéricas, 1 categórica, 5 tipos de avaria

# ---------------------------------------------------------------
# 2. Ponto de partida: o que a etapa 2 concluiu
# ---------------------------------------------------------------
res_etapa2 = ler_tabela("02_resultados_validacao")           # guardado pelo script 02
if res_etapa2 is not None:
    print("Resultados da etapa 2 (conjunto de validação, F1):")
    print(res_etapa2.pivot_table(index="modelo", columns="experiencia", values="f1").round(3), "\n")
else:
    print("(Ainda não há resultados da etapa 2 em resultados/ - correr primeiro 02_preparacao_modelos.py)\n")

# ---------------------------------------------------------------
# 3. Preparação dos dados (a mesma do script 02, via módulo comum)
# ---------------------------------------------------------------
df_orig = carregar_dados(remover_colunas=False)              # com os tipos de avaria (só para interpretar)
df = criar_variaveis(carregar_dados())                       # sem identificadores nem fuga de dados + 3 derivadas
X_treino, X_val, X_teste, y_treino, y_val, y_teste = dividir(df)   # mesma divisão 70/15/15 (mesma semente)
X_treino, X_val, X_teste = X_treino[num + cat], X_val[num + cat], X_teste[num + cat]   # 8 numéricas + tipo

# Na modelação avançada a validação cruzada substitui o conjunto de validação:
# juntamos treino + validação (85%) para treinar e validar com 5 folds. O teste continua guardado.
X_dev = pd.concat([X_treino, X_val])
y_dev = pd.concat([y_treino, y_val])
print(f"Treino+validação: {len(y_dev)} registos ({y_dev.sum()} avarias) | Teste: {len(y_teste)} ({y_teste.sum()} avarias)")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)   # 5 folds com a mesma % de avarias
metricas = {"f1": "f1", "recall": "recall", "roc_auc": "roc_auc",
            "precision": make_scorer(precision_score, zero_division=0)}   # zero_division evita avisos no baseline

# ---------------------------------------------------------------
# 4. Validação cruzada dos modelos com parâmetros por defeito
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
guardar_tabela(res_cv, "03_cv_defeito")

# ---------------------------------------------------------------
# 5. Otimização de hiperparâmetros (GridSearchCV, scoring = F1)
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
guardados = ler_json("melhores_parametros") if RAPIDO else None
if RAPIDO and guardados is None:
    print("Modo rápido pedido, mas ainda não há parâmetros guardados: corre o GridSearchCV completo.")
for nome, grelha in grelhas.items():
    if guardados is not None:                                # modo rápido: usa os parâmetros já encontrados
        melhores_param[nome] = guardados[nome]
        otimizados[nome] = criar_pipeline(modelos[nome]).set_params(
            **{f"modelo__{k}": v for k, v in guardados[nome].items()}).named_steps["modelo"]
        print(f"{nome}: parâmetros guardados {melhores_param[nome]} (GridSearchCV não repetido)")
        continue
    inicio = time.time()
    gs = GridSearchCV(criar_pipeline(modelos[nome]), grelha, scoring="f1", cv=cv, n_jobs=-1)
    gs.fit(X_dev, y_dev, **pesos(modelos[nome], y_dev))      # procura a melhor combinação
    otimizados[nome] = gs.best_estimator_.named_steps["modelo"]   # modelo com os melhores parâmetros
    melhores_param[nome] = {k.replace("modelo__", ""): v for k, v in gs.best_params_.items()}
    print(f"{nome}: melhores parâmetros {melhores_param[nome]} | F1 (CV) = {gs.best_score_:.3f} "
          f"| {len(gs.cv_results_['params'])} combinações em {time.time() - inicio:.0f} s")

if guardados is None:
    guardar_json(melhores_param, "melhores_parametros")      # para o modo rápido e para o relatório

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
guardar_tabela(res_opt, "03_cv_otimizado")
guardar_tabela(comparacao, "03_comparacao_otimizacao")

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
plt.tight_layout(); plt.savefig(PASTA_FIG / "f3_fig1_cv_otimizacao.png", dpi=200); plt.show()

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
guardar_json({"maior_f1": topo, "margem_dp": float(margem), "empatados": empatados,
              "modelo_final": final_nome}, "escolha_modelo")

# ---------------------------------------------------------------
# 6. Overfitting / underfitting
# ---------------------------------------------------------------
# 6.1 F1 no treino vs. F1 na validação cruzada (diferença grande = overfitting)
gap = pd.DataFrame({
    "F1 treino (defeito)": res_cv.loc[nomes, "f1_treino"], "F1 CV (defeito)": res_cv.loc[nomes, "f1"],
    "F1 treino (otimizado)": res_opt["f1_treino"], "F1 CV (otimizado)": res_opt["f1"],
})
gap["diferença (defeito)"] = gap["F1 treino (defeito)"] - gap["F1 CV (defeito)"]
gap["diferença (otimizado)"] = gap["F1 treino (otimizado)"] - gap["F1 CV (otimizado)"]
print("\nTreino vs. validação cruzada (F1):\n", gap.round(3))
guardar_tabela(gap, "03_overfitting")

# 6.2 Curva de validação: profundidade da Árvore de Decisão (mostra underfitting e overfitting)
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
guardar_tabela(curva_val.set_index("max_depth"), "03_curva_validacao")

# 6.3 Curva de aprendizagem do modelo final (o desempenho melhora com mais dados?)
tamanhos, tr_lc, va_lc = learning_curve(
    criar_pipeline(otimizados[final_nome]), X_dev, y_dev, cv=cv, scoring="f1",
    train_sizes=np.linspace(0.1, 1.0, 6), n_jobs=-1, params=pesos(otimizados[final_nome], y_dev))
axes[1].plot(tamanhos, tr_lc.mean(1), "o-", color="#C44E52", label="Treino")
axes[1].plot(tamanhos, va_lc.mean(1), "o-", color="#4C72B0", label="Validação cruzada")
axes[1].fill_between(tamanhos, va_lc.mean(1) - va_lc.std(1), va_lc.mean(1) + va_lc.std(1), color="#4C72B0", alpha=0.15)
axes[1].set_xlabel("N.º de registos de treino"); axes[1].set_ylabel("F1")
axes[1].set_title(f"Curva de aprendizagem - {final_nome}"); axes[1].legend(); axes[1].set_ylim(0, 1.05)
plt.tight_layout(); plt.savefig(PASTA_FIG / "f3_fig2_overfitting.png", dpi=200); plt.show()
curva_apr = pd.DataFrame({"registos": tamanhos, "F1 treino": tr_lc.mean(1), "F1 CV": va_lc.mean(1)})
print("\nCurva de aprendizagem:\n", curva_apr.round(3))
guardar_tabela(curva_apr.set_index("registos"), "03_curva_aprendizagem")

# ---------------------------------------------------------------
# 7. Limiar de decisão (escolhido SEM usar o teste)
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
guardar_json({"limiar": limiar, "recall_min": RECALL_MIN,
              "cv_limiar": {"f1": float(f1s[i_best]), "recall": float(rec[i_best]), "precision": float(prec[i_best])},
              "cv_0.5": {"f1": float(f1_score(y_dev, prev_05)), "recall": float(recall_score(y_dev, prev_05)),
                         "precision": float(precision_score(y_dev, prev_05))}}, "limiar")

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
plt.tight_layout(); plt.savefig(PASTA_FIG / "f3_fig3_limiar.png", dpi=200); plt.show()

# ---------------------------------------------------------------
# 8. Avaliação final no TESTE (uma única vez)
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
guardar_tabela(res_teste, "03_resultados_teste")

# Guarda o modelo final (pipeline completo + limiar): pode ser usado sem treinar de novo
joblib.dump({"pipeline": final, "limiar": limiar, "modelo": final_nome, "colunas": num + cat},
            PASTA_RES / "modelo_final.joblib")
print("Modelo final guardado em resultados/modelo_final.joblib")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (titulo, prev) in zip(axes, [("Baseline", prev_base), (f"{final_nome} (limiar {limiar_txt})", prev_teste)]):
    ConfusionMatrixDisplay(confusion_matrix(y_teste, prev), display_labels=["Sem avaria", "Avaria"]).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(titulo); ax.set_xlabel("Previsto"); ax.set_ylabel("Real"); ax.grid(False)
plt.tight_layout(); plt.savefig(PASTA_FIG / "f3_fig4_teste.png", dpi=200); plt.show()

# ---------------------------------------------------------------
# 9. Interpretação
# ---------------------------------------------------------------
# 9.1 Importância por permutação no teste: quanto cai o F1 quando baralhamos cada variável
imp = permutation_importance(final, X_teste, y_teste, scoring="f1", n_repeats=10, random_state=SEED, n_jobs=-1)
importancia = pd.DataFrame({"media": imp.importances_mean, "dp": imp.importances_std},
                           index=X_teste.columns).sort_values("media", ascending=False)
print("\nImportância por permutação (queda do F1 no teste):\n", importancia.round(3))
guardar_tabela(importancia, "03_importancia")
fig, ax = plt.subplots(figsize=(7, 4))
imp_plot = importancia.rename(index=NOMES).sort_values("media")
ax.barh(imp_plot.index, imp_plot["media"], xerr=imp_plot["dp"], color="#4C72B0", capsize=3)
ax.set_xlabel("Queda do F1 quando a variável é baralhada"); ax.set_title(f"Importância por permutação - {final_nome} (teste)")
plt.tight_layout(); plt.savefig(PASTA_FIG / "f3_fig5_importancia.png", dpi=200); plt.show()

# 9.2 Recall por tipo de avaria no teste (as colunas TWF... só são usadas aqui, para analisar)
modos_teste = df_orig.loc[X_teste.index, modos]
por_modo = []
for m in modos:
    mask = (modos_teste[m] == 1) & (y_teste == 1)            # só avarias reais (há RNF com falha = 0, ver análise exploratória)
    por_modo.append({"tipo": m, "casos_no_teste": int(mask.sum()),
                     "detetadas": int(prev_teste[mask.values].sum()),
                     "recall": prev_teste[mask.values].mean() if mask.sum() else np.nan})
por_modo = pd.DataFrame(por_modo).set_index("tipo")
print("\nRecall por tipo de avaria (teste):\n", por_modo.round(3))
guardar_tabela(por_modo, "03_recall_por_tipo")
print("Registos RNF no teste com falha = 0 (inconsistência das etiquetas):",
      int(((modos_teste["RNF"] == 1) & (y_teste == 0)).sum()))
sem_modo = (y_teste.values == 1) & (modos_teste.sum(axis=1).values == 0)
print("Avarias no teste sem tipo indicado:", int(sem_modo.sum()), "| detetadas:", int(prev_teste[sem_modo].sum()))

# 9.3 Erros: avarias falhadas (falsos negativos) e falsos alarmes, com as condições de funcionamento
erros = X_teste.copy()
erros["real"], erros["previsto"], erros["prob"] = y_teste.values, prev_teste, prob_teste.round(3)
falhadas = erros[(erros.real == 1) & (erros.previsto == 0)].join(modos_teste)
print("\nAvarias que o modelo falhou (falsos negativos):\n", falhadas.round(2))
guardar_tabela(falhadas, "03_avarias_falhadas")
falsos = erros[(erros.real == 0) & (erros.previsto == 1)]
print("\nFalsos alarmes:", len(falsos))

print("\nFim. Tabelas, limiar e modelo final em resultados/; figuras em figuras/.")
