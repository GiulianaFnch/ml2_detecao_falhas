# -*- coding: utf-8 -*-
"""
Demonstração para a apresentação (corre em poucos segundos, sem treinar nada).

1. Mostra o resumo dos resultados guardados em resultados/ pelas três etapas.
2. Carrega o modelo final (resultados/modelo_final.joblib) e prevê o risco de avaria
   para algumas máquinas de exemplo, incluindo uma introduzida pelo utilizador.

Antes, correr uma vez:  python main.py   (ou  python main.py --rapido)
Uso:                    python demo.py
Machine Learning II - ISLA Gaia - 2026/2027 - Giuliana Avelar Finochio (A22502185)
"""

import sys                                                   # caminho do projeto (para encontrar src/)
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))     # funciona no Spyder, no terminal e no main.py
import joblib                                                # ler o modelo guardado
import pandas as pd                                          # tabelas
from src.preparacao import criar_variaveis, ler_tabela, ler_json, PASTA_RES, NOMES

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

def titulo(texto):
    print("\n" + "-" * 70 + f"\n{texto}\n" + "-" * 70)

# ---------------------------------------------------------------
# 1. Resumo do projeto (lido dos resultados guardados)
# ---------------------------------------------------------------
if not (PASTA_RES / "modelo_final.joblib").exists():
    raise SystemExit("Ainda não há resultados. Correr primeiro: python main.py --rapido")

divisao = ler_tabela("02_divisao")
titulo("1. Dados: 10 000 registos, poucas avarias")
print(divisao)

titulo("2. Primeiros modelos (validação): as variáveis derivadas ajudam")
val = ler_tabela("02_resultados_validacao")
print(val.pivot_table(index="modelo", columns="experiencia", values="f1").round(2))

titulo("3. Validação cruzada (5 folds) depois da otimização")
opt = ler_tabela("03_cv_otimizado")[["f1", "f1_dp", "recall", "precision", "f1_treino"]]
print(opt.round(3))
escolha = ler_json("escolha_modelo")
print(f"Empate técnico entre {escolha['empatados']} (diferença de F1 <= dp = {escolha['margem_dp']:.3f})"
      f" -> desempate pelo recall: {escolha['modelo_final']}")

lim = ler_json("limiar")
titulo("4. Limiar de decisão (escolhido na validação cruzada, sem o teste)")
print(f"Limiar = {lim['limiar']:.2f} | F1 CV = {lim['cv_limiar']['f1']:.3f} (com 0,5: {lim['cv_0.5']['f1']:.3f})"
      f" | restrição: recall >= {lim['recall_min']:.2f}")

titulo("5. Teste final (usado uma única vez)")
print(ler_tabela("03_resultados_teste").round(3))

titulo("6. Interpretação")
imp = ler_tabela("03_importancia").rename(index=NOMES).round(3)
print("Importância por permutação (queda do F1):\n", imp.head(5))
print("\nRecall por tipo de avaria:\n", ler_tabela("03_recall_por_tipo").round(2))

# ---------------------------------------------------------------
# 2. Previsões com o modelo guardado
# ---------------------------------------------------------------
guardado = joblib.load(PASTA_RES / "modelo_final.joblib")    # pipeline treinado + limiar
modelo, limiar = guardado["pipeline"], guardado["limiar"]

maquinas = pd.DataFrame([
    # tipo, temp. ar [K], temp. processo [K], velocidade [rpm], binário [Nm], desgaste [min]
    ["M", 298.0, 308.5, 1500, 40.0, 100],    # funcionamento normal
    ["L", 302.5, 310.8, 1300, 55.0, 120],    # pouca diferença de temperatura e rotação baixa (HDF)
    ["L", 299.0, 309.0, 1250, 68.0, 210],    # binário alto com ferramenta gasta (OSF)
    ["H", 298.5, 308.8, 2800, 11.0, 30],     # potência abaixo de 3500 W (PWF)
], columns=["tipo", "temp_ar", "temp_processo", "velocidade", "binario", "desgaste"],
   index=["Normal", "Pouco arrefecimento", "Sobrecarga", "Potência fora do normal"])

def prever(tabela):
    """Acrescenta as variáveis derivadas, calcula a probabilidade e aplica o limiar."""
    X = criar_variaveis(tabela)[guardado["colunas"]]
    prob = modelo.predict_proba(X)[:, 1]
    return pd.DataFrame({"prob_avaria": prob.round(3),
                         "alerta": ["SIM" if p >= limiar else "não" for p in prob]}, index=tabela.index)

limiar_txt = f"{limiar:.2f}".replace(".", ",")              # vírgula decimal (PT)
titulo(f"7. Demonstração: risco de avaria ({guardado['modelo']}, limiar {limiar_txt})")
print(pd.concat([maquinas, prever(maquinas)], axis=1))

# Máquina introduzida durante a apresentação (Enter = sair)
print("\nExperimentar outra máquina? Escrever: tipo temp_ar temp_processo velocidade binario desgaste")
print("Exemplo: L 300 309 1400 60 200   (Enter para sair)")
while True:
    try:
        linha = input("> ").split()
    except EOFError:
        break
    if not linha:
        break
    try:
        valores = [linha[0].upper()] + [float(v) for v in linha[1:6]]
        nova = pd.DataFrame([valores], columns=maquinas.columns, index=["Nova máquina"])
        print(prever(nova))
    except (ValueError, IndexError):
        print("Formato: tipo (L/M/H) e 5 números separados por espaços.")
