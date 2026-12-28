# -*- coding: utf-8 -*-
"""
Corre o projeto completo, pela ordem do CRISP-DM:

  Etapa 1  01_analise_exploratoria.py   compreensão dos dados
  Etapa 2  02_preparacao_modelos.py     preparação dos dados e primeiros modelos
  Etapa 3  03_modelacao_avancada.py     validação cruzada, otimização, limiar, teste e interpretação

Uso:
  python main.py            -> tudo, incluindo o GridSearchCV (cerca de 4 minutos)
  python main.py --rapido   -> salta o GridSearchCV e usa os parâmetros guardados (cerca de 1 minuto)

As figuras ficam em figuras/ e as tabelas, o limiar e o modelo final em resultados/.
Machine Learning II - ISLA Gaia - 2026/2027 - Giuliana Avelar Finochio (A22502185)
"""

import sys                                                   # argumentos da linha de comandos
import time                                                  # tempo de cada etapa
import runpy                                                 # corre um script .py como se fosse aberto à parte
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                                        # grava as figuras sem abrir janelas (não bloqueia)

RAIZ = Path(__file__).resolve().parent
ETAPAS = [
    ("Etapa 1 - Compreensão dos dados", "01_analise_exploratoria.py"),
    ("Etapa 2 - Preparação e primeiros modelos", "02_preparacao_modelos.py"),
    ("Etapa 3 - Modelação avançada e avaliação", "03_modelacao_avancada.py"),
]

inicio_total = time.time()
for titulo, script in ETAPAS:
    print("\n" + "=" * 70 + f"\n{titulo}  ({script})\n" + "=" * 70)
    inicio = time.time()
    sys.argv = [script] + [a for a in sys.argv[1:] if a == "--rapido"]   # passa --rapido à etapa 3
    runpy.run_path(str(RAIZ / script), run_name="__main__")
    print(f"\n[{titulo} concluída em {time.time() - inicio:.0f} s]")

print(f"\nProjeto completo em {time.time() - inicio_total:.0f} s. Ver figuras/ e resultados/.")
