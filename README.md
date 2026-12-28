# Deteção de falhas com Machine Learning (AI4I 2020)

**Machine Learning II** · CTeSP em Desenvolvimento de Aplicações de Inteligência Artificial · ISLA Gaia · 2026/2027
Giuliana Avelar Finochio (A22502185) · Docente: Jorge Duque
Tema 8: "Deteção de falhas ou manutenção preditiva"

## Objetivo
Prever se uma fresadora industrial vai avariar a partir das suas condições de funcionamento: tipo de produto, temperaturas, velocidade de rotação, binário e desgaste da ferramenta. É um problema de **classificação binária supervisionada**, com classes muito desequilibradas (3,39% de avarias). O projeto segue a metodologia **CRISP-DM**.

## Resultados principais
O modelo final é um **Random Forest** otimizado com `GridSearchCV`, com limiar de decisão de 0,54. No conjunto de teste (1500 registos, 51 avarias), usado uma única vez:

| Métrica | Baseline ("nunca avaria") | Random Forest (limiar 0,54) |
| --- | --- | --- |
| Avarias detetadas | 0 de 51 | **42 de 51** (recall = 0,824) |
| Alarmes falsos | 0 | **2** (precisão = 0,955) |
| F1-score | 0 | **0,884** |
| Accuracy | 0,966 | 0,993 |
| ROC-AUC / PR-AUC | – | 0,985 / 0,901 |

O critério de sucesso definido no início (detetar pelo menos 80% das avarias) foi cumprido. A accuracy do *baseline* mostra porque é que não serve como métrica principal num problema com tão poucas avarias.

<p align="center"><img src="figuras/f3_fig4_teste.png" width="650" alt="Matrizes de confusão no teste: baseline e Random Forest"></p>

## Metodologia (CRISP-DM)
| Fase | O que foi feito | Onde |
| --- | --- | --- |
| Compreensão do negócio | Objetivo, tipo de problema e critério de sucesso (recall ≥ 0,80) | relatório, cap. 1 |
| Compreensão dos dados | Qualidade dos dados, desequilíbrio (3,39% de avarias), relação das variáveis com os 5 tipos de avaria | `01_analise_exploratoria.py` |
| Preparação dos dados | Retirar colunas com fuga de dados, manter os outliers, criar 3 variáveis físicas, divisão estratificada 70/15/15, pipeline sem fuga de dados | `02_preparacao_modelos.py` |
| Modelação | Baseline, Regressão Logística, Árvore de Decisão, Random Forest e Gradient Boosting; validação cruzada de 5 folds; `GridSearchCV`; análise de overfitting | `02` e `03_modelacao_avancada.py` |
| Avaliação | Escolha do modelo (regra de empate definida antes), limiar escolhido sem o teste, teste final, importância por permutação, erros por tipo de avaria | `03_modelacao_avancada.py` |
| Implementação | Código reprodutível, modelo guardado, demonstração e este repositório | `main.py`, `demo.py`, notebook |

### Decisões principais
- **Fuga de dados evitada:** as colunas TWF, HDF, PWF, OSF e RNF dizem o tipo de avaria que já aconteceu, por isso não entram no modelo. O pré-processamento é aprendido só no treino.
- **Variáveis com significado físico:** a diferença de temperaturas, a potência e o produto desgaste × binário correspondem às regras das avarias. Com elas, o F1 do Random Forest na validação subiu de 0,64 para 0,85.
- **Classes desequilibradas:** usou-se `class_weight="balanced"` (e pesos por amostra no Gradient Boosting) e o F1 da classe "avaria" como métrica principal.
- **Escolha do modelo:** o Random Forest (F1 = 0,862 ± 0,023) e o Gradient Boosting (0,863 ± 0,026) ficaram empatados dentro do desvio-padrão. O desempate foi pelo recall (0,826 contra 0,802).
- **Limiar de decisão:** 0,54, escolhido com previsões fora do fold da validação cruzada, nunca com o teste.

## Interpretação e limitações
<p align="center"><img src="figuras/f3_fig5_importancia.png" width="520" alt="Importância das variáveis por permutação"></p>

- As variáveis mais importantes são a velocidade de rotação, a diferença de temperaturas, o desgaste × binário e a potência. Estão todas ligadas às regras físicas das avarias.
- Foram detetadas todas as avarias por sobrecarga (OSF, 15/15) e quase todas as de dissipação de calor (HDF, 17/18) e de potência (PWF, 12/13).
- Das 9 avarias falhadas, 7 são de **desgaste da ferramenta** (TWF). Esta avaria acontece num momento aleatório entre os 200 e os 240 minutos, por isso não é previsível.
- **Limitações:** o dataset é sintético e as avarias aleatórias (RNF) não se conseguem prever. Antes de usar o modelo numa fábrica real, seria preciso validá-lo com dados reais.
- **Uso responsável:** o modelo serve para **apoiar** a decisão de manutenção, não para a substituir. As explicações (importância das variáveis e análise dos erros) ajudam o técnico a perceber cada alerta.

## Estrutura do projeto
```
ml2_detecao_falhas/
├── main.py                       corre as 3 etapas por ordem (opção --rapido)
├── 01_analise_exploratoria.py    Etapa 1 · compreensão do negócio e dos dados
├── 02_preparacao_modelos.py      Etapa 2 · preparação dos dados e primeiros modelos
├── 03_modelacao_avancada.py      Etapa 3 · validação cruzada, otimização, limiar, teste e interpretação
├── demo.py                       demonstração rápida com o modelo guardado
├── notebooks/apresentacao.ipynb  notebook da apresentação (lê os resultados guardados, corre em segundos)
├── src/
│   └── preparacao.py             código partilhado: leitura, variáveis derivadas, divisão e pipeline
├── data/ai4i2020.csv             dataset (UCI, licença CC BY 4.0)
├── figuras/                      gráficos gerados pelos scripts
├── resultados/                   tabelas (.csv), parâmetros (.json) e modelo final (.joblib)
└── relatorio/                    relatório final (Word e PDF, template ISLA)
```

As três etapas estão ligadas:
- usam todas o **mesmo módulo** `src/preparacao.py`, por isso a leitura, as variáveis derivadas, a divisão 70/15/15 e o pipeline são definidos uma só vez;
- cada etapa **guarda os resultados** em `resultados/`, e a etapa seguinte parte deles (por exemplo, o script 03 começa por mostrar o F1 obtido no script 02);
- o modelo final fica guardado em `resultados/modelo_final.joblib`, com o limiar de decisão, e pode ser usado sem voltar a treinar.

## Como executar
1. Guardar a pasta do projeto num sítio local, de preferência não sincronizado com o OneDrive, para evitar erros de *timeout* na leitura do CSV.
2. Instalar as bibliotecas:
   ```bash
   pip install -r requirements.txt
   ```
3. Correr tudo de uma vez:
   ```bash
   python main.py            # completo, com GridSearchCV (cerca de 3 minutos)
   python main.py --rapido   # usa os melhores parâmetros já guardados (cerca de 1 minuto)
   python demo.py            # resumo dos resultados e previsões de exemplo (segundos)
   ```
   Para a apresentação, abrir `notebooks/apresentacao.ipynb` no Jupyter e fazer *Run All*. O notebook não treina nada: mostra as figuras e as tabelas de `resultados/` pela ordem do CRISP-DM e termina com uma demonstração do modelo.
   Em alternativa, abrir os scripts `01`, `02` e `03` no Spyder e corrê-los por ordem. No Spyder, o modo rápido do script 03 ativa-se escrevendo `RAPIDO = True`.

O modo rápido dá exatamente os mesmos resultados, porque só salta a procura dos hiperparâmetros. Usa-se `random_state = 42`, por isso os resultados são sempre os mesmos.

Versões testadas: Python 3.13, pandas 3.0, NumPy 2.5, matplotlib 3.11, seaborn 0.13 e scikit-learn 1.9. O código precisa de scikit-learn 1.4 ou superior.

## Relatório
O relatório completo (32 páginas, template ISLA) está em [`relatorio/`](relatorio/), em Word e em PDF. Inclui o estado da arte, a bibliografia (APA 7), o registo de experiências e de decisões e a declaração de uso de IA.

**Uso de IA:** este trabalho teve o apoio do Claude (Anthropic) na pesquisa bibliográfica, na estruturação, nos comentários e na revisão do código, e na redação e revisão do relatório. Os termos exatos estão na declaração de uso de IA do relatório.

## Fonte dos dados e referências principais
- Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C (licença CC BY 4.0)
- Matzka, S. (2020). Explainable artificial intelligence for predictive maintenance applications. *2020 Third International Conference on Artificial Intelligence for Industries (AI4I)*, 69-74. https://doi.org/10.1109/AI4I49448.2020.00023
- Chapman, P., et al. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*. SPSS Inc.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825-2830.
