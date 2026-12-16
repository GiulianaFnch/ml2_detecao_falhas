# Deteção de falhas com Machine Learning (AI4I 2020)

**Machine Learning II** · CTeSP em Desenvolvimento de Aplicações de Inteligência Artificial · ISLA Gaia · 2026/2027
Giuliana Avelar Finochio (A22502185) · Docente: Jorge Duque
Tema 8: "Deteção de falhas ou manutenção preditiva"

## Objetivo
Prever se uma fresadora industrial vai avariar a partir das suas condições de funcionamento: tipo de produto, temperaturas, velocidade de rotação, binário e desgaste da ferramenta. É um problema de **classificação binária supervisionada**, com classes muito desequilibradas (3,39% de avarias). O projeto segue a metodologia **CRISP-DM**.

## Resultados principais
O modelo final é um **Random Forest** otimizado com `GridSearchCV`, com limiar de decisão de 0,54. No conjunto de teste (1500 registos, 51 avarias):

| Métrica | Valor |
| --- | --- |
| Avarias detetadas | 42 de 51 (recall = 0,824) |
| Alarmes falsos | 2 (precisão = 0,955) |
| F1-score | 0,884 |
| ROC-AUC | 0,985 |

Para comparação, o *baseline* que diz sempre "sem avaria" tem 96,6% de accuracy mas não deteta nenhuma avaria.

## Ficheiros
| Ficheiro | Conteúdo | Fases do CRISP-DM |
| --- | --- | --- |
| `ai4i2020.csv` | Dataset (UCI Machine Learning Repository, licença CC BY 4.0) | – |
| `01_analise_exploratoria.py` | Qualidade dos dados e análise exploratória | Compreensão do negócio e dos dados |
| `02_preparacao_modelos.py` / `.ipynb` | Outliers, variáveis derivadas, divisão treino/validação/teste, pipeline e primeiros modelos | Preparação dos dados e modelação |
| `03_modelacao_avancada.py` / `.ipynb` | Validação cruzada, `GridSearchCV`, overfitting/underfitting, limiar, avaliação no teste e interpretação | Modelação e avaliação |
| `figuras/` | Gráficos gerados pelos scripts | – |
| `relatorio/` | Relatório final (Word e PDF, template ISLA) | – |

Os notebooks têm o mesmo código dos scripts, explicado passo a passo e já executado.

## Como executar
1. Guardar todos os ficheiros na **mesma pasta**, de preferência local e não sincronizada com o OneDrive, para evitar erros de *timeout* na leitura do CSV.
2. Instalar as bibliotecas:
   ```bash
   pip install -r requirements.txt
   ```
3. Correr os scripts por ordem no Spyder (ou `python 01_analise_exploratoria.py`, depois `02` e `03`). Em alternativa, abrir os notebooks no Jupyter e fazer *Run All*.

O script `03` demora entre 5 e 10 minutos, por causa do `GridSearchCV`. Todas as figuras são guardadas em `figuras/`. Usa-se `random_state = 42`, por isso os resultados são sempre os mesmos.

Versões testadas: Python 3.13, pandas 3.0, NumPy 2.5, matplotlib 3.11, seaborn 0.13 e scikit-learn 1.9. O código precisa de scikit-learn 1.4 ou superior.

## Fonte dos dados
Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C
