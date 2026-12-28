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

## Fonte dos dados
Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C
