# -*- coding: utf-8 -*-
"""
Módulo comum do projeto: tudo o que as três etapas partilham.

Machine Learning II - CTeSP em Desenvolvimento de Aplicações de Inteligência Artificial - ISLA Gaia - 2026/2027
Tema 8 - "Deteção de falhas ou manutenção preditiva"
Estudante: Giuliana Avelar Finochio (A22502185)

Aqui ficam, definidos UMA única vez:
  - os caminhos das pastas (dados, figuras, resultados);
  - a leitura dos dados e os nomes curtos das colunas;
  - a remoção das colunas que não podem ser usadas;
  - as três variáveis criadas a partir da física das avarias;
  - a divisão treino / validação / teste (70/15/15);
  - o pipeline de pré-processamento.

Assim, os scripts 01, 02 e 03 usam exatamente os mesmos dados e a mesma preparação.
"""

from pathlib import Path                                     # caminhos que funcionam em Windows e macOS
import json                                                  # guardar parâmetros em texto
import numpy as np                                           # contas
import pandas as pd                                          # tabelas
from sklearn.model_selection import train_test_split         # divisão dos dados
from sklearn.compose import ColumnTransformer                # numéricas e categóricas em separado
from sklearn.pipeline import Pipeline                        # pré-processamento + modelo num só objeto
from sklearn.impute import SimpleImputer                     # valores omissos (mediana)
from sklearn.preprocessing import StandardScaler, OneHotEncoder   # normalização e codificação
from sklearn.ensemble import GradientBoostingClassifier      # para saber quando usar sample_weight
from sklearn.utils.class_weight import compute_sample_weight # pesos por amostra

# ---------------------------------------------------------------
# Caminhos e constantes
# ---------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent.parent                # pasta principal do projeto
DADOS = RAIZ / "data" / "ai4i2020.csv"                       # ficheiro do dataset
PASTA_FIG = RAIZ / "figuras"                                 # onde se guardam os gráficos
PASTA_RES = RAIZ / "resultados"                              # onde se guardam tabelas e o modelo final
PASTA_FIG.mkdir(exist_ok=True)                               # cria as pastas se não existirem
PASTA_RES.mkdir(exist_ok=True)

SEED = 42                                                    # semente fixa: resultados reproduzíveis

MODOS = ["TWF", "HDF", "PWF", "OSF", "RNF"]                  # tipos de avaria (só para interpretar)
NUM_ORIGINAIS = ["temp_ar", "temp_processo", "velocidade", "binario", "desgaste"]
DERIVADAS = ["dif_temp", "potencia", "desgaste_x_binario"]   # variáveis criadas
NUM = NUM_ORIGINAIS + DERIVADAS                              # 8 numéricas usadas no modelo final
CAT = ["tipo"]                                               # 1 categórica

NOMES = {                                                    # nomes legíveis para gráficos e tabelas
    "temp_ar": "Temperatura do ar", "temp_processo": "Temperatura do processo",
    "velocidade": "Velocidade de rotação", "binario": "Binário", "desgaste": "Desgaste",
    "tipo": "Tipo de produto", "dif_temp": "Diferença de temperaturas",
    "potencia": "Potência", "desgaste_x_binario": "Desgaste × binário", "falha": "Falha",
}

# ---------------------------------------------------------------
# Leitura e limpeza
# ---------------------------------------------------------------
def carregar_dados(remover_colunas=True):
    """Lê o CSV e troca os nomes das colunas por nomes curtos.

    remover_colunas=True tira os identificadores (UDI, Product ID) e os tipos de avaria
    (TWF, HDF, PWF, OSF, RNF), que já contêm a resposta: usá-los seria fuga de dados.
    Com False ficam todas as colunas (útil na análise exploratória e na interpretação).
    """
    df = pd.read_csv(DADOS)
    df = df.rename(columns={
        "Product ID": "product_id", "Type": "tipo",
        "Air temperature [K]": "temp_ar", "Process temperature [K]": "temp_processo",
        "Rotational speed [rpm]": "velocidade", "Torque [Nm]": "binario",
        "Tool wear [min]": "desgaste", "Machine failure": "falha",
    })
    if remover_colunas:
        df = df.drop(columns=["UDI", "product_id"] + MODOS)
    return df

def criar_variaveis(df):
    """Acrescenta as 3 variáveis com significado físico (contas linha a linha, sem fuga de dados)."""
    df = df.copy()
    df["dif_temp"] = df["temp_processo"] - df["temp_ar"]                    # falta de arrefecimento (HDF)
    df["potencia"] = df["binario"] * df["velocidade"] * 2 * np.pi / 60      # potência em W (PWF)
    df["desgaste_x_binario"] = df["desgaste"] * df["binario"]               # sobrecarga (OSF)
    return df

# ---------------------------------------------------------------
# Divisão dos dados
# ---------------------------------------------------------------
def dividir(df):
    """Divide em treino (70%), validação (15%) e teste (15%), mantendo a % de avarias (stratify).

    Devolve X_treino, X_val, X_teste, y_treino, y_val, y_teste.
    Com a mesma semente, os mesmos registos vão sempre para o mesmo conjunto.
    """
    X = df.drop(columns="falha")                                            # preditoras
    y = df["falha"]                                                         # alvo
    X_treino, X_temp, y_treino, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y)               # 70% / 30%
    X_val, X_teste, y_val, y_teste = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp)  # 15% / 15%
    return X_treino, X_val, X_teste, y_treino, y_val, y_teste

# ---------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------
def criar_preprocessamento(colunas_num=None):
    """Numéricas -> mediana + normalização; tipo de produto -> one-hot.

    Tudo é aprendido só com os dados de treino de cada experiência (fit), e apenas
    aplicado aos dados de avaliação (transform): é isto que evita a fuga de dados.
    """
    colunas_num = NUM if colunas_num is None else colunas_num
    return ColumnTransformer([
        ("num", Pipeline([("imputacao", SimpleImputer(strategy="median")),
                          ("normalizacao", StandardScaler())]), colunas_num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])

def criar_pipeline(modelo, colunas_num=None):
    """Junta o pré-processamento e o modelo num só Pipeline."""
    return Pipeline([("pre", criar_preprocessamento(colunas_num)), ("modelo", modelo)])

def pesos(modelo, y):
    """O Gradient Boosting não tem class_weight: usa sample_weight com o mesmo efeito."""
    if isinstance(modelo, GradientBoostingClassifier):
        return {"modelo__sample_weight": compute_sample_weight("balanced", y)}
    return {}

# ---------------------------------------------------------------
# Guardar e ler resultados entre etapas
# ---------------------------------------------------------------
def guardar_tabela(tabela, nome):
    """Guarda uma tabela em resultados/<nome>.csv (é daqui que saem os números do relatório)."""
    tabela.to_csv(PASTA_RES / f"{nome}.csv", encoding="utf-8")

def ler_tabela(nome):
    """Lê uma tabela guardada por uma etapa anterior (ou None se ainda não existir)."""
    caminho = PASTA_RES / f"{nome}.csv"
    return pd.read_csv(caminho, index_col=0) if caminho.exists() else None

def guardar_json(dados, nome):
    """Guarda parâmetros (por exemplo, os melhores hiperparâmetros) em resultados/<nome>.json."""
    (PASTA_RES / f"{nome}.json").write_text(json.dumps(dados, indent=2, ensure_ascii=False), encoding="utf-8")

def ler_json(nome):
    caminho = PASTA_RES / f"{nome}.json"
    return json.loads(caminho.read_text(encoding="utf-8")) if caminho.exists() else None
