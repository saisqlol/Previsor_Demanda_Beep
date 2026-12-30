import sys
from pathlib import Path
import os
import pandas as pd
import matplotlib.pyplot as plt
from sqlalchemy import text
from datetime import datetime, timedelta
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())
# Desabilitar warnings para uma visualização mais limpa
import warnings
warnings.filterwarnings('ignore')
try:
    # Modo Produção (.py / Airflow): Pega a pasta do script e SOBE UM NÍVEL (para POR_AREA)
    DIRETORIO_RAIZ_POR_AREA = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
except NameError:
    # Modo Desenvolvimento (Jupyter): Pega a pasta atual e SOBE UM NÍVEL (para POR_AREA)
    DIRETORIO_RAIZ_POR_AREA = os.path.abspath(os.path.join(os.getcwd(), '..'))

# Adiciona a pasta POR_AREA no path do Python para ele enxergar a 'utils'
if DIRETORIO_RAIZ_POR_AREA not in sys.path:
    sys.path.append(DIRETORIO_RAIZ_POR_AREA)

# Raiz do repositório no sys.path para o módulo único de conexão (no Cloud Run ela já
# está lá, via PYTHONPATH=/app). append, não insert: não muda a resolução dos pacotes 'utils'.
try:
    _RAIZ_REPOSITORIO = str(Path(__file__).resolve().parents[3])
except NameError:
    _RAIZ_REPOSITORIO = str(Path(os.getcwd()).resolve().parents[2])
if _RAIZ_REPOSITORIO not in sys.path:
    sys.path.append(_RAIZ_REPOSITORIO)
from modelo_novo.conexao_banco import conexao, log_modo, encerrar_script, tabela

from utils.functions.funcoes_metricas_avaliacao import calcular_wape
from utils.postgree.subir_dados_banco import subir_df_para_banco
from utils.postgree.base_dados_acessos import (
    acessos_area_bu, acessos_id_area_bu, prophet_resultados_previsoes
)

CAMINHO_RAIZ = os.path.abspath(os.path.join(os.getcwd(), '..'))


# Conexão: modelo_novo/conexao_banco.py escolhe o banco por DB_LEITURA / DB_ESCRITA.
engine_leitura = conexao("leitura")     # dados de origem
engine_controle = conexao("controle")   # releitura das tabelas que o próprio projeto grava
log_modo("POR_AREA")

df_og = pd.read_sql(acessos_id_area_bu(), engine_leitura)
df_og['data'] = pd.to_datetime(df_og['data'])
print(len(df_og))
df = df_og.copy()

# Pegando também a query original apenas para check

df_por_uf = pd.read_sql(acessos_area_bu(), engine_leitura)

# Separando em treino e teste (60 dias anteriores à data de rodagem para teste: [D-60, D-1]),
# a mesma janela usada na validação dos modelos

data_fim_teste = pd.Timestamp(datetime.now().date()) - timedelta(days=1)
data_corte = data_fim_teste - timedelta(days=60)
df_treino = df[df['data'] <= data_corte].copy()
df_teste = df[(df['data'] > data_corte) & (df['data'] <= data_fim_teste)].copy()

# Número de datas de teste
len(df_teste['data'].unique())

# Pegando a previsão do PROPHET

previsao_prophet_bu_uf = pd.read_sql(prophet_resultados_previsoes(), engine_controle)

# checando se as datas batem
set(df_teste['data']) == set(pd.to_datetime(previsao_prophet_bu_uf['data']))

# Convertendo a previsão do Prophet para o mesmo formato de data do df_teste
previsao_prophet_bu_uf['data'] = pd.to_datetime(previsao_prophet_bu_uf['data'], format='%Y-%m-%d')

df_combinado = df_teste.merge(previsao_prophet_bu_uf[['data', 'acessos_previstos', 'id_bu', 'uf']],
                        on=['data','id_bu','uf'], how='left')

# Vamos usar X de 5 a 30 dias
X = [5, 10, 15, 20, 30, 45, 60,90, 120, 180, 365] # Dias de histórico para calcular a proporção

# 1. Inicializar como uma lista vazia para acumular os dicionários
lista_resultados = []

for dias in X:
    print(f"Calculando para X = {dias} dias...")
    # Criar uma cópia do df_combinado para cada valor de X
    df_combinado_X = df_combinado.copy()

    # Calcular a proporção de acessos de cada área dentro da BU/UF nos últimos 'dias' dias do df_treino
    proporcao_acessos = df_treino[df_treino['data'] > (df_treino['data'].max() - timedelta(days=dias))].groupby(['id_bu', 'uf', 'id_area'])['acessos'].sum().reset_index()
    proporcao_acessos = proporcao_acessos.rename(columns={'acessos': 'prop_acessos'})
    proporcao_acessos['prop_acessos'] = proporcao_acessos['prop_acessos'] / proporcao_acessos.groupby(['id_bu', 'uf'])['prop_acessos'].transform('sum')

    # Agora para cada proporção, inserir na previsão do Prophet
    df_combinado_X = df_combinado_X.merge(proporcao_acessos, on=['id_bu', 'uf', 'id_area'], how='left')

    # Colocar como 0 as proporções de áreas novas/sem histórico individual
    df_combinado_X['prop_acessos'] = df_combinado_X['prop_acessos'].fillna(0)

    # --- CORREÇÃO DO VAZAMENTO ---
    # Se a BU/UF INTEIRA não teve acessos em X dias, a soma do grupo será 0.
    # Nesses casos, distribuímos o valor igualmente (1 / quantidade de áreas do grupo) para não perder o volume previsto.
    soma_grupo = df_combinado_X.groupby(['id_bu', 'uf'])['prop_acessos'].transform('sum')

    # Identifica onde o grupo zerou e aplica a divisão uniforme
    qtd_areas_grupo = df_combinado_X.groupby(['id_bu', 'uf'])['id_area'].transform('count')
    df_combinado_X.loc[soma_grupo == 0, 'prop_acessos'] = 1 / qtd_areas_grupo
    # ------------------------------

    # Calcular os acessos previstos finais por área
    df_combinado_X['acessos_previstos_area'] = df_combinado_X['acessos_previstos'] * df_combinado_X['prop_acessos']

    # Avaliar a previsão usando a sua função de WAPE
    wape = calcular_wape(df_combinado_X['acessos'], df_combinado_X['acessos_previstos_area'])

    # Guardar os resultados temporariamente na lista
    lista_resultados.append({'X_dias': dias, 'WAPE': wape})
    print(f"Resultado para X={dias}: WAPE = {wape:.4f}\n")

# 2. Transformar a lista de resultados em um DataFrame do Pandas após o loop
resultados = pd.DataFrame(lista_resultados)

print("--- Tabela Final de Resultados ---")
print(resultados)
print("\n")

# Encontrar o melhor X (aquele que minimiza o WAPE)
melhor_X = resultados.loc[resultados['WAPE'].idxmin(), 'X_dias']
melhor_wape = resultados['WAPE'].min()

print(f" Melhor X: {melhor_X} dias (WAPE: {melhor_wape:.4f})")

# Proporção com melhor X do df completo
dias_melhor_X = int(melhor_X)  # evita erro com numpy.int64 no timedelta

df_janela = df[df['data'] > (df['data'].max() - timedelta(days=dias_melhor_X))].copy()

proporcao_acessos_melhor_X = (
    df_janela
    .groupby(['id_bu', 'uf', 'id_area'], as_index=False)['acessos']
    .sum()
    .rename(columns={'acessos': 'acessos_area'})
    .merge(
        df_janela
        .groupby(['id_bu', 'uf'], as_index=False)['acessos']
        .sum()
        .rename(columns={'acessos': 'total_acessos'}),
        on=['id_bu', 'uf'],
        how='left'
    )
)

proporcao_acessos_melhor_X['prop_acessos'] = (
    proporcao_acessos_melhor_X['acessos_area'] / proporcao_acessos_melhor_X['total_acessos']
)

proporcao_acessos_melhor_X = proporcao_acessos_melhor_X[['id_bu', 'uf', 'id_area', 'prop_acessos']]

# Vendo se estão todas as áreas do df original
areas_originais = set(df['id_area'].unique())
areas_proporcao = set(proporcao_acessos_melhor_X['id_area'].unique())
print(f"Áreas no df original: {len(areas_originais)}")
print(f"Áreas na proporção calculada: {len(areas_proporcao)}")
print(f"Todas as áreas do df original estão na proporção? {'Sim' if areas_originais.issubset(areas_proporcao) else 'Não'}")

dia_rodagem = pd.Timestamp.today().strftime("%Y-%m-%d")
proporcao_acessos_melhor_X['data_rodagem'] = dia_rodagem

print("\n" + "="*50)
print("INICIANDO EXPORTAÇÃO PARA O BANCO DE DADOS...")
print("="*50)

dia_rodagem = pd.Timestamp.today().strftime("%Y-%m-%d")

tabelas = {
    'proporcao_area_uf_bu': proporcao_acessos_melhor_X
}

for nome_tabela, df_alvo in tabelas.items():
    subir_df_para_banco(
        df=df_alvo,
        nome_tabela=nome_tabela,
        data_rodagem=dia_rodagem
    )
print("\n" + "="*50)
print("PIPELINE FINALIZADO!")
print("="*50)

# Falha só no banco novo (com DB_ESCRITA=ambos) sai com código próprio para o orquestrador.
encerrar_script("POR_AREA")
