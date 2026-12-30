# %%
import sys
from pathlib import Path
import os
import re
import joblib
import itertools
import numpy as np
import pandas as pd
import seaborn as sns
from datetime import datetime
import matplotlib.pyplot as plt
from sqlalchemy import text
from datetime import datetime, timedelta
from dotenv import load_dotenv, find_dotenv
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_percentage_error, r2_score,mean_absolute_error,mean_squared_error
import logging
load_dotenv(find_dotenv())
# Desabilitar warnings para uma visualização mais limpa
import warnings
warnings.filterwarnings('ignore')
try:
    # Modo Produção (.py / Airflow): Pega a pasta do script e SOBE UM NÍVEL (para PROPHET)
    DIRETORIO_RAIZ_PROPHET = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
except NameError:
    # Modo Desenvolvimento (Jupyter): Pega a pasta atual e SOBE UM NÍVEL (para PROPHET)
    DIRETORIO_RAIZ_PROPHET = os.path.abspath(os.path.join(os.getcwd(), '..'))

# Adiciona a pasta PROPHET no path do Python para ele enxergar a 'utils'
if DIRETORIO_RAIZ_PROPHET not in sys.path:
    sys.path.append(DIRETORIO_RAIZ_PROPHET)

# Raiz do repositório no sys.path para o módulo único de conexão (no Cloud Run ela já
# está lá, via PYTHONPATH=/app). append, não insert: não muda a resolução dos pacotes 'utils'.
try:
    _RAIZ_REPOSITORIO = str(Path(__file__).resolve().parents[3])
except NameError:
    _RAIZ_REPOSITORIO = str(Path(os.getcwd()).resolve().parents[2])
if _RAIZ_REPOSITORIO not in sys.path:
    sys.path.append(_RAIZ_REPOSITORIO)
from modelo_novo.conexao_banco import conexao, log_modo, encerrar_script, tabela

from utils.functions.funcoes_de_plot import plotar_real_vs_previsto, plotar_futuro_oficial, analisar_vies
from utils.functions.funcoes_metricas_avaliacao import calcular_wape, calcular_wpe, calcular_mape, extrair_p_valor_residuos
from utils.postgree.subir_dados_banco import subir_df_para_banco
from utils.functions.eventos import flag_black_friday, data_black_friday, DIAS_APOS_BLACK_FRIDAY
# Utilizadores
from utils.analisadores_estatisticos import (
    detectar_outliers_iqr_sazonal_por_serie,
    tratar_outliers_serie
)
from utils.postgree.base_dados_acessos import (
    acessos_area_bu
)

from prophet import Prophet

CAMINHO_RAIZ = os.path.abspath(os.path.join(os.getcwd(), '..'))
caminho_feriados = os.path.join(CAMINHO_RAIZ, 'utils', 'Calendario_Feriados', 'feriados.csv')

# Conexão: modelo_novo/conexao_banco.py escolhe o banco por DB_LEITURA / DB_ESCRITA.
engine_leitura = conexao("leitura")     # dados de origem
engine_controle = conexao("controle")   # releitura das tabelas que o próprio projeto grava
log_modo("PROPHET")

df_og = pd.read_sql(acessos_area_bu(), engine_leitura)
df_og['data'] = pd.to_datetime(df_og['data'])
print(len(df_og))
df = df_og.copy()
# # Ajustes de 2024
# O histórico de visitas de 2024 é dado interno e não acompanha o repositório. Sem o
# arquivo, os acessos seguem sem o ajuste de 2024.
caminho_beeps_2024 = "../utils/Beeps_2024.csv"
if os.path.exists(caminho_beeps_2024):
    beeps_2024 = pd.read_csv(caminho_beeps_2024)

    # Transformando a coluna de data para data, sem horário
    beeps_2024['data'] = pd.to_datetime(beeps_2024['data']).dt.date
    beeps_2024['cont_beep'] = 1

    beeps_por_data = beeps_2024.groupby('data')['cont_beep'].sum().reset_index()

    df_agrupado = df.groupby('data')['acessos'].sum().reset_index()

    # Juntando a essa base os acessos do dataframe original, para comparar os beeps com os acessos
    # transformado a data de beeps_por_data em data
    beeps_por_data['data'] = pd.to_datetime(beeps_por_data['data'])
    beeps_datas_acessos = pd.merge(beeps_por_data, df_agrupado, on='data', how='left')

    # Marcando as datas em que o número de acessos é menor que 500, para ver se tem alguma relação com os beeps
    beeps_datas_acessos['acessos_menores_500'] = beeps_datas_acessos['acessos'] < 500

    # Calculando a razão entre beeps e acessos, quando acessos_menors_500 for false
    razao_beeps_acessos = beeps_datas_acessos[beeps_datas_acessos['acessos_menores_500'] == False]['acessos'].sum() / beeps_datas_acessos[beeps_datas_acessos['acessos_menores_500'] == False]['cont_beep'].sum()

    # Aplicando essa razao se acessos for menor que 500, c.c, manter o normal
    beeps_datas_acessos['acessos_ajustados'] = beeps_datas_acessos.apply(lambda row: row['cont_beep'] * razao_beeps_acessos if row['acessos_menores_500'] == True else row['acessos'], axis=1)

    # Calculando para cada data em que houve ajuste, o delta (mult) do ajuste

    beeps_datas_acessos['delta_ajuste'] = beeps_datas_acessos.apply(lambda row: row['acessos_ajustados'] / row['acessos'] if row['acessos_menores_500'] == True else 1, axis=1)

    # colocando esse fator no df_original, para ajustar os acessos do df_original, caso a data seja uma das datas em que no df de 2024 teve menos de 500 acessos, ajustar o número de acessos usando a razão calculada, caso contrário, manter o número original de acessos
    df = pd.merge(df, beeps_datas_acessos[['data', 'delta_ajuste']], on='data', how='left')

    # Multiplicando o número de acessos pelo delta_ajuste, para ajustar os acessos do df original
    df['acessos'] = df.apply(lambda row: row['acessos'] * row['delta_ajuste'] if pd.notna(row['delta_ajuste']) else row['acessos'], axis=1)
else:
    print("[AVISO] Beeps_2024.csv não encontrado: ajuste de 2024 ignorado.")

# # Removendo outliers

df_rj = df[df['uf'] == 'RJ'].copy()
df_sp = df[df['uf'] == 'SP'].copy()
df_df = df[df['uf'] == 'DF'].copy()

df_com_outliers_rj = detectar_outliers_iqr_sazonal_por_serie(
    df=df_rj,
    colunas_serie=['id_bu', 'uf'],
    coluna_valor='acessos',
    coluna_data='data',
    sazonalidade='dia_semana'
)

df_com_outliers_sp = detectar_outliers_iqr_sazonal_por_serie(
    df=df_sp,
    colunas_serie=['id_bu', 'uf'],
    coluna_valor='acessos',
    coluna_data='data',
    sazonalidade='dia_semana'
)

df_com_outliers_df = detectar_outliers_iqr_sazonal_por_serie(
    df=df_df,
    colunas_serie=['id_bu', 'uf'],
    coluna_valor='acessos',
    coluna_data='data',
    sazonalidade='dia_semana'
)

# A Black Friday é um pico real e recorrente: se for cortada como outlier, o modelo
# não tem como aprender o efeito do evento.
for _df_outliers in (df_com_outliers_rj, df_com_outliers_sp, df_com_outliers_df):
    _df_outliers.loc[flag_black_friday(_df_outliers['data']) == 1, 'is_outlier'] = False

df_tratado_rj = tratar_outliers_serie(df_com_outliers_rj, metodo='clipping')
df_tratado_sp = tratar_outliers_serie(df_com_outliers_sp, metodo='clipping')
df_tratado_df = tratar_outliers_serie(df_com_outliers_df, metodo='clipping')

# Juntar todos os df_tratado em um único df_tratado
df_tratado = pd.concat([df_tratado_rj, df_tratado_sp, df_tratado_df], ignore_index=True)
# Fazer coluna identificando se a data é fim de semana ou dia útil
df['dia_semana'] = df['data'].dt.dayofweek
df['tipo_dia'] = df['dia_semana'].apply(lambda x: 'fim_de_semana' if x >= 5 else 'dia_util')


df = df_tratado.copy()

df_feriados = pd.read_csv(caminho_feriados,delimiter=';')
df_feriados.rename(columns={'Data': 'data'}, inplace=True)

df_feriados['data'] = pd.to_datetime(df_feriados['data'], format='%d/%m/%Y')

# Colocando as datas faltantes como 0
data_min = df['data'].min()
data_max = df['data'].max()
todas_as_datas = pd.date_range(start=data_min, end=data_max)

# Criar um DataFrame só com as datas
df_datas = pd.DataFrame({'data': todas_as_datas})

# Pegar todas as combinações ÚNICAS de id_bu e uf que existem na sua base
# (Assim não criamos lojas em estados que não existem)
combinacoes_bu_uf = df[['id_bu', 'uf']].drop_duplicates()

# Criar o "esqueleto" completo fazendo um Produto Cartesiano (Cross Join)
# Isso vai gerar uma linha para CADA data para CADA combinação de id_bu e uf
grid_completo = df_datas.merge(combinacoes_bu_uf, how='cross')

# Fazer um Left Join (mesclar) do esqueleto com os seus dados reais
df = grid_completo.merge(df, on=['data', 'id_bu', 'uf'], how='left')

# 6. Preencher os valores vazios (NaN) gerados nos dias sem dados com 0
# Substitua 'valor' pelas colunas numéricas do seu DataFrame
df['acessos'] = df['acessos'].fillna(0)

# # Montando a base no estilo do Prophet

# Agrupar por data, id_bu e uf, somando os acessos
df_bu_uf = df.groupby(['data', 'id_bu', 'uf'])['acessos'].sum().reset_index()

df_prophet = df_bu_uf.copy()
df_prophet = df_prophet.rename(columns={"data": "ds", "acessos": "y"})

# Preencher datas faltantes com 0, para evitar problemas no modelo do prophet
datas_completas = pd.date_range(start=df_prophet['ds'].min(), end=df_prophet['ds'].max(), freq='D')

# Completar datas por combinação (id_bu, uf) para evitar índice duplicado em 'ds'
chaves_series = df_prophet[['id_bu', 'uf']].drop_duplicates()
calendario = pd.DataFrame({'ds': datas_completas})

base_completa = calendario.merge(chaves_series, how='cross')

df_prophet = (
    base_completa
    .merge(df_prophet, on=['ds', 'id_bu', 'uf'], how='left')
    .sort_values(['id_bu', 'uf', 'ds'])
    .reset_index(drop=True)
)

df_prophet['y'] = df_prophet['y'].fillna(0)


# O mesmo para os feriados
# Colocando as colunas do df de feriados de acordo com o prohet
feriados_prophet = df_feriados.rename(columns={"data": "ds", "Feriado": "holiday","UF": "uf"})

# Adicionando windows móveis para os feriados, para tentar capturar o efeito dos feriados nos dias próximos aos feriados

# Criando a coluna base com 0, ou seja, sem janela para os feriados
feriados_prophet["lower_window"] = 0
feriados_prophet["upper_window"] = 0

# Vamos setar que se o feriado é na terça-feira, então temos uma janela "lower window" de 2 dias, ou seja, segunda e terça-feira,
# e se o feriado é na quinta-feira, então temos uma janela "lower window" de 2 dias, ou seja, quinta e sexta-feira

feriados_prophet.loc[feriados_prophet["ds"].dt.weekday == 1, "lower_window"] = -1
feriados_prophet.loc[feriados_prophet["ds"].dt.weekday == 3, "upper_window"] = 1

# Vamos também adicionar uma janela para o final do ano, entre 25 de dezembro e 1 de janeiro,
# para tentar capturar o efeito dos feriados de final de ano
feriados_prophet.loc[(feriados_prophet["ds"].dt.month == 12) & (feriados_prophet["ds"].dt.day >= 25), "upper_window"] = 7

# Black Friday como evento (equivalente à exógena is_black_friday dos outros modelos).
# A janela vai de sexta a segunda; o Prophet estima um efeito para cada um desses dias.
feriados_black_friday = pd.DataFrame([
    {'ds': data_black_friday(ano), 'holiday': 'Black Friday', 'uf': uf,
     'lower_window': 0, 'upper_window': DIAS_APOS_BLACK_FRIDAY}
    for ano in range(2022, 2031)
    for uf in feriados_prophet['uf'].unique()
])
feriados_prophet = pd.concat([feriados_prophet, feriados_black_friday], ignore_index=True)

# ## Dividindo a série temporal em treino e teste

# Dividir a série temporal em treino e teste, usando os 60 dias anteriores à data de rodagem
# como teste: [D-60, D-1]. A janela é ancorada na data de rodagem (e não no fim do histórico)
# para que todos os modelos sejam avaliados exatamente nos mesmos dias.

data_fim = pd.Timestamp.today().normalize() - timedelta(days=1)
data_inicio_teste = data_fim - timedelta(days=60)
df_treino = df_prophet[df_prophet['ds'] <= data_inicio_teste]
df_teste = df_prophet[df_prophet['ds'] > data_inicio_teste]

# -------------------------------------------------------------------
# BASE DE TESTE ORIGINAL (sem ajuste de beeps nem tratamento de outliers)
# Usada apenas para comparação/avaliação de métricas e exportação
# -------------------------------------------------------------------
df_og_prophet = (
    df_og
    .groupby(['data', 'id_bu', 'uf'])['acessos']
    .sum()
    .reset_index()
    .rename(columns={'data': 'ds', 'acessos': 'y'})
)
df_og_prophet['ds'] = pd.to_datetime(df_og_prophet['ds'])
df_teste_original = df_og_prophet[(df_og_prophet['ds'] > data_inicio_teste) & (df_og_prophet['ds'] <= data_fim)].copy()

# -------------------------------------------------------------------
# JANELA DE VALIDAÇÃO (usada só para escolher os hiperparâmetros)
# Os 60 dias imediatamente anteriores ao teste. O grid search não pode olhar a
# janela de teste: se os parâmetros forem escolhidos pelo erro do teste, o erro
# reportado nesse mesmo teste fica otimista e favorece o Prophet no ranking.
# -------------------------------------------------------------------
data_inicio_validacao = data_inicio_teste - timedelta(days=60)
df_treino_grid = df_prophet[df_prophet['ds'] <= data_inicio_validacao]
df_validacao_original = df_og_prophet[(df_og_prophet['ds'] > data_inicio_validacao) & (df_og_prophet['ds'] <= data_inicio_teste)].copy()

# # Fazendo o treino do modelo

np.random.seed(42) # Garante o mesmo resultado exato nas simulações

# ==========================================
# 0. BLINDAGEM CONTRA LOGS E WARNINGS (PROPHET, STAN E PANDAS)
# ==========================================
warnings.filterwarnings('ignore')
pd.options.mode.chained_assignment = None
logging.getLogger('cmdstanpy').setLevel(logging.ERROR)
logging.getLogger('prophet').setLevel(logging.ERROR)

# Captura a data de hoje para a coluna de rodagem e nome do arquivo
data_hoje = pd.Timestamp.today().strftime("%Y-%m-%d")

# ==========================================
# 1. DEFINIÇÃO DO GRID DE HIPERPARAMETROS
# ==========================================
param_grid = {
    'changepoint_prior_scale': [0.01, 0.05, 0.1, 0.25, 0.5],
    'holidays_prior_scale': [0.1, 1.0, 10.0],
    'seasonality_prior_scale': [0.01, 0.1, 1.0, 10.0],
    'seasonality_mode': ['multiplicative']
}

all_params = [dict(zip(param_grid.keys(), v)) for v in itertools.product(*param_grid.values())]
grid_resultados = []

print(f"Iniciando Grid Search para {len(all_params)} combinações em 6 séries temporais...\n")

# Acesso não pode ser negativo. Efeitos multiplicativos fortes (ex.: a janela de fim de
# ano dos feriados) podem levar o yhat abaixo de zero, então toda previsão do Prophet,
# de validação, teste ou futuro, é limitada em 0.
def prever_sem_negativos(modelo, datas):
    previsao = modelo.predict(datas)
    colunas = [c for c in ('yhat', 'yhat_lower', 'yhat_upper') if c in previsao.columns]
    previsao[colunas] = previsao[colunas].clip(lower=0)
    return previsao

# ==========================================
# 2. LOOP DO GRID SEARCH (BUSCA DOS PARÂMETROS)
# ==========================================
for i, params in enumerate(all_params):
    total_abs_error = 0
    total_actual = 0

    for (bu, uf), _ in df_bu_uf.groupby(['id_bu', 'uf']):
        feriados_prophet_uf = feriados_prophet[feriados_prophet['uf'] == uf]
        df_serie_treino = df_treino_grid[(df_treino_grid['id_bu'] == bu) & (df_treino_grid['uf'] == uf)]
        # Usa os dados originais (sem ajuste de beeps/outliers) da janela de VALIDAÇÃO para o WAPE
        df_validacao_uf = df_validacao_original[(df_validacao_original['id_bu'] == bu) & (df_validacao_original['uf'] == uf)]

        if len(df_serie_treino) == 0 or len(df_validacao_uf) == 0:
            continue

        modelo = Prophet(
            yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False,
            holidays=feriados_prophet_uf, **params
        )
        modelo.fit(df_serie_treino)
        futuro = modelo.make_future_dataframe(periods=60, freq='D')
        previsao = prever_sem_negativos(modelo, futuro)

        df_comparacao = pd.merge(df_validacao_uf[['ds', 'y']], previsao[['ds', 'yhat']], on='ds', how='inner')

        if len(df_comparacao) > 0:
            total_abs_error += np.sum(np.abs(df_comparacao['y'] - df_comparacao['yhat']))
            total_actual += np.sum(np.abs(df_comparacao['y']))

    wape_global = total_abs_error / total_actual if total_actual > 0 else np.nan
    grid_resultados.append({**params, 'wape_global': wape_global})
    print(f"Combinação {i+1}/{len(all_params)} testada. WAPE Global (validação): {wape_global:.4f}")

df_grid = pd.DataFrame(grid_resultados)
melhor_registro = df_grid.sort_values(by='wape_global').iloc[0]
best_params = {k: melhor_registro[k] for k in param_grid.keys()}

print("\n" + "="*40)
print("             MELHORES PARÂMETROS")
print("="*40)
print(best_params)
print(f"WAPE Global alcançado na validação: {melhor_registro['wape_global']:.4f}\n")

# ==========================================
# 3. GERAÇÃO DOS RESULTADOS FINAIS E GRÁFICOS
# ==========================================
resultados_finais = []
previsoes_otimizadas_list = [] # Lista para acumular as linhas do período de teste do modelo campeão

# --- PREPARAÇÃO DO GRID DE GRÁFICOS (3 Linhas x 2 Colunas) ---
ufs_unicas = sorted(df_bu_uf['uf'].unique())
bus_unicas = sorted(df_bu_uf['id_bu'].unique())

map_uf_linha = {uf: i for i, uf in enumerate(ufs_unicas)}
map_bu_coluna = {bu: i for i, bu in enumerate(bus_unicas)}

fig_painel, axes = plt.subplots(nrows=3, ncols=2, figsize=(16, 12), sharex=False, sharey=False)
fig_painel.suptitle('Séries Otimizadas: Comparativo Teste x Previsão', fontsize=18, y=0.98)


for (bu, uf), _ in df_bu_uf.groupby(['id_bu', 'uf']):
    print(f"Gerando previsões definitivas para BU: {bu}, UF: {uf}")

    feriados_prophet_uf = feriados_prophet[feriados_prophet['uf'] == uf]
    df_serie_treino = df_treino[(df_treino['id_bu'] == bu) & (df_treino['uf'] == uf)]
    # Usa os dados originais (sem ajuste de beeps/outliers) para comparação e exportação
    df_teste_original_uf = df_teste_original[(df_teste_original['id_bu'] == bu) & (df_teste_original['uf'] == uf)]

    # Modelo final rodando estritamente com os melhores parâmetros encontrados
    modelo_final = Prophet(
        yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False,
        holidays=feriados_prophet_uf, **best_params
    )
    modelo_final.fit(df_serie_treino)
    futuro = modelo_final.make_future_dataframe(periods=60, freq='D')
    previsao = prever_sem_negativos(modelo_final, futuro)

    # Filtra o resultado da melhor combinação apenas para as datas do período de teste
    df_comparacao = pd.merge(df_teste_original_uf[['ds', 'y']], previsao[['ds', 'yhat']], on='ds', how='inner')

    # ------------------------------------------------------------
    # CAPTURA AS LINHAS DE TESTE DO MODELO CAMPEÃO (MÉTRICAS + PREVISÕES CORRETAS)
    # ------------------------------------------------------------
    df_pred_temp = pd.DataFrame()
    df_pred_temp['data'] = df_comparacao['ds'].dt.strftime('%Y-%m-%d')
    df_pred_temp['uf'] = uf
    df_pred_temp['id_bu'] = bu
    df_pred_temp['acessos_previstos'] = df_comparacao['yhat']
    df_pred_temp['acessos_reais'] = df_comparacao['y']
    df_pred_temp['data_rodagem'] = data_hoje
    previsoes_otimizadas_list.append(df_pred_temp)

    y_true = df_comparacao['y']
    y_pred = df_comparacao['yhat']

    # Cálculo das métricas individuais
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    wape_individual = np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true))
    wpe_individual = calcular_wpe(y_true, y_pred)
    mape_individual = np.mean(np.abs((y_true - y_pred) / y_true))
    n_pontos = len(df_comparacao)

    resultados_finais.append({
        'BU': bu, 'UF': uf, 'n': n_pontos, 'MAE': mae, 'RMSE': rmse, 'R2': r2,
        'WAPE': wape_individual, 'WPE': wpe_individual, 'MAPE': mape_individual
    })


# ==========================================
# 4. PAINEL DE FECHAMENTO (PRINT FINAL NO CONSOLE)
# ==========================================
df_resultados_finais = pd.DataFrame(resultados_finais)

print("\n" + "="*60)
print("             RESUMO DO TUNING GLOBAL DO MODELO")
print("="*60)
print(f"-> WAPE GLOBAL DO ECOSSISTEMA (validação): {melhor_registro['wape_global']:.2%}")
print("="*60)

# ==========================================
# 5. EXPORTAÇÃO CONSOLIDADA DOS ARQUIVOS (FIM DO PROCESSO)
# ==========================================
pasta_dataframes = "../model_results/dataframes/"
os.makedirs(pasta_dataframes, exist_ok=True)

# ------------------------------------------------------------
# ARQUIVO A: MÉTRICAS DE PERFORMANCE GERAIS
# ------------------------------------------------------------
print("\nExportando arquivo de métricas consolidadas...")
df_metricas_export = pd.DataFrame()
df_metricas_export['uf'] = df_resultados_finais['UF']
df_metricas_export['id_bu'] = df_resultados_finais['BU']
df_metricas_export['n'] = df_resultados_finais['n']
df_metricas_export['WAPE'] = df_resultados_finais['WAPE']
df_metricas_export['MAPE'] = (df_resultados_finais['MAPE']).round(2)
df_metricas_export['R2'] = df_resultados_finais['R2'].round(4)
df_metricas_export['WPE'] = df_resultados_finais['WPE']
df_metricas_export['data_rodagem'] = data_hoje

colunas_metricas = ['uf', 'id_bu', 'n', 'WAPE', 'MAPE', 'R2', 'WPE', 'data_rodagem']
df_metricas_export = df_metricas_export[colunas_metricas]

nome_base_metricas = f"metricas_performance_por_uf_bu_prophet_{data_hoje}"
caminho_csv_metricas = os.path.join(pasta_dataframes, f"{nome_base_metricas}.csv")
caminho_json_metricas = os.path.join(pasta_dataframes, f"{nome_base_metricas}.json")

df_metricas_export.to_csv(caminho_csv_metricas, index=False, sep=';', encoding='utf-8-sig')
df_metricas_export.to_json(caminho_json_metricas, orient='records', date_format='iso', indent=4)
print(f"[OK] Métricas salvas em: {caminho_csv_metricas}")

# ------------------------------------------------------------
# ARQUIVO B: PREVISÕES DO PERÍODO DE TESTE DO MODELO CAMPEÃO
# ------------------------------------------------------------
if previsoes_otimizadas_list:
    print("Exportando arquivo das previsões de teste do modelo otimizado...")
    df_preds_final = pd.concat(previsoes_otimizadas_list, ignore_index=True)

    # Organização exata das colunas exigida: data;uf;id_bu;acessos_previstos;acessos_reais;data_rodagem
    colunas_preds = ['data', 'uf', 'id_bu', 'acessos_previstos', 'acessos_reais', 'data_rodagem']
    df_preds_final = df_preds_final[colunas_preds]

    # Nome correto definido por você
    nome_base_preds = f"resultados_previsoes_{data_hoje}"
    caminho_csv_preds = os.path.join(pasta_dataframes, f"{nome_base_preds}.csv")
    caminho_json_preds = os.path.join(pasta_dataframes, f"{nome_base_preds}.json")

    df_preds_final.to_csv(caminho_csv_preds, index=False, sep=';', encoding='utf-8-sig')
    df_preds_final.to_json(caminho_json_preds, orient='records', date_format='iso', indent=4)
    print(f"[OK] Período de teste salvo com sucesso em: {caminho_csv_preds}")

# ==========================================================
# BLOCO: PREVISÃO FOCADA APENAS EM TESTE + FUTURO
# ==========================================================

np.random.seed(42) # Garante o mesmo resultado exato nas simulações

# Captura a data de hoje para o nome do arquivo e coluna de rodagem
data_hoje = pd.Timestamp.today().strftime("%Y-%m-%d")

# Horizonte de previsão contado a partir da DATA DE RODAGEM (não do fim do
# histórico). O consumidor da previsão (abertura sob demanda) trabalha com
# current_date + D_MAIS, e D_MAIS chega a 60 — logo o último dia previsto
# precisa ser data_hoje + 60, INCLUSIVE.
HORIZONTE_DIAS = 60
DATA_ALVO_FINAL = pd.Timestamp(data_hoje).normalize() + pd.Timedelta(days=HORIZONTE_DIAS)

# Consolidar toda a série (Treino + Teste) para o modelo do futuro
df_completo = pd.concat([df_treino, df_teste], axis=0).sort_values('ds')

previsoes_futuras_list = []

print("Gerando painel unificado e extraindo componentes de cada modelo...")

# Garante que a pasta de gráficos existe
pasta_graficos = "../model_results/graphics/"
os.makedirs(pasta_graficos, exist_ok=True)

# --- PREPARAÇÃO DO GRID DE GRÁFICOS (3 Linhas x 2 Colunas) ---
ufs_unicas = sorted(df_bu_uf['uf'].unique())
bus_unicas = sorted(df_bu_uf['id_bu'].unique())

map_uf_linha = {uf: i for i, uf in enumerate(ufs_unicas)}
map_bu_coluna = {bu: i for i, bu in enumerate(bus_unicas)}

# Cria a figura principal do painel (vai sendo preenchida durante o loop)
fig_painel, axes = plt.subplots(nrows=3, ncols=2, figsize=(18, 15), sharex=False, sharey=False)
fig_painel.suptitle('Avaliação de Teste e Projeção Futura (Facet Grid)', fontsize=20, y=0.98)


for (bu, uf), _ in df_bu_uf.groupby(['id_bu', 'uf']):

    feriados_prophet_uf = feriados_prophet[feriados_prophet['uf'] == uf]
    df_s_treino = df_treino[(df_treino['id_bu'] == bu) & (df_treino['uf'] == uf)]
    df_s_completo = df_completo[(df_completo['id_bu'] == bu) & (df_completo['uf'] == uf)]
    # Dados originais para plotar o histórico real no gráfico
    df_s_original = df_og_prophet[(df_og_prophet['id_bu'] == bu) & (df_og_prophet['uf'] == uf)].copy()
    df_s_original = df_s_original[(df_s_original['ds'] >= df_s_treino['ds'].max())].copy()

    if len(df_s_treino) == 0 or len(df_s_completo) == 0:
        continue

    # ------------------------------------------------------------
    # MODELO A: Treinado APENAS no Treino
    # ------------------------------------------------------------
    modelo_treino = Prophet(
        yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False,
        holidays=feriados_prophet_uf, **best_params
    )
    modelo_treino.fit(df_s_treino)

    previsao_treino = prever_sem_negativos(modelo_treino, df_s_completo[['ds']])

    # ------------------------------------------------------------
    # MODELO B: Treinado na Série COMPLETA (Para os 60 dias de futuro)
    # ------------------------------------------------------------
    modelo_completo = Prophet(
        yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False,
        holidays=feriados_prophet_uf, **best_params
    )
    modelo_completo.fit(df_s_completo)

    # Antes: periods=60 fixo. Como make_future_dataframe conta a partir da última
    # data do histórico (que termina em D-1, pelo recorte da query de acessos),
    # 60 passos paravam em D+59 e o dia D+60 ficava sem previsão. Derivar o número
    # de passos da distância até DATA_ALVO_FINAL garante o horizonte completo
    # independentemente da latência do histórico.
    data_corte_futuro = df_s_completo['ds'].max()
    periodos_futuros = int((DATA_ALVO_FINAL - data_corte_futuro.normalize()).days)

    futuro_60d = modelo_completo.make_future_dataframe(periods=periodos_futuros, freq='D')
    previsao_completa = prever_sem_negativos(modelo_completo, futuro_60d)
    df_previsao_futura = previsao_completa[previsao_completa['ds'] > data_corte_futuro].copy()

    # Salvar para o DataFrame final
    df_previsao_futura['id_bu'] = bu
    df_previsao_futura['uf'] = uf
    previsoes_futuras_list.append(df_previsao_futura[['ds', 'id_bu', 'uf', 'yhat', 'yhat_lower', 'yhat_upper']])

# ==========================================================
# EXPORTAÇÃO CONSOLIDADA DOS ARQUIVOS DE DADOS
# ==========================================================
if previsoes_futuras_list:
    print("Consolidando e exportando arquivos finais de previsão...")

    df_export_completo = pd.concat(previsoes_futuras_list, ignore_index=True)

    df_final = pd.DataFrame()
    df_final['data'] = df_export_completo['ds'].dt.strftime('%Y-%m-%d')
    df_final['uf'] = df_export_completo['uf']
    df_final['id_bu'] = df_export_completo['id_bu']
    df_final['acessos_previstos'] = df_export_completo['yhat']
    df_final['data_rodagem'] = data_hoje

    ordem_colunas = ['data', 'uf', 'id_bu', 'acessos_previstos', 'data_rodagem']
    df_final = df_final[ordem_colunas]

    pasta_destino = "../model_results/dataframes/"
    os.makedirs(pasta_destino, exist_ok=True)

    nome_base = f"acessos_previstos_por_uf_bu_prophet_{data_hoje}"
    caminho_csv = os.path.join(pasta_destino, f"{nome_base}.csv")
    caminho_json = os.path.join(pasta_destino, f"{nome_base}.json")

    df_final.to_csv(caminho_csv, index=False, sep=';', encoding='utf-8-sig')
    df_final.to_json(caminho_json, orient='records', date_format='iso', indent=4)
    print(f"[OK] Dados salvos com sucesso em: {pasta_destino}")
else:
    print("\n[AVISO] Nenhuma previsão foi gerada para exportação.")

# Botando todas as colunas do df_metricas_export tudo minusculo para ficar igual ao nome das colunas do banco de dados
df_metricas_export.columns = [col.lower() for col in df_metricas_export.columns]

print("O PROFETA ESTÁ ENTRE NÓS!")
print("Subindo resultados no banco de dados!!")

print("\n" + "="*50)
print("INICIANDO EXPORTAÇÃO PARA O BANCO DE DADOS...")
print("="*50)

dia_rodagem = pd.Timestamp.today().strftime("%Y-%m-%d")

tabelas = {
    'prophet_resultados_metricas': df_metricas_export,
    'prophet_resultados_previsoes': df_preds_final,
    'prophet_previsoes_calendario': df_final
}

for nome_tabela, df_alvo in tabelas.items():
    subir_df_para_banco(
        df=df_alvo,
        nome_tabela=nome_tabela,
        data_rodagem=dia_rodagem
    )
print("\n" + "="*50)
print("PIPELINE PROPHET FINALIZADO!")
print("="*50)

# Falha só no banco novo (com DB_ESCRITA=ambos) sai com código próprio para o orquestrador.
encerrar_script("PROPHET")
