import sys
from pathlib import Path
import os 
import re
import joblib
import itertools
import numpy as np
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
from sqlalchemy import text
from datetime import datetime, timedelta
from dotenv import load_dotenv, find_dotenv
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_percentage_error, r2_score
load_dotenv(find_dotenv())
# Desabilitar warnings para uma visualização mais limpa
import warnings
warnings.filterwarnings('ignore')
try:
    # Modo Produção (.py / Airflow): Pega a pasta do script e SOBE UM NÍVEL (para SARIMAX)
    DIRETORIO_RAIZ_SARIMAX = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
except NameError:
    # Modo Desenvolvimento (Jupyter): Pega a pasta atual e SOBE UM NÍVEL (para SARIMAX)
    DIRETORIO_RAIZ_SARIMAX = os.path.abspath(os.path.join(os.getcwd(), '..'))

# Adiciona a pasta SARIMAX no path do Python para ele enxergar a 'utils'
if DIRETORIO_RAIZ_SARIMAX not in sys.path:
    sys.path.append(DIRETORIO_RAIZ_SARIMAX)

# Raiz do repositório no sys.path para o módulo único de conexão (no Cloud Run ela já
# está lá, via PYTHONPATH=/app). append, não insert: não muda a resolução dos pacotes 'utils'.
try:
    _RAIZ_REPOSITORIO = str(Path(__file__).resolve().parents[3])
except NameError:
    _RAIZ_REPOSITORIO = str(Path(os.getcwd()).resolve().parents[2])
if _RAIZ_REPOSITORIO not in sys.path:
    sys.path.append(_RAIZ_REPOSITORIO)
from modelo_novo.conexao_banco import conexao, log_modo, encerrar_script, tabela

from utils.functions.funcoes_metricas_avaliacao import calcular_wape, calcular_wpe, calcular_mape, extrair_p_valor_residuos
from utils.postgree.subir_dados_banco import subir_df_para_banco
from utils.functions.eventos import flag_black_friday
# Utilizadores
from utils.analisadores_estatisticos import (
    detectar_outliers_iqr_sazonal_por_serie,
    tratar_outliers_serie
)
from utils.postgree.base_dados_acessos import (
    acessos_area_bu
)

CAMINHO_RAIZ = os.path.abspath(os.path.join(os.getcwd(), '..'))
caminho_feriados = os.path.join(CAMINHO_RAIZ, 'utils', 'Calendario_Feriados', 'feriados.csv')

# Conexão: modelo_novo/conexao_banco.py escolhe o banco por DB_LEITURA / DB_ESCRITA.
engine_leitura = conexao("leitura")     # dados de origem
engine_controle = conexao("controle")   # releitura das tabelas que o próprio projeto grava
log_modo("SARIMAX")

df_og = pd.read_sql(acessos_area_bu(), engine_leitura)
df_og['data'] = pd.to_datetime(df_og['data'])
print(len(df_og))
df = df_og.copy()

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

df_tratado_rj = tratar_outliers_serie(df_com_outliers_rj, metodo='clipping')
df_tratado_sp = tratar_outliers_serie(df_com_outliers_sp, metodo='clipping')
df_tratado_df = tratar_outliers_serie(df_com_outliers_df, metodo='clipping')

# Juntar todos os df_tratado em um único df_tratado
df_tratado = pd.concat([df_tratado_rj, df_tratado_sp, df_tratado_df], ignore_index=True)
# Fazer coluna identificando se a data é fim de semana ou dia útil
df['dia_semana'] = df['data'].dt.dayofweek
df['tipo_dia'] = df['dia_semana'].apply(lambda x: 'fim_de_semana' if x >= 5 else 'dia_util')

df_feriados = pd.read_csv(caminho_feriados,delimiter=';')
df_feriados.rename(columns={'Data': 'data'}, inplace=True)

df_feriados['data'] = pd.to_datetime(df_feriados['data'], format='%d/%m/%Y')

# Criar a Flag (1 = É Feriado) e remover duplicatas (caso haja feriados sobrepostos)
df_feriados['is_feriado'] = 1
df_feriados_flag = df_feriados[['data', 'is_feriado']].drop_duplicates()

# Configurações da validação: corte único de 60 dias (NIVELADO COM OUTROS MODELOS).
# A janela de teste é ancorada na data de rodagem, [D-60, D-1], e não no fim do
# histórico, para que todos os modelos sejam avaliados exatamente nos mesmos dias.
dias_validacao_total = 60
data_rodagem = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
data_fim_teste = pd.Timestamp(datetime.now().date()) - pd.Timedelta(days=1)
data_inicio_teste = data_fim_teste - pd.Timedelta(days=dias_validacao_total - 1)
datas_teste = pd.date_range(start=data_inicio_teste, end=data_fim_teste, freq='D')

lista_metricas_validacao = []
lista_previsoes_validacao = []

# Preparação base consolidada
df_consolidado = df.groupby(['data', 'uf', 'id_bu'])['acessos'].sum().reset_index()
df_consolidado['data'] = pd.to_datetime(df_consolidado['data'])

grid_configs = {
    ('RJ', 1): [((1, 0, 0), (0, 1, 1, 7)), ((1, 0, 1), (0, 1, 1, 7)), ((1, 0, 0), (1, 1, 1, 7))],
    ('RJ', 2): [((1, 0, 0), (0, 1, 1, 7)), ((2, 0, 0), (0, 1, 1, 7))],
    ('SP', 1): [((1, 0, 0), (0, 1, 1, 7)), ((1, 0, 0), (1, 1, 0, 7))],
    ('SP', 2): [((1, 0, 0), (0, 1, 1, 7)), ((2, 0, 0), (0, 1, 1, 7))],
    ('DF', 1): [((1, 0, 0), (0, 1, 1, 7))],
    ('DF', 2): [((1, 0, 0), (0, 1, 1, 7))]
}


data_min_global = df_consolidado['data'].min()
data_max_global = df_consolidado['data'].max()
# O índice vai até o fim da janela de teste mesmo que a extração pare antes,
# para que as exógenas do teste existam; os dias sem extração ficam sem real.
datas_globais = pd.date_range(start=data_min_global, end=max(data_max_global, data_fim_teste), freq='D')

for (uf, bu), configuracoes in grid_configs.items():
    print(f"Executando validação de corte único ({dias_validacao_total} dias) para {uf} - BU {bu}...")

    df_serie = df_consolidado[(df_consolidado['uf'] == uf) & (df_consolidado['id_bu'] == bu)].copy()

    df_serie = df_serie.set_index('data').sort_index()
    df_serie = df_serie.reindex(datas_globais)

    df_serie['uf'] = uf
    df_serie['id_bu'] = bu
    df_serie['acessos'] = df_serie['acessos'].fillna(0)
    df_serie.loc[df_serie.index > data_max_global, 'acessos'] = np.nan

    df_serie = df_serie.reset_index().rename(columns={'index': 'data'})
    df_serie = df_serie.merge(df_feriados_flag, on='data', how='left')
    df_serie['is_feriado'] = df_serie['is_feriado'].fillna(0)
    
    df_serie = df_serie.set_index('data').sort_index()
    df_serie.index.freq = 'D'
    
    df_serie['is_inicio_mes'] = (df_serie.index.day <= 5).astype(int)
    df_serie['is_fim_mes'] = (df_serie.index.day >= 28).astype(int)
    # Black Friday (sexta a segunda): alta de acessos que se repete todo ano
    df_serie['is_black_friday'] = flag_black_friday(df_serie.index)

    matriz_exog = df_serie[['is_feriado', 'is_inicio_mes', 'is_fim_mes', 'is_black_friday']]
    serie_log = np.log1p(df_serie['acessos'])
    
    treino_log_base = serie_log[serie_log.index < data_inicio_teste]
    treino_exog_base = matriz_exog[matriz_exog.index < data_inicio_teste]
    teste_exog = matriz_exog.loc[datas_teste]

    melhor_aic = float("inf")
    melhor_ordem = None
    melhor_ordem_sazonal = None
    melhor_resultado = None

    for ordem, ordem_sazonal in configuracoes:
        try:
            modelo_teste = sm.tsa.SARIMAX(
                endog=treino_log_base, exog=treino_exog_base,
                order=ordem, seasonal_order=ordem_sazonal,
                enforce_stationarity=False, enforce_invertibility=False
            )
            res = modelo_teste.fit(disp=False)
            if res.aic < melhor_aic:
                melhor_aic = res.aic
                melhor_ordem = ordem
                melhor_ordem_sazonal = ordem_sazonal
                melhor_resultado = res
        except:
            continue

    # Previsão única dos 60 dias de teste a partir do fim do treino (D-61)
    previsao_log_teste = melhor_resultado.forecast(steps=len(datas_teste), exog=teste_exog)
    previsao_real_teste = np.round(np.maximum(np.expm1(previsao_log_teste.values), 0))

    teste_real = df_serie.loc[datas_teste, 'acessos'].values

    # Dias da janela sem real (extração atrasada) ficam fora das métricas
    mask_real = ~np.isnan(teste_real)
    if not mask_real.all():
        print(f"[AVISO] {uf} - BU {bu}: {(~mask_real).sum()} dia(s) da janela de teste sem acessos reais.")

    datas_acumuladas = datas_teste[mask_real]
    teste_real_final = teste_real[mask_real]
    previsoes_finais_array = previsao_real_teste[mask_real]

    # Cálculo das métricas
    wape = calcular_wape(teste_real_final, previsoes_finais_array)
    mape = calcular_mape(teste_real_final, previsoes_finais_array)
    r2 = r2_score(teste_real_final, previsoes_finais_array)
    wpe = calcular_wpe(teste_real_final, previsoes_finais_array)

    lista_metricas_validacao.append({
        'uf': uf,
        'id_bu': bu,
        'melhor_ordem': str(melhor_ordem),
        'melhor_ordem_sazonal': str(melhor_ordem_sazonal),
        'wape': wape,
        'mape': mape,
        'wpe': wpe,
        'r2': r2,
        'tipo_validacao': f'Corte Único ({dias_validacao_total}d)',
        'data_rodagem': data_rodagem
    })
    
    for i in range(len(datas_acumuladas)):
        lista_previsoes_validacao.append({
            'data': datas_acumuladas[i].strftime('%Y-%m-%d'),
            'uf': uf,
            'id_bu': bu,
            'acessos_previstos': previsoes_finais_array[i],
            'acessos_reais': teste_real_final[i]
        })

df_resultados_metricas = pd.DataFrame(lista_metricas_validacao)
df_resultados_previsoes = pd.DataFrame(lista_previsoes_validacao)
df_resultados_metricas = df_resultados_metricas.dropna()
df_resultados_previsoes = df_resultados_previsoes.drop_duplicates()
print(f"\nValidação de corte único ({dias_validacao_total} dias) finalizada com sucesso!")

dia_rodagem = datetime.now().strftime("%Y-%m-%d")
pasta_dataframes = os.path.join(DIRETORIO_RAIZ_SARIMAX, 'model_results', 'dataframes')
os.makedirs(pasta_dataframes, exist_ok=True)

nome_arquivo_metricas = f'metricas_rolling_forecast_{dia_rodagem}.csv'
nome_arquivo_json = f'metricas_rolling_forecast_{dia_rodagem}.json'

caminho_completo_csv = os.path.join(pasta_dataframes, nome_arquivo_metricas)
caminho_completo_json = os.path.join(pasta_dataframes,nome_arquivo_json)

# Salvar como csv
df_resultados_metricas.to_csv(
    caminho_completo_csv, 
    sep=';', 
    decimal=',', 
    index=False, 
    encoding='utf-8-sig'
)
# Salvar como json
df_resultados_metricas.to_json(caminho_completo_json)

nome_arquivo_metricas = f'resultados_previsoes_{dia_rodagem}.csv'
nome_arquivo_json = f'resultados_previsoes_{dia_rodagem}.json'

caminho_completo_csv = os.path.join(pasta_dataframes, nome_arquivo_metricas)
caminho_completo_json = os.path.join(pasta_dataframes,nome_arquivo_json)

df_resultados_previsoes['data_rodagem'] = dia_rodagem
# Salvar como csv
df_resultados_previsoes.to_csv(
    caminho_completo_csv, 
    sep=';', 
    decimal=',', 
    index=False, 
    encoding='utf-8-sig'
)
# Salvar como json
df_resultados_previsoes.to_json(caminho_completo_json)

# Horizonte de previsão contado a partir da DATA DE RODAGEM (não do fim do
# histórico). O consumidor da previsão (abertura sob demanda) trabalha com
# current_date + D_MAIS, e D_MAIS chega a 60 — logo o último dia previsto
# precisa ser dia_rodagem + 60, INCLUSIVE.
HORIZONTE_DIAS = 60

ultima_data_extracao = df_consolidado['data'].max()
data_corte_seguro = ultima_data_extracao - pd.Timedelta(days=3)

df_consolidado_seguro = df_consolidado[df_consolidado['data'] <= data_corte_seguro].copy()

ultima_data_real = df_consolidado_seguro['data'].max()

# Antes era um valor fixo (63 passos). Como a série de treino termina em
# data_corte_seguro (D-4, por causa do recorte de segurança de 3 dias sobre um
# histórico que já para em D-1), 63 passos levavam a série só até D+59 e o dia
# D+60 ficava sem previsão. Derivar o número de passos da distância real entre
# o fim do treino e dia_rodagem + HORIZONTE_DIAS torna o horizonte imune a
# variações na latência do histórico.
data_alvo_final = pd.Timestamp(dia_rodagem).normalize() + pd.Timedelta(days=HORIZONTE_DIAS)
dias_previsao_futura = int((data_alvo_final - ultima_data_real.normalize()).days)

datas_futuras = pd.date_range(start=ultima_data_real + pd.Timedelta(days=1), periods=dias_previsao_futura, freq='D')
print(f"[SARIMAX] fim do treino={ultima_data_real.date()} | passos futuros={dias_previsao_futura} "
      f"| janela prevista={datas_futuras.min().date()} .. {datas_futuras.max().date()} (alvo D+{HORIZONTE_DIAS}={data_alvo_final.date()})")

df_exog_futuro = pd.DataFrame({'data': datas_futuras})
df_exog_futuro = df_exog_futuro.merge(df_feriados_flag, on='data', how='left')
df_exog_futuro['is_feriado'] = df_exog_futuro['is_feriado'].fillna(0)
df_exog_futuro['is_black_friday'] = flag_black_friday(df_exog_futuro['data'])
matriz_exog_futura = df_exog_futuro[['is_feriado', 'is_black_friday']]
matriz_exog_futura.index = datas_futuras

lista_previsoes_oficiais = []

for (uf, bu), configuracoes in grid_configs.items():
    
    df_serie = df_consolidado_seguro[(df_consolidado_seguro['uf'] == uf) & (df_consolidado_seguro['id_bu'] == bu)].copy()
    df_serie = df_serie.merge(df_feriados_flag, on='data', how='left')
    df_serie['is_feriado'] = df_serie['is_feriado'].fillna(0)
    
    df_serie = df_serie.set_index('data').sort_index()
    df_serie = df_serie.asfreq('D')
    
    df_serie['acessos'] = df_serie['acessos'].interpolate(method='time').fillna(0)
    df_serie['is_feriado'] = df_serie['is_feriado'].fillna(0)
    df_serie['is_black_friday'] = flag_black_friday(df_serie.index)

    serie_completa_log = np.log1p(df_serie['acessos'])
    matriz_exog_treino = df_serie[['is_feriado', 'is_black_friday']]
    
    melhor_aic = float("inf")
    melhor_ordem = None
    melhor_ordem_sazonal = None
    
    for ordem, ordem_sazonal in configuracoes:
        try:
            modelo = sm.tsa.SARIMAX(
                endog=serie_completa_log, exog=matriz_exog_treino,
                order=ordem, seasonal_order=ordem_sazonal,
                enforce_stationarity=False, enforce_invertibility=False
            )
            res = modelo.fit(disp=False)
            if res.aic < melhor_aic:
                melhor_aic = res.aic
                melhor_ordem = ordem
                melhor_ordem_sazonal = ordem_sazonal
        except:
            continue
            
    modelo_oficial = sm.tsa.SARIMAX(
        endog=serie_completa_log, exog=matriz_exog_treino,
        order=melhor_ordem, seasonal_order=melhor_ordem_sazonal,
        enforce_stationarity=False, enforce_invertibility=False
    )
    resultado_oficial = modelo_oficial.fit(disp=False)
    
    previsao_log_futura = resultado_oficial.forecast(steps=dias_previsao_futura, exog=matriz_exog_futura)
    
    previsao_real_futura = np.maximum(np.expm1(previsao_log_futura), 0)
    previsao_real_futura = np.round(previsao_real_futura)
    
    for data_prev, valor_prev in previsao_real_futura.items():
        lista_previsoes_oficiais.append({
            'data': data_prev.strftime('%Y-%m-%d'),
            'uf': uf,
            'id_bu': bu,
            'acessos_previstos': valor_prev
        })

df_futuro_oficial = pd.DataFrame(lista_previsoes_oficiais)
df_futuro_oficial['data'] = pd.to_datetime(df_futuro_oficial['data'])

nome_arquivo_metricas = f'acessos_previstos_por_uf_bu_sarimax_{dia_rodagem}.csv'
nome_arquivo_json = f'acessos_previstos_por_uf_bu_sarimax_{dia_rodagem}.json'

caminho_completo_csv = os.path.join(pasta_dataframes, nome_arquivo_metricas)
caminho_completo_json = os.path.join(pasta_dataframes,nome_arquivo_json)

df_futuro_oficial['data_rodagem'] = dia_rodagem
# filtrar o df_futuro_oficial para data acima  da data_rodagem
df_futuro_oficial = df_futuro_oficial[df_futuro_oficial['data'] > dia_rodagem]
# Salvar como csv
df_futuro_oficial.to_csv(
    caminho_completo_csv, 
    sep=';', 
    decimal=',', 
    index=False, 
    encoding='utf-8-sig'
)
# Salvar como json
df_futuro_oficial.to_json(caminho_completo_json)

pasta_dataframes = os.path.join(DIRETORIO_RAIZ_SARIMAX, 'model_results', 'dataframes')
os.makedirs(pasta_dataframes, exist_ok=True)

nome_arquivo_metricas = f'analise_de_vies_sarimax_{dia_rodagem}.csv'
nome_arquivo_json = f'analise_de_vies_sarimax_{dia_rodagem}.json'

caminho_completo_csv = os.path.join(pasta_dataframes, nome_arquivo_metricas)
caminho_completo_json = os.path.join(pasta_dataframes,nome_arquivo_json)

print("Modelo SARIMAX rodou com sucesso!!")
print("Subindo resultados no banco de dados!!")

print("\n" + "="*50)
print("INICIANDO EXPORTAÇÃO PARA O BANCO DE DADOS...")
print("="*50)

tabelas = {
    'sarimax_resultados_metricas': df_resultados_metricas,
    'sarimax_resultados_previsoes': df_resultados_previsoes,
    'sarimax_previsoes_calendario': df_futuro_oficial
}

for nome_tabela, df_alvo in tabelas.items():
    subir_df_para_banco(
        df=df_alvo, 
        nome_tabela=nome_tabela, 
        data_rodagem=dia_rodagem
    )
print("\n" + "="*50)
print("PIPELINE SARIMAX FINALIZADO!")
print("="*50)

# Falha só no banco novo (com DB_ESCRITA=ambos) sai com código próprio para o orquestrador.
encerrar_script("SARIMAX")
