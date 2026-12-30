import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sqlalchemy import text
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())
import warnings
import sys
from pathlib import Path
import os
from datetime import datetime
warnings.filterwarnings("ignore")
dia_rodagem = datetime.now().strftime("%Y-%m-%d")

# Imports da pasta de decomposição
try:
    # Modo Produção (.py / Airflow): Pega a pasta do script e SOBE UM NÍVEL (para SARIMAX)
    DIRETORIO_RAIZ_DECOMPOSICAO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
except NameError:
    # Modo Desenvolvimento (Jupyter): Pega a pasta atual e SOBE UM NÍVEL (para SARIMAX)
    DIRETORIO_RAIZ_DECOMPOSICAO = os.path.abspath(os.path.join(os.getcwd(), '..'))

# Adiciona a pasta Decomposicao no path do Python para ele enxergar a 'utils'
if DIRETORIO_RAIZ_DECOMPOSICAO not in sys.path:
    sys.path.append(DIRETORIO_RAIZ_DECOMPOSICAO)

# Imports das funções auxiliares
# Raiz do repositório no sys.path para o módulo único de conexão (no Cloud Run ela já
# está lá, via PYTHONPATH=/app). append, não insert: não muda a resolução dos pacotes 'utils'.
try:
    _RAIZ_REPOSITORIO = str(Path(__file__).resolve().parents[3])
except NameError:
    _RAIZ_REPOSITORIO = str(Path(os.getcwd()).resolve().parents[2])
if _RAIZ_REPOSITORIO not in sys.path:
    sys.path.append(_RAIZ_REPOSITORIO)
from modelo_novo.conexao_banco import conexao, log_modo, encerrar_script, tabela

from utils.functions.auxiliares import *
from utils.postgree.base_dados_acessos import *
from utils.postgree.subir_dados_banco import *
from utils.analisadores_estatisticos import (detectar_outliers_iqr_sazonal_por_serie, tratar_outliers_serie)
from utils.analisadores_estatisticos.metricas_avaliacao import calcular_metricas_agregadas_por_serie_com_wpe
from utils.functions.eventos import flag_black_friday

CAMINHO_RAIZ = os.path.abspath(os.path.join(os.getcwd(),'..'))
caminho_feriados = os.path.join(CAMINHO_RAIZ,'utils','Calendario_Feriados','feriados.csv')

# Conexão: modelo_novo/conexao_banco.py escolhe o banco por DB_LEITURA / DB_ESCRITA.
engine_leitura = conexao("leitura")     # dados de origem
engine_controle = conexao("controle")   # releitura das tabelas que o próprio projeto grava
log_modo("Decomposicao")

df_og = pd.read_sql(acessos_area_bu(), engine_leitura)
df_og['data'] = pd.to_datetime(df_og['data'])
print(len(df_og))
def preparar_base(df_og, hoje):
    """
    Pré-processamento completo (janela de 24 meses, sazonalidades, fator de feriado e
    tratamento de outliers) como estaria na data `hoje`, usando só os dados anteriores a ela.
    A produção chama com a data atual; o teste chama com o dia seguinte ao corte, para
    avaliar exatamente o modelo que a produção teria publicado naquele dia.
    """
    df = df_og[df_og['data'] < hoje.normalize()].copy()

    # Volta 24 meses e força o início do mês (Ex: se hoje é 20/Mai/2026, vira 01/Mai/2024)
    data_limite = (hoje - pd.DateOffset(months=24)).replace(day=1)
    # Filtra o DataFrame
    df = df[df['data'] >= data_limite]

    # Agrupando por UF e BU
    # dropando a coluna de hub, para evitar confusão
    df.drop(columns=['hub'], inplace=True)
    df = df.groupby(['data','uf', 'id_bu']).sum().reset_index()

    feriados = pd.read_csv(caminho_feriados, delimiter=';')
    # convertendo a coluna de data (formato "dd/mm/yyyy") para o formato datetime
    feriados["data"] = pd.to_datetime(feriados["Data"], format="%d/%m/%Y")
    # Removendo a coluna "Data" original, pois já temos a coluna "data" no formato datetime
    feriados.drop(columns=["Data"], inplace=True)
    # Mudando a coluna UF para "uf" para dar um merge melhor
    feriados.rename(columns={"UF": "uf"}, inplace=True)
    # Selecionando apenas as colunas necessárias para o merge
    feriados = feriados[["data", "uf", "Feriado"]]
    # Derrubando as duplicatas, pois tem feriados repetidos para o mesmo dia e mesma UF, o que pode atrapalhar o merge
    feriados.drop_duplicates(subset=["data", "uf"], inplace=True)
    # Removendo a quarta feira de cinzas, não parece se comportar como "feriado"
    feriados = feriados[feriados['Feriado'] != 'Carnaval Cinzas']

    # Dando um merge entre o dataframe de acessos e o dataframe de feriados, para criar uma coluna indicando se o dia é feriado ou não
    df = pd.merge(df, feriados[['data', 'uf', 'Feriado']], on=['data','uf'], how='left')
    # Colocando 1 se Feriado for diferente de NaN, ou seja, se for feriado, e 0 caso contrário
    df['Feriado'] = df['Feriado'].apply(lambda x: 1 if pd.notna(x) else 0)

    # Se o dia for entre 26 e 30 de dezembro, colocar como feriado, pois parecem se comportar como feriado, mesmo não sendo oficialmente feriado
    df['Feriado'] = df.apply(lambda row: 1 if (row['data'].month == 12 and row['data'].day >= 26 and row['data'].day <= 30) else row['Feriado'], axis=1)

    # Adicionando coluna de dia da semana, mês e ano, semana do ano, dia do ano e se é fim de semana ou não
    df['dia_semana'] = df['data'].dt.day_name()
    df['mes'] = df['data'].dt.month
    df['ano'] = df['data'].dt.year
    df['semana_ano'] = df['data'].dt.isocalendar().week # Não usada
    df['dia_ano'] = df['data'].dt.dayofyear # Não usada
    df['fim_de_semana'] = df['dia_semana'].isin(['Saturday', 'Sunday']).astype(int)

    # Colocando os dias da semana em português
    dias_semana_portugues = {
        'Monday': 'Segunda',
        'Tuesday': 'Terça',
        'Wednesday': 'Quarta',
        'Thursday': 'Quinta',
        'Friday': 'Sexta',
        'Saturday': 'Sábado',
        'Sunday': 'Domingo'
    }
    df['dia_semana'] = df['dia_semana'].map(dias_semana_portugues)

    # Colocando o fator na ordem correta
    dias_semana_ordenados = ['Segunda', 'Terça', 'Quarta', 'Quinta', 'Sexta', 'Sábado', 'Domingo']
    df['dia_semana'] = pd.Categorical(df['dia_semana'], categories=dias_semana_ordenados, ordered=True)

    df['mes_ano'] = df['data'].dt.to_period('M')
    total_mensal_bu = df.groupby(['mes_ano', 'id_bu'])['acessos'].sum().reset_index()

    lista_dfs_sazonais_stl = []

    for id_bu in total_mensal_bu['id_bu'].unique():
        df_bu = total_mensal_bu[total_mensal_bu['id_bu'] == id_bu].copy()
        df_bu.set_index('mes_ano', inplace=True)

        # STL nativamente é aditivo. Para torná-lo multiplicativo, aplicamos LOG nos acessos.
        # (Evita o erro de pular de um mês pro outro abruptamente)
        # O parâmetro seasonal=13 força uma suavização maior entre os meses vizinhos.
        res = STL(np.log1p(df_bu['acessos']), period=12, seasonal=13).fit()

        # Voltamos com a exponencial para recuperar o fator multiplicativo original
        fator_sazonal_multiplicativo = np.expm1(res.seasonal) + 1

        df_sazonal_bu = pd.DataFrame({
            'id_bu': id_bu,
            'mes': df_bu.index.month,
            'proporcao': fator_sazonal_multiplicativo
        })

        lista_dfs_sazonais_stl.append(df_sazonal_bu)

    # Juntar e tirar a média por mês
    df_comparativo_stl = pd.concat(lista_dfs_sazonais_stl).reset_index(drop=True)
    media_sazonalidade_bu_mes_stl = df_comparativo_stl.groupby(['id_bu', 'mes'])['proporcao'].mean().reset_index()

    df_dessasonalizado_mes = df.copy()

    # Adicionando o fator de sazonalidade médio de mês para cada BU
    #fator_sazonalidade = df_comparativo.groupby(['id_bu', 'mes'])['proporcao'].mean().reset_index().rename(columns={'proporcao': 'fator_sazonalidade'})
    df_dessasonalizado_mes = df_dessasonalizado_mes.merge(media_sazonalidade_bu_mes_stl, on=['id_bu', 'mes'], how='left')

    df_dessasonalizado_mes['acessos_dessazonalizados'] = df_dessasonalizado_mes['acessos'] / df_dessasonalizado_mes['proporcao']
    # Verifcando a média diária por BU da série dessazonalizada para verificar se a média diária por BU é mais próxima, ou seja, se a sazonalidade foi bem removida
    media_diaria_bu_dessazonalizada_mes = df_dessasonalizado_mes.groupby('id_bu')['acessos_dessazonalizados'].mean().reset_index()
    # Pegando por dia da semana
    media_diaria_bu_dia_semana_dessazonalizada_mes = df_dessasonalizado_mes.groupby(['id_bu', 'dia_semana'])['acessos_dessazonalizados'].mean().reset_index()
    # Juntando a média diária por BU geral, para calcular a proporcao de cada dia da semana em relação à média geral por BU
    media_diaria_bu_dia_semana_dessazonalizada_mes = media_diaria_bu_dia_semana_dessazonalizada_mes.merge(media_diaria_bu_dessazonalizada_mes, on='id_bu', suffixes=('_dia_semana', '_geral'))
    media_diaria_bu_dia_semana_dessazonalizada_mes['proporcao_dia_semana_geral'] = media_diaria_bu_dia_semana_dessazonalizada_mes['acessos_dessazonalizados_dia_semana'] / media_diaria_bu_dia_semana_dessazonalizada_mes['acessos_dessazonalizados_geral']
    # Gerando a série dessazonalida também para semanas

    df_dessasonalizado_geral = df_dessasonalizado_mes.copy()
    df_dessasonalizado_geral = df_dessasonalizado_mes.merge(media_diaria_bu_dia_semana_dessazonalizada_mes[['id_bu', 'dia_semana', 'proporcao_dia_semana_geral']], on=['id_bu', 'dia_semana'], how='left')
    df_dessasonalizado_geral['acessos_dessazonalizados_semanalizados'] = df_dessasonalizado_geral['acessos_dessazonalizados'] / df_dessasonalizado_geral['proporcao_dia_semana_geral']

    # Agora calculando um "fator feriado", por dia da semana e BU

    df_fator_feriado = df_dessasonalizado_geral.groupby(['id_bu', 'dia_semana', 'Feriado']).agg({'acessos_dessazonalizados': 'mean'}).reset_index()
    # Fazendo a tabela longa, com uma coluna com o acesso com feriado e outra coluna com o acesso sem feriado, para facilitar a visualização do fator de feriado
    df_fator_feriado_longo = df_fator_feriado.pivot_table(index=['id_bu', 'dia_semana'], columns='Feriado', values='acessos_dessazonalizados').reset_index().rename(columns={0: 'acessos_sem_feriado', 1: 'acessos_com_feriado'})
    # Calculando o fator de feriado, dividindo o acesso com feriado pelo acesso sem feriado
    df_fator_feriado_longo['fator_feriado'] = df_fator_feriado_longo['acessos_com_feriado'] / df_fator_feriado_longo['acessos_sem_feriado']
    # Adicionando à tabela se é dia da semana ou fim de semana, se é sábado ou domingo, colocar fim de semana, se não, colocar dia de semana
    df_fator_feriado_longo['tipo_dia'] = df_fator_feriado_longo['dia_semana'].apply(lambda x: 'Fim de Semana' if x in ['Sábado', 'Domingo'] else 'Dia de Semana')
    # Agrupando por tipo_dia e bu, para ver a média de acessos em dias de semana e fim de semana, para cada bu
    df_fator_feriado_suavizado  = df_fator_feriado_longo.groupby(['id_bu', 'tipo_dia'])['fator_feriado'].mean().reset_index()
    # chamando a última coluna de fator feriado suavizado, para colocar na tabela geral
    df_fator_feriado_suavizado.rename(columns={'fator_feriado': 'fator_feriado_suavizado'}, inplace=True)
    # Colocando esse fator suavizado na tabela geral, para calcular o acesso dessazonalizado, semanalizado e com fator de feriado suavizado
    df_dessasonalizado_geral['tipo_dia'] = df_dessasonalizado_geral['dia_semana'].apply(lambda x: 'Fim de Semana' if x in ['Sábado', 'Domingo'] else 'Dia de Semana')
    df_dessasonalizado_geral = df_dessasonalizado_geral.merge(df_fator_feriado_suavizado[['id_bu', 'tipo_dia', 'fator_feriado_suavizado']], on=['id_bu', 'tipo_dia'], how='left')
    df_dessasonalizado_geral['acessos_dessazonalizados_feriado_suavizado'] = df_dessasonalizado_geral.apply(lambda row: row['acessos_dessazonalizados_semanalizados'] / row['fator_feriado_suavizado'] if row['Feriado'] == 1 else row['acessos_dessazonalizados_semanalizados'], axis=1)

    df_com_outliers = detectar_outliers_iqr_sazonal_por_serie(
        df=df_dessasonalizado_geral,
        colunas_serie=['id_bu', 'uf'],
        coluna_valor='acessos_dessazonalizados_feriado_suavizado',
        coluna_data='data',
        sazonalidade='dia_semana'
    )

    # A Black Friday é um pico real e recorrente: se for interpolada como outlier, o
    # modelo não tem como aprender o efeito do evento.
    df_com_outliers.loc[flag_black_friday(df_com_outliers['data']) == 1, 'is_outlier'] = False

    df_tratado = tratar_outliers_serie(df_com_outliers, colunas_serie=['id_bu', 'uf'],metodo='interpolacao')

    df_base_original = df_dessasonalizado_geral[['data', 'uf', 'id_bu', 'acessos']].copy()
    return df_tratado, df_base_original


df_tratado, df_base_original = preparar_base(df_og, pd.Timestamp.now())

def montar_series(df_tratado, df_base_original, df_feriados, dias_historico=730):
    """
    Recorta os últimos `dias_historico` dias (contados do último dado) e aplica as features
    de calendário na série tratada (treino) e na série original (com outliers, ground truth).
    """
    df_raw = df_tratado

    # Padronização de segurança das colunas (evita erros se vier em maiúsculo)
    df_raw = df_raw.rename(columns={'Data': 'data', 'UF': 'uf', 'ID_BU': 'id_bu', 'Acessos': 'acessos'})
    df_raw['data'] = pd.to_datetime(df_raw['data'])

    # Filtrar últimos 24 meses do dataset
    df_raw = df_raw[df_raw['data'] >= (df_raw['data'].max() - pd.Timedelta(days=dias_historico))]

    if 'Feriado' in df_raw.columns:
        df_raw = df_raw.drop(columns=['Feriado'])
    df_raw = df_raw[['data', 'uf', 'id_bu', 'acessos']]
    df_raw = df_raw.groupby(['data', 'uf', 'id_bu']).sum().reset_index()
    df_base = preparar_features_calendario(df_raw, df_feriados)

    # Série original (com outliers) com as mesmas features de calendário, usada como
    # ground truth no período de teste — espelhando a lógica do Prophet.
    df_raw_original = df_base_original.copy()
    df_raw_original = df_raw_original.rename(columns={'Data': 'data', 'UF': 'uf', 'ID_BU': 'id_bu', 'Acessos': 'acessos'})
    df_raw_original['data'] = pd.to_datetime(df_raw_original['data'])
    df_raw_original = df_raw_original[df_raw_original['data'] >= (df_raw_original['data'].max() - pd.Timedelta(days=dias_historico))]
    df_raw_original = df_raw_original[['data', 'uf', 'id_bu', 'acessos']]
    df_raw_original = df_raw_original.groupby(['data', 'uf', 'id_bu']).sum().reset_index()
    df_base_original_cal = preparar_features_calendario(df_raw_original, df_feriados)

    return df_base, df_base_original_cal


class ModeloDecomposicaoSazonal:
    """
    Modelo de previsão de séries temporais baseado em Decomposição Multiplicativa
    (Sazonalidade Mensal STL -> Sazonalidade Semanal -> Efeito Feriado -> Tendência Holt Damped).
    """
    def __init__(self, media_movel_tendencia=30):
        self.media_movel_tendencia = media_movel_tendencia
        self.fatores_mensais = {}
        self.fatores_semanais = {}
        self.fatores_feriados = {}
        self.fatores_black_friday = {}
        self.modelo_tendencia = None

    def _calcular_fatores_mensais(self, df):
        # Mascaramento de Feriados para não distorcer o STL
        df_temp = df.copy().sort_values(['id_bu', 'data'])

        # A Black Friday também é mascarada: o pico fica no fator próprio dela,
        # e não espalhado pelo fator de novembro inteiro.
        mask_eventos = (df_temp['Feriado'] == 1) | (df_temp['is_black_friday'] == 1)
        df_temp.loc[mask_eventos, 'acessos'] = np.nan
        df_temp['acessos'] = df_temp.groupby('id_bu')['acessos'].transform(lambda x: x.interpolate(method='linear').bfill().ffill())

        # Só meses completos: o primeiro e o último mês da janela de treino quase sempre
        # estão cortados, e um mês cortado parece um mês fraco no total, derrubando o fator
        # daquele mês do calendário. A média diária não resolve, porque há sazonalidade
        # dentro do mês (início e fim de mês).
        primeiro_dia = df_temp.groupby('id_bu')['data'].transform('min')
        ultimo_dia = df_temp.groupby('id_bu')['data'].transform('max')
        mes_completo = (df_temp['mes_ano'].dt.start_time >= primeiro_dia) & (df_temp['mes_ano'].dt.end_time.dt.normalize() <= ultimo_dia)
        df_temp = df_temp[mes_completo]

        total_mensal = df_temp.groupby(['mes_ano', 'id_bu'])['acessos'].sum().reset_index()
        lista_fator = []
        for bu in total_mensal['id_bu'].unique():
            df_bu = total_mensal[total_mensal['id_bu'] == bu].copy()
            df_bu.set_index('mes_ano', inplace=True)
            res = STL(np.log1p(df_bu['acessos']), period=12, seasonal=13).fit()
            fator_sazonal = np.expm1(res.seasonal) + 1
            lista_fator.append(pd.DataFrame({'id_bu': bu, 'mes': df_bu.index.month, 'fator_mensal': fator_sazonal}))

        df_fat_mes = pd.concat(lista_fator).groupby(['id_bu', 'mes'])['fator_mensal'].mean().reset_index()
        return df_fat_mes.set_index(['id_bu', 'mes'])['fator_mensal'].to_dict()

    def _calcular_fatores_semanais(self, df):
        # Dias de Black Friday ficam fora para não inflar o fator de sexta a segunda
        df = df[df['is_black_friday'] == 0]
        med_geral = df.groupby('id_bu')['acessos_des_mensal'].mean().reset_index(name='med_geral')
        med_sem = df.groupby(['id_bu', 'dia_semana'], observed=True)['acessos_des_mensal'].mean().reset_index(name='med_sem')
        fat_sem = med_sem.merge(med_geral, on='id_bu')
        fat_sem['fator_semanal'] = fat_sem['med_sem'] / fat_sem['med_geral']
        return fat_sem.set_index(['id_bu', 'dia_semana'])['fator_semanal'].to_dict()

    def _calcular_fatores_feriados(self, df):
        media_feriado = df.groupby(['id_bu', 'tipo_dia', 'Feriado'])['acessos_des_semanal'].mean().reset_index()
        df_pivot = media_feriado.pivot_table(index=['id_bu', 'tipo_dia'], columns='Feriado', values='acessos_des_semanal').reset_index()

        if 1 in df_pivot.columns and 0 in df_pivot.columns:
            df_pivot['fator_feriado'] = df_pivot[1] / df_pivot[0]
        else:
            df_pivot['fator_feriado'] = 1.0

        return df_pivot.set_index(['id_bu', 'tipo_dia'])['fator_feriado'].to_dict()

    def _calcular_fatores_black_friday(self, df):
        """
        Fator da Black Friday por BU: média do resíduo (já sem sazonalidade mensal,
        semanal e feriado) nos dias da Black Friday dividida pela média das duas semanas
        anteriores. Com mais de um ano no treino, usa a média geométrica entre os anos.
        Sem Black Friday no treino, o fator é 1 (sem efeito).
        """
        fatores = {}
        for bu, df_bu in df.groupby('id_bu'):
            razoes = []
            dias_bf = df_bu.loc[df_bu['is_black_friday'] == 1, 'data']
            for _, dias_ano in dias_bf.groupby(dias_bf.dt.year):
                inicio = dias_ano.min()
                referencia = df_bu[(df_bu['data'] >= inicio - pd.Timedelta(days=14)) & (df_bu['data'] < inicio)
                                   & (df_bu['Feriado'] == 0)]
                media_bf = df_bu.loc[df_bu['data'].isin(dias_ano), 'acessos_residuos'].mean()
                media_ref = referencia['acessos_residuos'].mean()
                if len(referencia) >= 7 and media_ref > 0 and media_bf > 0:
                    razoes.append(media_bf / media_ref)
            fatores[bu] = float(np.exp(np.mean(np.log(razoes)))) if razoes else 1.0
        return fatores

    def treinar(self, df_treino):
        df = df_treino.copy()

        # 1. Sazonalidade Mensal
        self.fatores_mensais = self._calcular_fatores_mensais(df)
        df['fator_mensal'] = df.apply(lambda r: self.fatores_mensais.get((r['id_bu'], r['mes']), 1.0), axis=1)
        df['acessos_des_mensal'] = df['acessos'] / df['fator_mensal']

        # 2. Sazonalidade Semanal
        self.fatores_semanais = self._calcular_fatores_semanais(df)
        df['fator_semanal'] = df.apply(lambda r: self.fatores_semanais.get((r['id_bu'], r['dia_semana']), 1.0), axis=1)
        df['acessos_des_semanal'] = df['acessos_des_mensal'] / df['fator_semanal']

        # 3. Fator de Feriados
        self.fatores_feriados = self._calcular_fatores_feriados(df)
        df['fator_feriado'] = df.apply(lambda r: self.fatores_feriados.get((r['id_bu'], r['tipo_dia']), 1.0) if r['Feriado'] == 1 else 1.0, axis=1)
        df['acessos_residuos'] = df['acessos_des_semanal'] / df['fator_feriado']

        # 3b. Fator da Black Friday (tirado do resíduo para não puxar a tendência)
        self.fatores_black_friday = self._calcular_fatores_black_friday(df)
        df['fator_black_friday'] = df.apply(lambda r: self.fatores_black_friday.get(r['id_bu'], 1.0) if r['is_black_friday'] == 1 else 1.0, axis=1)
        df['acessos_residuos'] = df['acessos_residuos'] / df['fator_black_friday']

        # 4. Tendência (Holt Damped)
        tendencia_base = df['acessos_residuos'].rolling(window=self.media_movel_tendencia, min_periods=1).mean()
        self.modelo_tendencia = ExponentialSmoothing(
            tendencia_base.bfill(),
            trend='add',
            damped_trend=True,
            initialization_method="estimated"
        ).fit()

    def prever(self, df_futuro, dias_projecao):
        df_proj = df_futuro.copy()

        # Mapeamento
        df_proj['fator_mensal'] = df_proj.apply(lambda r: self.fatores_mensais.get((r['id_bu'], r['mes']), 1.0), axis=1)
        df_proj['fator_semanal'] = df_proj.apply(lambda r: self.fatores_semanais.get((r['id_bu'], r['dia_semana']), 1.0), axis=1).astype(float).fillna(1.0)
        df_proj['fator_feriado'] = df_proj.apply(lambda r: self.fatores_feriados.get((r['id_bu'], r['tipo_dia']), 1.0) if r['Feriado'] == 1 else 1.0, axis=1)
        df_proj['fator_black_friday'] = df_proj.apply(lambda r: self.fatores_black_friday.get(r['id_bu'], 1.0) if r['is_black_friday'] == 1 else 1.0, axis=1)

        # Projeção e Recomposição
        df_proj['tendencia_projetada'] = self.modelo_tendencia.forecast(dias_projecao).values
        # Acesso não pode ser negativo: a tendência Holt amortecida pode cruzar o zero
        df_proj['projecao_acessos'] = (df_proj['tendencia_projetada'] * df_proj['fator_mensal'] * df_proj['fator_semanal']
                                       * df_proj['fator_feriado'] * df_proj['fator_black_friday']).clip(lower=0)
        return df_proj

if __name__ == "__main__":

    # --- 1. Carregamento de Dados ---
    print("Carregando Dados...")

    # --- 2. Tratamento Inicial (Calendário) ---
    print("Aplicando features de calendário...")
    df_feriados = pd.read_csv(caminho_feriados, delimiter=';')
    df_base, df_base_original_cal = montar_series(df_tratado, df_base_original, df_feriados)

    # --- 3. Loop de Modelagem por UF/BU ---
    # DIAS_PROJECAO define APENAS a janela de validação (tamanho do hold-out).
    DIAS_PROJECAO = 60

    # Janela de teste ancorada na DATA DE RODAGEM, [D-60, D-1], e não no fim do
    # histórico de cada série, para que todos os modelos sejam avaliados nos mesmos dias.
    DATA_FIM_TESTE = pd.Timestamp(dia_rodagem).normalize() - pd.Timedelta(days=1)
    DATA_CORTE_TESTE = DATA_FIM_TESTE - pd.Timedelta(days=DIAS_PROJECAO)

    # Base de TREINO do teste: a mesma montagem da produção, como estaria no dia seguinte
    # ao corte (só dados até o corte, mesmo pré-processamento e 730 dias de treino
    # terminando no corte). Antes o recorte de 730 dias era contado do fim do histórico
    # e o teste tirava os 60 dias depois, treinando com ~670 dias, menos que a produção.
    df_tratado_teste, df_base_original_teste = preparar_base(df_og, DATA_CORTE_TESTE + pd.Timedelta(days=1))
    df_base_teste, _ = montar_series(df_tratado_teste, df_base_original_teste, df_feriados)

    # Horizonte de previsão FUTURA contado a partir da DATA DE RODAGEM (não do
    # fim do histórico). O consumidor da previsão (abertura sob demanda) trabalha
    # com current_date + D_MAIS, e D_MAIS chega a 60 — logo o último dia previsto
    # precisa ser dia_rodagem + 60, INCLUSIVE.
    HORIZONTE_DIAS = 60
    DATA_ALVO_FINAL = pd.Timestamp(dia_rodagem).normalize() + pd.Timedelta(days=HORIZONTE_DIAS)
    ufs_disponiveis = df_base['uf'].unique()
    lista_exportacao = []

    for uf in ufs_disponiveis:
        print(f"\n{'='*50}")
        print(f"INICIANDO PROJEÇÕES PARA A UF: {uf}")
        print(f"{'='*50}")

        # Série tratada (sem outliers): usada exclusivamente para treino
        df_uf = df_base[df_base['uf'] == uf].copy()

        # NOVO: série original (com outliers): usada como ground truth no teste
        df_uf_original = df_base_original_cal[df_base_original_cal['uf'] == uf].copy()

        bus_disponiveis = df_uf['id_bu'].unique()

        for bu in bus_disponiveis:
            df_bu = df_uf[df_uf['id_bu'] == bu].copy().sort_values('data')

            # NOVO: fatia original correspondente a esta BU
            df_bu_original = df_uf_original[df_uf_original['id_bu'] == bu].copy().sort_values('data')

            if len(df_bu) <= DIAS_PROJECAO:
                print(f"--- Pulando BU {bu} | UF {uf}: Histórico insuficiente ---")
                continue

            # === PARTE A: VALIDAÇÃO CRUZADA (TESTE) ===
            data_corte = DATA_CORTE_TESTE

            # Treino: série SEM outliers (tratada), montada como a produção estaria no corte
            df_treino = df_base_teste[(df_base_teste['uf'] == uf) & (df_base_teste['id_bu'] == bu)].copy().sort_values('data')

            # NOVO: período de teste extraído da série ORIGINAL (com outliers),
            # garantindo que os acessos_reais reflitam o que de fato aconteceu.
            df_teste = df_bu_original[(df_bu_original['data'] > data_corte) & (df_bu_original['data'] <= DATA_FIM_TESTE)].copy()

            if df_teste.empty: continue

            modelo_teste = ModeloDecomposicaoSazonal(media_movel_tendencia=30)
            modelo_teste.treinar(df_treino)  # Treino continua com a série tratada
            df_proj_teste = modelo_teste.prever(df_teste, dias_projecao=len(df_teste))

            # acessos_reais agora vêm da série original
            df_proj_teste['acessos_reais'] = df_teste['acessos'].values
            df_proj_teste['cenario'] = 'Teste (Validação)'

            y_real = df_proj_teste['acessos_reais'].values
            y_previsto = df_proj_teste['projecao_acessos'].values
            denominador_seguro = np.where(y_real == 0, 1e-9, y_real)

            df_proj_teste['erro_perc_com_sinal'] = np.clip((y_real - y_previsto) / denominador_seguro, -1.0, 1.0)
            df_proj_teste['erro_perc_absoluto'] = np.abs(df_proj_teste['erro_perc_com_sinal'])
            lista_exportacao.append(df_proj_teste)

            # === PARTE B: PROJEÇÃO REAL PARA O FUTURO ===
            # NOVO: o modelo futuro é treinado na série tratada COMPLETA
            # (equivalente ao df_s_completo do Prophet, que usa df_treino + df_teste
            # já processados — aqui mantemos df_bu inteiro, que é a série tratada).
            modelo_futuro = ModeloDecomposicaoSazonal(media_movel_tendencia=30)
            modelo_futuro.treinar(df_bu)  # df_bu = série tratada completa

            # Antes o futuro usava DIAS_PROJECAO (60) contado a partir do fim do
            # histórico (D-1), o que parava a projeção em D+59 e deixava o dia
            # D+60 sem previsão. Agora o número de passos vem da distância até
            # DATA_ALVO_FINAL, cobrindo o horizonte completo mesmo que o
            # histórico chegue com mais atraso.
            data_inicio_futuro = df_bu['data'].max() + pd.Timedelta(days=1)
            dias_futuro = int((DATA_ALVO_FINAL - df_bu['data'].max().normalize()).days)
            df_futuro_base = gerar_dataframe_futuro(data_inicio_futuro, dias_futuro, uf, bu, df_feriados)

            df_proj_futuro = modelo_futuro.prever(df_futuro_base, dias_projecao=dias_futuro)

            df_proj_futuro['acessos_reais'] = np.nan
            df_proj_futuro['erro_perc_com_sinal'] = np.nan
            df_proj_futuro['erro_perc_absoluto'] = np.nan
            df_proj_futuro['cenario'] = 'Futuro (Projeção)'

            lista_exportacao.append(df_proj_futuro)

            # === PARTE C: GRÁFICO UNIFICADO ===
            # NOVO: passa df_teste (original) para o gráfico mostrar os reais verdadeiros
            plotar_e_avaliar(df_treino, df_teste, df_proj_teste, df_proj_futuro, uf, bu)

    # --- 4. Exportação do Arquivo Consolidado ---
    print("\nConsolidando resultados e gerando arquivo de exportação...")
    df_exportacao_final = pd.concat(lista_exportacao, ignore_index=True)

    colunas_finais = [
        'data', 'uf', 'id_bu', 'cenario', 'dia_semana', 'tipo_dia', 'Feriado',
        'fator_mensal', 'fator_semanal', 'fator_feriado', 'tendencia_projetada',
        'projecao_acessos', 'acessos_reais', 'erro_perc_absoluto', 'erro_perc_com_sinal'
    ]
    df_exportacao_final = df_exportacao_final[colunas_finais]
    # Onde vai salvar os resultados detalhados
    pasta_dataframes = os.path.join(DIRETORIO_RAIZ_DECOMPOSICAO, 'model_results','dataframes')
    os.makedirs(pasta_dataframes, exist_ok=True)
    caminho_exportacao_csv = os.path.join(pasta_dataframes,f"previsoes_e_erros_detalhados_{dia_rodagem}.csv")
    caminho_exportacao_json = os.path.join(pasta_dataframes,f"previsoes_e_erros_detalhados_{dia_rodagem}.json")
    df_exportacao_final['data_rodagem'] = dia_rodagem
    df_exportacao_final.to_csv(caminho_exportacao_csv, index=False)
    df_exportacao_final.to_json(caminho_exportacao_json, orient='records')
    print(f"Sucesso! Arquivo gerados")


# --- 5. Métricas Agregadas por Série (UF / BU) ---
print("\nCalculando métricas agregadas de validação (WAPE, MAPE, R²)...")
    # Filtra apenas o cenário de teste para calcular as métricas
df_teste_metricas = df_exportacao_final[df_exportacao_final['cenario'] == 'Teste (Validação)'].copy()

df_metricas_serie = calcular_metricas_agregadas_por_serie_com_wpe(
        df=df_teste_metricas,
        y_true_col='acessos_reais',
        y_pred_col='projecao_acessos',
        col_uf='uf',
        col_bu='id_bu',
        exibir=True
    )

df_metricas_serie['data_rodagem'] = dia_rodagem
df_metricas_serie = df_metricas_serie[['uf', 'id_bu','n', 'WAPE', 'MAPE', 'R2','data_rodagem', 'wpe']]

if not df_metricas_serie.empty:
        # Salva o dataframe de métricas
        caminho_metricas_csv = os.path.join(pasta_dataframes, f"metricas_series_{dia_rodagem}.csv")
        caminho_metricas_json = os.path.join(pasta_dataframes, f"metricas_series_{dia_rodagem}.json")
        df_metricas_serie.to_csv(caminho_metricas_csv, index=False)
        df_metricas_serie.to_json(caminho_metricas_json, orient='records')
        print(f"Métricas salvas em: {caminho_metricas_csv}")

print(f"Sucesso! Arquivos gerados")

# # Ajeitando os arquivos para salvar


resultados_previsoes = df_teste_metricas[['data', 'uf', 'id_bu',  'projecao_acessos', 'acessos_reais']]

# Adicionar a data_rodagem ao dataframe de resultados
resultados_previsoes['data_rodagem'] = dia_rodagem

# mudar a data de projecao_acessos para acessos_previstos
resultados_previsoes.rename(columns={'projecao_acessos': 'acessos_previstos'}, inplace=True)

# Salvando na pasta como CSV e JSON

caminho_resultados_csv = os.path.join(pasta_dataframes, f"resultados_previsoes_decomposicao_{dia_rodagem}.csv")
caminho_resultados_json = os.path.join(pasta_dataframes, f"resultados_previsoes_decomposicao_{dia_rodagem}.json")
resultados_previsoes.to_csv(caminho_resultados_csv, index=False)
resultados_previsoes.to_json(caminho_resultados_json, orient='records')
print(f"Resultados de previsões salvos em: {caminho_resultados_csv}")

# Agora fazendo o mesmo para o dataframe de previsões mesmo

acessos_previstos_futuros = df_exportacao_final[df_exportacao_final['cenario'] == 'Futuro (Projeção)'].copy()

# selecionando apenas as colunas relevantes
acessos_previstos_futuros = acessos_previstos_futuros[['data', 'uf', 'id_bu', 'projecao_acessos']]

# Adicionar a data_rodagem ao dataframe de previsões futuras
acessos_previstos_futuros['data_rodagem'] = dia_rodagem

# mudar a data de projecao_acessos para acessos_previstos
acessos_previstos_futuros.rename(columns={'projecao_acessos': 'acessos_previstos'}, inplace=True)

# Botando o cabeçario da df_metricas_serie tudo minusculo para ficar igual ao nome das colunas do banco de dados
df_metricas_serie.columns = [col.lower() for col in df_metricas_serie.columns]

# Salvando na pasta como CSV e JSON

caminho_prev_futuros_csv = os.path.join(pasta_dataframes, f"acessos_previstos_por_uf_bu_decomposicao_{dia_rodagem}.csv")
caminho_prev_futuros_json = os.path.join(pasta_dataframes, f"acessos_previstos_por_uf_bu_decomposicao_{dia_rodagem}.json")
acessos_previstos_futuros.to_csv(caminho_prev_futuros_csv, index=False)
acessos_previstos_futuros.to_json(caminho_prev_futuros_json, orient='records')
print(f"Previsões futuras salvas em: {caminho_prev_futuros_csv}")

print("\n" + "="*50)
print("INICIANDO EXPORTAÇÃO PARA O BANCO DE DADOS...")
print("="*50)

tabelas = {
    'decomposicao_resultados_metricas': df_metricas_serie,
    'decomposicao_resultados_previsoes': resultados_previsoes,
    'decomposicao_previsoes_calendario' : acessos_previstos_futuros
}

for nome_tabela, df_alvo in tabelas.items():
    subir_df_para_banco(
        df=df_alvo,
        nome_tabela=nome_tabela,
        data_rodagem=dia_rodagem
    )
print("\n" + "="*50)
print("PIPELINE DECOMPOSIÇÃO FINALIZADO!")
print("="*50)

# Falha só no banco novo (com DB_ESCRITA=ambos) sai com código próprio para o orquestrador.
encerrar_script("Decomposicao")
