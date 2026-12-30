# %%
import sys
from pathlib import Path
import os
import re
import joblib
import itertools
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sqlalchemy import text
from dotenv import load_dotenv, find_dotenv
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_percentage_error, r2_score

load_dotenv(find_dotenv())

# Desabilitar warnings para uma visualização mais limpa
import warnings
warnings.filterwarnings('ignore')

try:
    # Modo Produção (.py / Airflow): Pega a pasta do script e SOBE UM NÍVEL
    DIRETORIO_RAIZ_COMBINADO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
except NameError:
    # Modo Desenvolvimento (Jupyter): Pega a pasta atual e SOBE UM NÍVEL
    DIRETORIO_RAIZ_COMBINADO = os.path.abspath(os.path.join(os.getcwd(), '..'))

# Adiciona a pasta raiz no path do Python para ele enxergar a 'utils'
if DIRETORIO_RAIZ_COMBINADO not in sys.path:
    sys.path.append(DIRETORIO_RAIZ_COMBINADO)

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

# Utilizadores
from utils.analisadores_estatisticos import (
    detectar_outliers_iqr_sazonal_por_serie,
    tratar_outliers_serie
)
from utils.postgree.base_dados_acessos import (
    acessos_area_bu,
    previsao_calendarios_lgbm,
    previsao_futuro_lgbm,
    areas
)

# %%
CAMINHO_RAIZ = os.path.abspath(os.path.join(os.getcwd(), '..'))

# %%
# Conexão: modelo_novo/conexao_banco.py escolhe o banco por DB_LEITURA / DB_ESCRITA.
engine_leitura = conexao("leitura")     # dados de origem
engine_controle = conexao("controle")   # releitura das tabelas que o próprio projeto grava
log_modo("Modelo_Combinatorio")

# %%
df_og = pd.read_sql(acessos_area_bu(), engine_leitura)
df_og['data'] = pd.to_datetime(df_og['data'])
print(f"Total de registros carregados: {len(df_og)}")
df = df_og.copy()

# %% [markdown]
# # Pegando as previsões dos modelos

# %%
# data de hoje para nomear os arquivos de resultados
data_atual = datetime.now().strftime('%Y-%m-%d')

# %%
def consulta_tabelas(nome_tabela):
    return text(f"""
SELECT * FROM {tabela('alocacao', nome_tabela, 'controle')}
WHERE data_rodagem = '{data_atual}'
""")

# %%
# Assegurando o intervalo correto de datas para as séries
data_corte_teste = pd.to_datetime(data_atual)
serie_teste_inicio = data_corte_teste - timedelta(days=60)
serie_teste_fim = data_corte_teste - timedelta(days=1)

print(f"Intervalo de teste: {serie_teste_inicio} a {serie_teste_fim}")

# %% [markdown]
# # Preparando a previsão do LGBM

# %%
Previsao_LGBM = pd.read_sql(previsao_calendarios_lgbm(), engine_leitura)

# %%
# Pegar apenas o que tá no intervalo de teste
Previsao_LGBM['data'] = pd.to_datetime(Previsao_LGBM['data'])
Previsao_LGBM = Previsao_LGBM[(Previsao_LGBM['data'] >= serie_teste_inicio) & (Previsao_LGBM['data'] <= serie_teste_fim)]

# %%
areas_df = pd.read_sql(areas(), engine_leitura)

# %%
Previsao_LGBM = Previsao_LGBM.merge(areas_df[['id_area', 'id_bu', 'uf']], left_on='id_area', right_on='id_area', how='left')

# %%
Previsao_LGBM = Previsao_LGBM.groupby(['data','uf', 'id_bu'])['previsao_calendarios_carregados'].sum().reset_index()

# %%
# Mudando o nome da coluna previsao_calendarios_carregados para acessos_previstos para ficar mais claro
Previsao_LGBM.rename(columns={'previsao_calendarios_carregados': 'acessos_previstos'}, inplace=True)

# %% [markdown]
# ## Fazendo o mesmo pro futuro

# %%
Previsao_Futura_LGBM = pd.read_sql(previsao_futuro_lgbm(), engine_leitura)

# %%
# Colocar que a data tem que ser maior que hoje
data_atual_dt = pd.to_datetime(data_atual)
Previsao_Futura_LGBM['data'] = pd.to_datetime(Previsao_Futura_LGBM['data'])
Previsao_Futura_LGBM = Previsao_Futura_LGBM[Previsao_Futura_LGBM['data'] > data_atual_dt]

# %%
Previsao_Futura_LGBM = Previsao_Futura_LGBM.merge(areas_df[['id_area', 'id_bu', 'uf']], left_on='id_area', right_on='id_area', how='left')

# %%
Previsao_Futura_LGBM = Previsao_Futura_LGBM.groupby(['data','uf', 'id_bu'])['previsao_calendarios_carregados'].sum().reset_index()

# %%
# Mudando o nome da coluna para evitar confusão
Previsao_Futura_LGBM.rename(columns={'previsao_calendarios_carregados': 'acessos_previstos'}, inplace=True)

# %% [markdown]
# # Pegando as demais

# %%
# Pegando as previsões pelo BD
Previsao_Prophet = pd.read_sql(consulta_tabelas('prophet_resultados_previsoes'), engine_controle)
Previsao_Prophet['data'] = pd.to_datetime(Previsao_Prophet['data'])

Previsao_Decomposicao = pd.read_sql(consulta_tabelas('decomposicao_resultados_previsoes'), engine_controle)
Previsao_Decomposicao['data'] = pd.to_datetime(Previsao_Decomposicao['data'])

Previsao_Sarimax = pd.read_sql(consulta_tabelas('sarimax_resultados_previsoes'), engine_controle)
Previsao_Sarimax['data'] = pd.to_datetime(Previsao_Sarimax['data'])

# %%
# Ver na previsao_sarimax quantas datas tem por uf bu
print("Contagem de datas no SARIMAX:")
print(Previsao_Sarimax.groupby(['uf', 'id_bu'])['data'].nunique())

# %%
# Filtrar para que todos tenham o mesmo intervalo de datas (últimos 60 dias)
Previsao_Prophet = Previsao_Prophet[(Previsao_Prophet['data'] >= serie_teste_inicio) & (Previsao_Prophet['data'] <= serie_teste_fim)]
Previsao_Decomposicao = Previsao_Decomposicao[(Previsao_Decomposicao['data'] >= serie_teste_inicio) & (Previsao_Decomposicao['data'] <= serie_teste_fim)]
Previsao_Sarimax = Previsao_Sarimax[(Previsao_Sarimax['data'] >= serie_teste_inicio) & (Previsao_Sarimax['data'] <= serie_teste_fim)]

# %%
Previsao_Futura_Prophet = pd.read_sql(consulta_tabelas('prophet_previsoes_calendario'), engine_controle)
Previsao_Futura_Decomposicao = pd.read_sql(consulta_tabelas('decomposicao_previsoes_calendario'), engine_controle)
Previsao_Futura_Sarimax = pd.read_sql(consulta_tabelas('sarimax_previsoes_calendario'), engine_controle)

# %%
# CORREÇÃO: mesmo problema de alinhamento do bloco de previsão futura (ver
# "Fazendo a previsão final" mais abaixo) também acontece aqui, na base de
# backtest usada pra escolher o campeão — os modelos podem ter contagens de
# dias diferentes por UF/BU dentro da mesma janela de teste (ex.: gaps
# pontuais de dados de um grupo específico), e concatenar por posição
# desalinha os modelos silenciosamente — o que pode viciar a escolha do
# "melhor modelo" pra aquele grupo. Junção agora é pela chave (data, uf, id_bu).

# %% [markdown]
# # Combinador de modelos

# %%
combos_uf_bu_teste = pd.concat([
    Previsao_Prophet[['uf', 'id_bu']],
    Previsao_Decomposicao[['uf', 'id_bu']],
    Previsao_Sarimax[['uf', 'id_bu']],
]).drop_duplicates()

datas_teste = pd.date_range(start=serie_teste_inicio, end=serie_teste_fim, freq='D')
esqueleto_teste = combos_uf_bu_teste.merge(pd.DataFrame({'data': datas_teste}), how='cross')

def _previsao_teste_por_chave(df, nome_coluna, incluir_reais=False):
    colunas = ['data', 'uf', 'id_bu', 'acessos_previstos'] + (['acessos_reais'] if incluir_reais else [])
    return df[colunas].rename(columns={'acessos_previstos': nome_coluna})

df_base_teste = esqueleto_teste.merge(_previsao_teste_por_chave(Previsao_LGBM, 'A'), on=['data', 'uf', 'id_bu'], how='left')
df_base_teste = df_base_teste.merge(_previsao_teste_por_chave(Previsao_Decomposicao, 'B'), on=['data', 'uf', 'id_bu'], how='left')
df_base_teste = df_base_teste.merge(_previsao_teste_por_chave(Previsao_Sarimax, 'C'), on=['data', 'uf', 'id_bu'], how='left')
df_base_teste = df_base_teste.merge(_previsao_teste_por_chave(Previsao_Prophet, 'D', incluir_reais=True), on=['data', 'uf', 'id_bu'], how='left')

# 1. CRIAÇÃO DOS DADOS DE COMBINAÇÃO
df_modelos = df_base_teste[['A', 'B', 'C', 'D']]

# 2. SELEÇÃO DOS MODELOS
modelos_selecionados = ['B', 'C', 'D']
df_resultado = df_modelos.copy()

# 3. GERAÇÃO DAS COMBINAÇÕES E CÁLCULO DA MÉDIA
for tamanho in range(2, len(modelos_selecionados) + 1):
    for comb in itertools.combinations(modelos_selecionados, tamanho):
        nome_coluna = f"Modelo {''.join(comb)}"
        colunas_comb = list(comb)
        df_resultado[nome_coluna] = df_modelos[colunas_comb].mean(axis=1).clip(lower=0)

print("Combinações geradas com sucesso.")

# %%
# Pegar a base central
serie = df_base_teste[['data', 'uf', 'id_bu', 'acessos_reais']]

# %%
# Agregando a essa série as previsões de cada modelo combinado
df_final = pd.concat([serie, df_resultado], axis=1)

# Remover os modelos individuais, focando apenas nas combinações
colunas_para_remover = ['A', 'B', 'C', 'D']
df_final = df_final.drop(columns=colunas_para_remover)

# Dias sem nenhum evento 'calendario_carregado' nao geram linha na base de acessos,
# entao chegam aqui como NaN. Para esta serie, ausencia de registro significa zero
# acesso -- e um unico NaN em acessos_reais faz o r2_score levantar ValueError,
# deixando o R2 (e, por consequencia, o score) nulo para o grupo inteiro.
# WAPE e WPE nao quebravam porque np.sum() sobre uma Series ignora NaN, o que ainda
# deixava as tres metricas calculadas sobre amostras de tamanhos diferentes.
dias_sem_registro = int(df_final['acessos_reais'].isna().sum())
if dias_sem_registro:
    print(f"[AVISO] {dias_sem_registro} dia(s) sem registro de acessos reais. Assumindo 0 acesso.")
df_final['acessos_reais'] = df_final['acessos_reais'].fillna(0)

# %% [markdown]
# # Calculando o WAPE, WPE e R2 para todos os modelos

# %%
resultados_detalhados = []
resultados_gerais = []

# Começa a partir da 5ª coluna para pular 'data', 'uf', 'id_bu', 'acessos_reais'
for coluna in df_final.columns[4:]:
    metricas_grupo = []

    for (uf, id_bu), grupo in df_final.groupby(['uf', 'id_bu']):
        # Uma combinacao so tem previsao no dia em que pelo menos um dos modelos
        # que a compoem tem. Quando Prophet e Decomposicao nao emitem linha para
        # uma data (ex.: dia sem registro de acesso), 'Modelo BD' fica NaN, e o
        # r2_score levanta ValueError para o grupo inteiro -- enquanto WAPE e WPE
        # passam, porque np.sum() sobre uma Series ignora NaN.
        # Descartar o par (real, previsto) quando qualquer um dos dois e NaN
        # deixa as tres metricas sobre a mesma amostra. WAPE e WPE nao mudam de
        # valor: eles ja ignoravam esses dias, so que de forma implicita.
        par_valido = grupo['acessos_reais'].notna() & grupo[coluna].notna()
        descartados = int((~par_valido).sum())
        if descartados:
            print(f"[AVISO] {uf}/{id_bu} no modelo {coluna}: {descartados} dia(s) sem previsao, fora do calculo das metricas.")

        y_real = grupo.loc[par_valido, 'acessos_reais']
        y_pred = grupo.loc[par_valido, coluna]

        if len(y_real) < 2:
            print(f"[AVISO] {uf}/{id_bu} no modelo {coluna}: apenas {len(y_real)} dia(s) validos, metricas nao calculadas.")
            metricas_grupo.append({'Modelo': coluna, 'UF': uf, 'ID_BU': id_bu,
                                   'WAPE': np.nan, 'WPE': np.nan, 'R2': np.nan})
            continue

        soma_real = np.sum(y_real)
        if soma_real == 0:
            wape = np.nan
            wpe = np.nan
        else:
            wape = calcular_wape(y_real, y_pred)
            wpe = calcular_wpe(y_real, y_pred)

        try:
            r2 = r2_score(y_real, y_pred)
        except Exception as erro_r2:
            print(f"[ERRO] R2 nao calculado para {uf}/{id_bu} no modelo {coluna}: {erro_r2}")
            r2 = np.nan

        metricas_grupo.append({
            'Modelo': coluna,
            'UF': uf,
            'ID_BU': id_bu,
            'WAPE': wape,
            'WPE': wpe,
            'R2': r2
        })

    df_modelo_grupo = pd.DataFrame(metricas_grupo)
    resultados_detalhados.append(df_modelo_grupo)

    resultados_gerais.append({
        'Modelo': coluna,
        'WAPE_Medio': df_modelo_grupo['WAPE'].mean(),
        'WPE_Medio': df_modelo_grupo['WPE'].mean(),
        'R2_Medio': df_modelo_grupo['R2'].mean()
    })

df_metricas_por_grupo = pd.concat(resultados_detalhados, ignore_index=True)
df_metricas_geral = pd.DataFrame(resultados_gerais)

print("\n--- Média Geral por Modelo ---")
print(df_metricas_geral.to_string(index=False))

# %% [markdown]
# ## Salvando os resultados

# %%
pasta_destino = "../model_results/dataframes/"
os.makedirs(pasta_destino, exist_ok=True)

# %%
# Salvando o df_metricas por grupo para análises futuras
df_metricas_por_grupo.to_csv(os.path.join(pasta_destino, f'metricas_performance_por_uf_bu_combinados_{data_atual}.csv'), index=False, sep=';')
df_metricas_por_grupo.to_json(os.path.join(pasta_destino, f'metricas_performance_por_uf_bu_combinados_{data_atual}.json'), orient='records', lines=True)

# %% [markdown]
# # Selecionar o modelo de menor erro

# %%
# Modelo de menor erro médio (WAPE) para cada grupo UF + ID BU
melhores_modelos_por_grupo = df_metricas_por_grupo.loc[df_metricas_por_grupo.groupby(['UF', 'ID_BU'])['WAPE'].idxmin()]

# colocar colunas em minusculo
melhores_modelos_por_grupo.columns = melhores_modelos_por_grupo.columns.str.lower()

# %%
# Criando a tabela df_melhor_previsao
df_melhor_previsao = df_final.copy()
df_melhor_previsao = df_melhor_previsao.merge(melhores_modelos_por_grupo[['uf', 'id_bu', 'modelo']], on=['uf', 'id_bu'], how='left')

def pegar_melhor_previsao(row):
    modelo = row['modelo']
    if pd.isna(modelo):
        return np.nan
    return row[modelo]

df_melhor_previsao['melhor_previsao'] = df_melhor_previsao.apply(pegar_melhor_previsao, axis=1)

# Deixar apenas as colunas relevantes para análise
colunas_relevantes = ['data', 'uf', 'id_bu', 'acessos_reais','modelo', 'melhor_previsao']
df_melhor_previsao = df_melhor_previsao[colunas_relevantes]

# %%
# Salvando os resultados
df_melhor_previsao.to_csv(os.path.join(pasta_destino, f'resultados_previsoes_{data_atual}.csv'), index=False, sep=';')
df_melhor_previsao.to_json(os.path.join(pasta_destino, f'resultados_previsoes_{data_atual}.json'), orient='records', lines=True)

# %% [markdown]
# # Fazendo a previsão final (Futuro)

# %%
# Fazendo a previsão do LGBM igual a do Prophet para teste (conforme regra de negócio definida no script original)
Previsao_Futura_LGBM = Previsao_Futura_Prophet.copy()

# %%
# CORREÇÃO: cada modelo pode gerar uma janela de datas diferente (SARIMAX e
# Decomposição não necessariamente cobrem o mesmo intervalo que o Prophet).
# Concatenar as previsões por POSIÇÃO (índice), como era feito antes, desalinha
# silenciosamente os modelos quando um deles tem um dia a mais ou a menos —
# foi a causa raiz da anomalia de acurácia observada na antecedência de 59 dias.
# Agora a junção é feita pela chave (data, uf, id_bu), e o horizonte final é
# fixado em D+1 até D+HORIZONTE_DIAS a partir da data de rodagem.
# Antes o horizonte parava em D+59 porque SARIMAX, Decomposição e Prophet
# ancoravam a projeção no fim do histórico (D-1) somando 60 dias. Os três agora
# ancoram na data de rodagem e cobrem D+60, que é o dia-alvo da abertura sob
# demanda quando ela roda com D_MAIS=60.
HORIZONTE_DIAS = 60

for _df in (Previsao_Futura_Prophet, Previsao_Futura_Decomposicao, Previsao_Futura_Sarimax, Previsao_Futura_LGBM):
    _df['data'] = pd.to_datetime(_df['data'])

data_rodagem_dt = pd.to_datetime(data_atual)
horizonte_futuro = pd.date_range(start=data_rodagem_dt + timedelta(days=1), periods=HORIZONTE_DIAS, freq='D')

combos_uf_bu = pd.concat([
    Previsao_Futura_Prophet[['uf', 'id_bu']],
    Previsao_Futura_Decomposicao[['uf', 'id_bu']],
    Previsao_Futura_Sarimax[['uf', 'id_bu']],
]).drop_duplicates()

esqueleto_futuro = combos_uf_bu.merge(pd.DataFrame({'data': horizonte_futuro}), how='cross')

def _previsao_por_chave(df, nome_coluna):
    return df[['data', 'uf', 'id_bu', 'acessos_previstos']].rename(columns={'acessos_previstos': nome_coluna})

df_futuros = esqueleto_futuro.merge(_previsao_por_chave(Previsao_Futura_LGBM, 'A'), on=['data', 'uf', 'id_bu'], how='left')
df_futuros = df_futuros.merge(_previsao_por_chave(Previsao_Futura_Decomposicao, 'B'), on=['data', 'uf', 'id_bu'], how='left')
df_futuros = df_futuros.merge(_previsao_por_chave(Previsao_Futura_Sarimax, 'C'), on=['data', 'uf', 'id_bu'], how='left')
df_futuros = df_futuros.merge(_previsao_por_chave(Previsao_Futura_Prophet, 'D'), on=['data', 'uf', 'id_bu'], how='left')

# %%
# Pegar o melhor modelo por grupo para cada linha do df_futuros
df_futuros = df_futuros.merge(melhores_modelos_por_grupo[['uf', 'id_bu', 'modelo']], on=['uf', 'id_bu'], how='left')

# %%
# Pegar a média das previsões futuras baseadas no melhor modelo escolhido
df_futuros['media_previsao'] = np.nan

for modelo_nome in df_futuros['modelo'].unique():
    if pd.isna(modelo_nome):
        continue

    letras = list(modelo_nome.replace('Modelo ', '').strip())
    colunas_alvo = [col for col in letras if col in df_futuros.columns]

    if colunas_alvo:
        mask = df_futuros['modelo'] == modelo_nome
        df_futuros.loc[mask, 'media_previsao'] = df_futuros.loc[mask, colunas_alvo].mean(axis=1).clip(lower=0)

# %%
colunas_relevantes_futuros = ['data', 'uf', 'id_bu', 'modelo', 'media_previsao']
df_futuros_completo = df_futuros[colunas_relevantes_futuros]
df_futuros_completo = df_futuros_completo.rename(columns={'media_previsao': 'acessos_previstos'})
df_futuros_completo['data_rodagem'] = data_atual

# %%
# Salvando projeções futuras
df_futuros_completo.to_csv(os.path.join(pasta_destino, f'acessos_previstos_por_uf_bu_combinado_{data_atual}.csv'), index=False, sep=';')
df_futuros_completo.to_json(os.path.join(pasta_destino, f'acessos_previstos_por_uf_bu_combinado_{data_atual}.json'), orient='records', lines=True)

# %%
print("A UNIÃO FAZ A FORÇA!")
print("Subindo resultados no banco de dados!!")

# %% [markdown]
# # Subindo no banco

# Colocando todas as colunas do df_metricas_por_grupo tudo minusculo para ficar igual ao nome das colunas do banco de dados
df_metricas_por_grupo.columns = [col.lower() for col in df_metricas_por_grupo.columns]

# %%
print("\n" + "="*50)
print("INICIANDO EXPORTAÇÃO PARA O BANCO DE DADOS...")
print("="*50)

dia_rodagem = pd.Timestamp.today().strftime("%Y-%m-%d")

tabelas = {
    'combinado_resultados_metricas': df_metricas_por_grupo,
    'combinado_resultados_previsoes': df_melhor_previsao,
    'combinado_previsoes_calendario': df_futuros_completo
}

for nome_tabela, df_alvo in tabelas.items():
    subir_df_para_banco(
        df=df_alvo,
        nome_tabela=nome_tabela,
        data_rodagem=dia_rodagem
    )

print("\n" + "="*50)
print("PIPELINE COMBINADO FINALIZADO COM SUCESSO!")
print("="*50)

# Falha só no banco novo (com DB_ESCRITA=ambos) sai com código próprio para o orquestrador.
encerrar_script("Modelo_Combinatorio")
