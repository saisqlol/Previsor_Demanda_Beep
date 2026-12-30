import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from utils.functions.eventos import flag_black_friday
dia_rodagem = datetime.now().strftime("%Y-%m-%d")

# ---------------------------------------------------------
# CONFIGURAÇÃO DE DIRETÓRIOS ESTÁTICA (Blindada contra erro de execução)
# ---------------------------------------------------------
try:
    # Pega o caminho absoluto DESTE ARQUIVO
    # E volta duas pastas: functions -> utils -> Decomposicao
    CAMINHO_RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
except NameError:
    # Backup caso você rode essa célula isolada num Jupyter Notebook
    CAMINHO_RAIZ = os.path.abspath(os.path.join(os.getcwd(), '..', '..'))

# Monta o caminho exato para a pasta de destino
DIRETORIO_GRAFICOS = os.path.join(CAMINHO_RAIZ, 'model_results', 'graphics')

# Garante que a árvore de pastas exista logo que o módulo for importado
os.makedirs(DIRETORIO_GRAFICOS, exist_ok=True)
print(f"Pasta de gráficos apontada para: {DIRETORIO_GRAFICOS}")

def preparar_features_calendario(df, feriados):
    """Realiza os merges de feriados e extrai features de data."""
    # Padronizando os nomes das colunas de feriado
    feriados = feriados.rename(columns={"Data": "data", "UF": "uf"})
    feriados["data"] = pd.to_datetime(feriados["data"], format="%d/%m/%Y")
    feriados = feriados[["data", "uf", "Feriado"]].drop_duplicates(subset=["data", "uf"])
    feriados = feriados[feriados['Feriado'] != 'Carnaval Cinzas']

    # Merge com a base principal
    df = pd.merge(df, feriados, on=['data','uf'], how='left')
    df['Feriado'] = df['Feriado'].apply(lambda x: 1 if pd.notna(x) else 0)
    # Regra do recesso de fim de ano
    df['Feriado'] = df.apply(lambda row: 1 if (row['data'].month == 12 and 26 <= row['data'].day <= 30) else row['Feriado'], axis=1)

    df = df.groupby(['data', 'uf', 'id_bu', 'Feriado'])['acessos'].sum().reset_index()

    # Features de calendário
    dias_map = {'Monday': 'Segunda', 'Tuesday': 'Terça', 'Wednesday': 'Quarta', 'Thursday': 'Quinta', 'Friday': 'Sexta', 'Saturday': 'Sábado', 'Sunday': 'Domingo'}
    df['dia_semana'] = pd.Categorical(df['data'].dt.day_name().map(dias_map), categories=list(dias_map.values()), ordered=True)
    df['mes'] = df['data'].dt.month
    df['mes_ano'] = df['data'].dt.to_period('M')
    df['tipo_dia'] = df['dia_semana'].apply(lambda x: 'Fim de Semana' if x in ['Sábado', 'Domingo'] else 'Dia de Semana')
    # Black Friday (sexta a segunda): alta de acessos que se repete todo ano
    df['is_black_friday'] = flag_black_friday(df['data'])

    return df

def gerar_dataframe_futuro(data_inicio, dias, uf, bu, df_feriados):
    """Gera o esqueleto de datas futuras com as features de calendário prontas."""
    datas = pd.date_range(start=data_inicio, periods=dias, freq='D')
    df_fut = pd.DataFrame({'data': datas, 'uf': uf, 'id_bu': bu, 'acessos': np.nan})
    return preparar_features_calendario(df_fut, df_feriados)

def plotar_e_avaliar(df_treino, df_teste, df_proj_teste, df_proj_futuro, uf, bu, pasta_destino=DIRETORIO_GRAFICOS):
    """Gera o gráfico UNIFICADO e avalia as métricas WMAPE e WPE para a etapa de teste."""
    y_real = df_teste['acessos'].values
    y_previsto = df_proj_teste['projecao_acessos'].values

    # Prevenção e cálculos de erro apenas para o TESTE
    soma_real = np.sum(y_real)
    if soma_real == 0: soma_real = 1e-9
    denominador_seguro = np.where(y_real == 0, 1e-9, y_real)

    mape_diario = np.abs(y_real - y_previsto) / denominador_seguro
    mape_diario_capped = np.clip(mape_diario, 0.0, 1.0)
    wmape_capped = (np.sum(mape_diario_capped * y_real) / soma_real)

    mpe_diario = (y_real - y_previsto) / denominador_seguro
    mpe_diario_capped = np.clip(mpe_diario, -1.0, 1.0)
    wpe_capped = (np.sum(mpe_diario_capped * y_real) / soma_real)

    print(f"--- Resultados de Validação: BU {bu} | UF {uf} ---")
    print(f"WMAPE Capped: {wmape_capped:.2f}% | Viés Capped: {wpe_capped:.2f}%")

    # PLOTAGEM GERAL
    plt.figure(figsize=(15, 6))

    sns.lineplot(data=df_treino, x='data', y='acessos', label='Treino (Histórico)', color='blue')
    sns.lineplot(data=df_teste, x='data', y='acessos', label='Teste (Real)', color='black', alpha=0.5)
    sns.lineplot(data=df_proj_teste, x='data', y='projecao_acessos', label='Projeção (Teste)', color='orange', linestyle='--')
    sns.lineplot(data=df_proj_futuro, x='data', y='projecao_acessos', label='Projeção (Futuro)', color='green', linestyle='--')

    plt.title(f'Previsão de Acessos vs Real - BU {bu} ({uf})\nWMAPE Capped (no Teste): {wmape_capped:.2f}% | Viés: {wpe_capped:.2f}%', fontsize=12)
    plt.xlabel('Data')
    plt.ylabel('Acessos')
    plt.legend()
    plt.grid(True, alpha=0.3)
    # SALVAMENTO DINÂMICO
    caminho_completo = os.path.join(pasta_destino, f'previsao_de_acessos_decom uf_{uf}_bu_{bu} - {dia_rodagem}.png')
    plt.savefig(caminho_completo, dpi=300, bbox_inches='tight')
    print(f"Gráfico salvo com sucesso em: {caminho_completo}")
    plt.show()