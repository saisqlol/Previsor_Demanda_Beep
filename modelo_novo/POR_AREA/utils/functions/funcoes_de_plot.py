import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

dia_rodagem = datetime.now().strftime("%Y-%m-%d")
print(f"Data de rodagem do modelo: {dia_rodagem}")

# ---------------------------------------------------------
# CONFIGURAÇÃO DE DIRETÓRIOS ESTÁTICA (Blindada contra erro de execução)
# ---------------------------------------------------------
try:
    # Pega o caminho absoluto DESTE ARQUIVO (funcoes_de_plot.py)
    # E volta duas pastas: functions -> utils -> SARIMAX
    CAMINHO_RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
except NameError:
    # Backup caso você rode essa célula isolada num Jupyter Notebook
    CAMINHO_RAIZ = os.path.abspath(os.path.join(os.getcwd(), '..', '..'))

# Monta o caminho exato para a pasta de destino
DIRETORIO_GRAFICOS = os.path.join(CAMINHO_RAIZ, 'model_results', 'graphics')

# Garante que a árvore de pastas exista logo que o módulo for importado
os.makedirs(DIRETORIO_GRAFICOS, exist_ok=True)
print(f"Pasta de gráficos apontada para: {DIRETORIO_GRAFICOS}")


def plotar_real_vs_previsto(df_prev, pasta_destino=DIRETORIO_GRAFICOS, nome_arquivo=f'validacao_rolling_forecast - {dia_rodagem}.png'):
    """
    Plota gráficos comparativos de acessos reais vs previstos para cada UF e BU,
    e salva o resultado dinamicamente na pasta de resultados.
    """
    df_prev = df_prev.copy()
    df_prev['data'] = pd.to_datetime(df_prev['data'])
    
    ufs = df_prev['uf'].unique()
    bus = df_prev['id_bu'].unique()
    
    fig, axes = plt.subplots(nrows=len(ufs), ncols=len(bus), figsize=(16, 4 * len(ufs)))
    
    if len(ufs) == 1 and len(bus) == 1:
        axes = np.array([[axes]])
    elif len(ufs) == 1 or len(bus) == 1:
        axes = axes.reshape(len(ufs), len(bus))
        
    for i, uf in enumerate(ufs):
        for j, bu in enumerate(bus):
            ax = axes[i, j]
            
            df_plot = df_prev[(df_prev['uf'] == uf) & (df_prev['id_bu'] == bu)].copy()
            if df_plot.empty:
                ax.axis('off')
                continue
                
            df_plot = df_plot.set_index('data').sort_index()
            nome_bu = 'Vacinas' if bu == 1 else 'Laboratórios'
            
            ax.plot(df_plot.index, df_plot['acessos_reais'], label='Realizado', color='blue', linewidth=2)
            ax.plot(df_plot.index, df_plot['acessos_previstos'], label='Previsto (SARIMAX)', color='red', linestyle='--', linewidth=2)
            
            ax.set_title(f'{uf} - {nome_bu}', fontsize=12, fontweight='bold')
            ax.set_ylabel('Acessos')
            ax.grid(True, alpha=0.3, linestyle=':')
            ax.legend(loc='upper left')
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

    plt.suptitle('Validação do Modelo: Acessos Reais vs. Previstos', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    # SALVAMENTO DINÂMICO
    caminho_completo = os.path.join(pasta_destino, nome_arquivo)
    plt.savefig(caminho_completo, dpi=300, bbox_inches='tight')
    print(f"Gráfico salvo com sucesso em: {caminho_completo}")

    plt.show()
    
def plotar_futuro_oficial(df_historico, df_futuro, pasta_destino=DIRETORIO_GRAFICOS, nome_arquivo=f'projecao_oficial_60dias - {dia_rodagem}.png'):
    """
    Plota o histórico real (azul) conectado à projeção futura de produção (verde)
    e salva o gráfico dinamicamente na pasta de resultados.
    """
    ufs = df_futuro['uf'].unique()
    bus = df_futuro['id_bu'].unique()
    
    fig, axes = plt.subplots(nrows=len(ufs), ncols=len(bus), figsize=(16, 4 * len(ufs)))
    
    if len(ufs) == 1 and len(bus) == 1:
        axes = np.array([[axes]])
    elif len(ufs) == 1 or len(bus) == 1:
        axes = axes.reshape(len(ufs), len(bus))
        
    for i, uf in enumerate(ufs):
        for j, bu in enumerate(bus):
            ax = axes[i, j]
            
            # Dados Históricos (Apenas os últimos 60 dias reais para não achatar o gráfico)
            hist = df_historico[(df_historico['uf'] == uf) & (df_historico['id_bu'] == bu)].copy()
            hist['data'] = pd.to_datetime(hist['data'])
            hist = hist.set_index('data').sort_index()
            
            data_corte = hist.index[-1] - pd.Timedelta(days=60)
            hist_recente = hist[hist.index >= data_corte]
            
            # Dados Futuros Oficiais
            fut = df_futuro[(df_futuro['uf'] == uf) & (df_futuro['id_bu'] == bu)].copy()
            fut = fut.set_index('data').sort_index()
            
            nome_bu = 'Vacinas' if bu == 1 else 'Laboratórios'
            
            ax.plot(hist_recente.index, hist_recente['acessos'], label='Histórico Real', color='blue', linewidth=2)
            ax.plot(fut.index, fut['acessos_previstos'], label='Projeção Oficial (60 dias)', color='green', linestyle='--', linewidth=2)
            
            # Linha demarcando onde o mundo real acabou e o futuro começou
            ax.axvline(x=hist.index[-1], color='black', linestyle=':', alpha=0.7)
            
            ax.set_title(f'{uf} - {nome_bu}', fontsize=12, fontweight='bold')
            ax.set_ylabel('Acessos')
            ax.grid(True, alpha=0.3, linestyle=':')
            ax.legend(loc='upper left')
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

    plt.suptitle('Produção Beep Saúde: Projeção Oficial de Alocação (60 Dias)', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    os.makedirs(pasta_destino, exist_ok=True)
    caminho_completo = os.path.join(pasta_destino, nome_arquivo)
    plt.savefig(caminho_completo, dpi=300, bbox_inches='tight')
    print(f"Gráfico de projeção futura salvo com sucesso em: {caminho_completo}")

    # Exibe no notebook/logs
    plt.show()
    
def analisar_vies(df_prev, pasta_destino=DIRETORIO_GRAFICOS, nome_arquivo=f'analise_vies_residuos - {dia_rodagem}.png'):
    """
    Calcula o Viés Percentual, plota o gráfico de Resíduos (Erro)
    e salva a imagem dinamicamente na pasta de resultados.
    """
    df_vies = df_prev.copy()
    df_vies['data'] = pd.to_datetime(df_vies['data'])
    
    # 1. Cálculo do Erro Residual
    # Erro Positivo: Real > Previsto (Subestimou / Faltou alocação)
    # Erro Negativo: Real < Previsto (Superestimou / Sobrou alocação)
    df_vies['erro'] = df_vies['acessos_reais'] - df_vies['acessos_previstos']
    
    # 2. Tabela Analítica de Viés
    tabela_vies = df_vies.groupby(['uf', 'id_bu']).agg(
        acessos_reais_total=('acessos_reais', 'sum'),
        previsao_total=('acessos_previstos', 'sum'),
        erro_medio=('erro', 'mean'),
        erro_acumulado=('erro', 'sum')
    ).reset_index()
    
    # Cálculo do Viés Percentual (MPE - Mean Percentage Error em relação ao total)
    tabela_vies['vies_percentual (%)'] = (tabela_vies['erro_acumulado'] / tabela_vies['acessos_reais_total']) * 100
    
    # Arredondamentos para facilitar a leitura
    tabela_vies = tabela_vies.round(2)
    
    # 3. Plotagem do Gráfico de Resíduos
    ufs = df_vies['uf'].unique()
    bus = df_vies['id_bu'].unique()
    
    fig, axes = plt.subplots(nrows=len(ufs), ncols=len(bus), figsize=(16, 4 * len(ufs)))
    
    if len(ufs) == 1 and len(bus) == 1:
        axes = np.array([[axes]])
    elif len(ufs) == 1 or len(bus) == 1:
        axes = axes.reshape(len(ufs), len(bus))
        
    for i, uf in enumerate(ufs):
        for j, bu in enumerate(bus):
            ax = axes[i, j]
            
            df_plot = df_vies[(df_vies['uf'] == uf) & (df_vies['id_bu'] == bu)].sort_values('data')
            
            if df_plot.empty:
                ax.axis('off')
                continue
                
            nome_bu = 'Vacinas' if bu == 1 else 'Laboratórios'
            
            # Barras Azuis para Subestimativas (faltou slot)
            # Barras Vermelhas para Superestimativas (sobrou slot)
            cores = ['red' if x < 0 else 'blue' for x in df_plot['erro']]
            
            ax.bar(df_plot['data'], df_plot['erro'], color=cores, alpha=0.7)
            ax.axhline(y=0, color='black', linestyle='--', linewidth=2)
            
            ax.set_title(f'{uf} - {nome_bu}', fontsize=12, fontweight='bold')
            ax.set_ylabel('Erro (Real - Previsto)')
            ax.grid(True, alpha=0.3, linestyle=':')
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

    plt.suptitle('Análise de Viés: Gráfico de Resíduos (Onde o modelo erra?)', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()

    # Garante que a pasta destino existe
    os.makedirs(pasta_destino, exist_ok=True)
    
    # Monta o caminho completo e salva
    caminho_completo = os.path.join(pasta_destino, nome_arquivo)
    plt.savefig(caminho_completo, dpi=300, bbox_inches='tight')
    print(f"Gráfico de resíduos salvo com sucesso em: {caminho_completo}")
    
    # Exibe no notebook/logs
    plt.show()
    
    return tabela_vies