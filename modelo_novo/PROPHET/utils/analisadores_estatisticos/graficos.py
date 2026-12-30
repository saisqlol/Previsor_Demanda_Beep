"""Funcoes de plotagem para analise de series temporais.
Todos os graficos usam matplotlib + numpy (sem seaborn)."""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.graphics.gofplots import ProbPlot


# Configuracao padrao de tamanho
FIGSIZE = (14, 5)
FIGSIZE_LARGE = (16, 8)


def plotar_serie_temporal(serie, titulo="Serie Temporal", xlabel="Data", ylabel="Valor", 
                          figsize=FIGSIZE, cor='blue', retornar_fig=False):
    """
    Plota a serie temporal com linha e marcadores.
    """
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(serie.index, serie.values, color=cor, linewidth=1.5, marker='o', markersize=2)
    ax.set_title(titulo)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    
    if retornar_fig:
        return fig, ax
    plt.show()


def plotar_decomposicao(decomp_result, titulo="Decomposicao da Serie", 
                        figsize=FIGSIZE_LARGE, retornar_fig=False):
    """
    Plota os componentes da decomposicao sazonal.
    
    decomp_result: dict retornado por decompor_serie_* 
    """
    fig, axes = plt.subplots(4, 1, figsize=figsize, sharex=True)
    
    axes[0].plot(decomp_result["observado"].index, decomp_result["observado"].values, color='blue', linewidth=1)
    axes[0].set_title(f"Observado ({decomp_result['modelo']}, periodo={decomp_result['periodo']})")
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(decomp_result["tendencia"].index, decomp_result["tendencia"].values, color='red', linewidth=1)
    axes[1].set_title("Tendencia")
    axes[1].grid(True, alpha=0.3)
    
    axes[2].plot(decomp_result["sazonalidade"].index, decomp_result["sazonalidade"].values, color='green', linewidth=1)
    axes[2].set_title("Sazonalidade")
    axes[2].grid(True, alpha=0.3)
    
    axes[3].plot(decomp_result["residuo"].index, decomp_result["residuo"].values, color='gray', linewidth=1, marker='o', markersize=1)
    axes[3].set_title("Residuo")
    axes[3].grid(True, alpha=0.3)
    axes[3].set_xlabel("Data")
    
    fig.suptitle(titulo, fontsize=14)
    fig.tight_layout()
    
    if retornar_fig:
        return fig, axes
    plt.show()


def plotar_acf_pacf(serie, nlags=40, titulo="ACF e PACF", 
                    figsize=FIGSIZE_LARGE, retornar_fig=False):
    """
    Plota ACF e PACF lado a lado usando as funcoes do statsmodels.
    """
    serie_clean = serie.dropna()
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    plot_acf(serie_clean, lags=nlags, ax=axes[0], alpha=0.05)
    axes[0].set_title(f"ACF - {titulo}")
    axes[0].grid(True, alpha=0.3)
    
    plot_pacf(serie_clean, lags=nlags, ax=axes[1], alpha=0.05, method='ywm')
    axes[1].set_title(f"PACF - {titulo}")
    axes[1].grid(True, alpha=0.3)
    
    fig.tight_layout()
    
    if retornar_fig:
        return fig, axes
    plt.show()


def plotar_qq_residuos(residuos, titulo="Q-Q Plot dos Residuos",
                       figsize=FIGSIZE, retornar_fig=False):
    """
    Plota Q-Q plot dos residuos vs distribuicao normal.
    """
    residuos_clean = residuos.dropna() if isinstance(residuos, pd.Series) else np.array(residuos)
    residuos_clean = residuos_clean[np.isfinite(residuos_clean)]
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Q-Q plot manual
    quantis_teoricos = np.sort(stats.norm.ppf(np.linspace(0.01, 0.99, len(residuos_clean))))
    quantis_observados = np.sort(residuos_clean)
    
    ax.scatter(quantis_teoricos, quantis_observados, alpha=0.6, s=20, color='blue')
    
    # Linha de referencia (y = x)
    min_val = min(quantis_teoricos.min(), quantis_observados.min())
    max_val = max(quantis_teoricos.max(), quantis_observados.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1.5)
    
    ax.set_title(titulo)
    ax.set_xlabel("Quantis Teoricos (Normal)")
    ax.set_ylabel("Quantis Observados (Residuos)")
    ax.grid(True, alpha=0.3)
    
    fig.tight_layout()
    
    if retornar_fig:
        return fig, ax
    plt.show()


def plotar_previsao_vs_real(y_true, y_pred, datas=None, titulo="Previsao vs Real",
                            figsize=FIGSIZE, retornar_fig=False):
    """
    Plota valores reais vs previstos.
    Se datas for None, usa indices numericos.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    x = datas if datas is not None else np.arange(len(y_true))
    
    ax.plot(x, y_true, label='Real', color='blue', linewidth=1.5, marker='o', markersize=3)
    ax.plot(x, y_pred, label='Previsto', color='orange', linewidth=1.5, marker='s', markersize=3)
    
    ax.set_title(titulo)
    ax.set_xlabel("Data" if datas is not None else "Indice")
    ax.set_ylabel("Acessos")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if datas is not None:
        ax.tick_params(axis='x', rotation=45)
    
    fig.tight_layout()
    
    if retornar_fig:
        return fig, ax
    plt.show()


def plotar_comparacao_modelos(y_true, dict_previsoes, datas=None,
                              titulo="Comparacao de Modelos",
                              figsize=FIGSIZE, retornar_fig=False):
    """
    Compara multiplos modelos em um grafico.
    
    dict_previsoes: dict {nome_modelo: y_pred_array}
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    x = datas if datas is not None else np.arange(len(y_true))
    
    # Real sempre em azul com marcador
    ax.plot(x, y_true, label='Real', color='blue', linewidth=2, marker='o', markersize=4)
    
    # Modelos em cores variadas
    cores = ['orange', 'green', 'red', 'purple', 'brown', 'pink', 'olive', 'cyan']
    for i, (nome, y_pred) in enumerate(dict_previsoes.items()):
        cor = cores[i % len(cores)]
        ax.plot(x, y_pred, label=nome, color=cor, linewidth=1.5, linestyle='--', marker='.', markersize=2)
    
    ax.set_title(titulo)
    ax.set_xlabel("Data" if datas is not None else "Indice")
    ax.set_ylabel("Acessos")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if datas is not None:
        ax.tick_params(axis='x', rotation=45)
    
    fig.tight_layout()
    
    if retornar_fig:
        return fig, ax
    plt.show()
    
def plotar_outliers_por_uf_bu(df_outliers, uf_alvo, bu_alvo, coluna_data='data', coluna_valor='acessos'):
    """
    Filtra o DataFrame por UF e BU específicas e plota a série temporal
    destacando os pontos classificados como outliers.
    """
    # 1. Filtra os dados apenas para a série que queremos analisar
    df_plot = df_outliers[(df_outliers['uf'] == uf_alvo) & (df_outliers['id_bu'] == bu_alvo)].copy()
    
    # Garante que está ordenado por data
    df_plot = df_plot.sort_values(coluna_data)
    
    # Checa se a série existe
    if df_plot.empty:
        print(f"Nenhum dado encontrado para UF='{uf_alvo}' e BU={bu_alvo}.")
        return
        
    # 2. Configura a figura
    plt.figure(figsize=(16, 6))
    
    # 3. Plota a linha normal de acessos
    plt.plot(df_plot[coluna_data], df_plot[coluna_valor], color='#1f77b4', label=f'Acessos', alpha=0.7)
    
    # 4. Isola e plota os outliers como pontos vermelhos
    outliers = df_plot[df_plot['is_outlier'] == True]
    plt.scatter(outliers[coluna_data], outliers[coluna_valor], color='red', label='Outliers (IQR Sazonal)', zorder=5, s=60)
    
    # faixa de normalidade
    plt.fill_between(df_plot[coluna_data], df_plot['limite_inferior'], df_plot['limite_superior'], color='gray', alpha=0.15, label='Banda de Normalidade (IQR)')

    # 5. Estilização
    nome_bu = "Vaccines" if bu_alvo == 1 else "Laboratories" if bu_alvo == 2 else f"BU {bu_alvo}"
    plt.title(f'Detecção de Outliers Temporais\nUF: {uf_alvo} | Produto: {nome_bu}', fontsize=14, fontweight='bold')
    plt.xlabel('Data', fontsize=12)
    plt.ylabel('Volume de Acessos', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
