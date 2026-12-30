"""
Analisadores Estatísticos para Séries Temporais
================================================
Pacote de utilitários para análise exploratória e diagnósticos
de séries temporais, usado no contexto de previsão de
calendários carregados (acessos).

Cada módulo é independente e focado em um aspecto da análise.
"""

from .estacionariedade import testar_dickey_fuller, testar_kpss, testar_estacionaridade_completo
from .homocedasticidade import testar_breusch_pagan, testar_goldfeld_quandt, testar_homocedasticidade_completo
from .autocorrelacao import calcular_acf, calcular_pacf, testar_ljung_box, analisar_autocorrelacao_completo
from .decomposicao_sazonal import decompor_serie_additive, decompor_serie_multiplicative, decompor_serie_automatico
from .normalidade_residuos import qq_plot, testar_shapiro_wilk, testar_jarque_bera, analisar_normalidade_completo
from .metricas_avaliacao import calcular_mae, calcular_rmse, calcular_r2, calcular_mape, calcular_wape, calcular_metricas_completo, calcular_metricas_por_grupo, calcular_metricas_agregadas_por_serie
from .graficos import plotar_serie_temporal, plotar_decomposicao, plotar_acf_pacf, plotar_qq_residuos, plotar_previsao_vs_real, plotar_comparacao_modelos, plotar_outliers_por_uf_bu
from .tools_de_outliers import detectar_outliers_iqr_sazonal_por_serie,tratar_outliers_serie
__all__ = [
    "testar_dickey_fuller", "testar_kpss", "testar_estacionaridade_completo",
    "testar_breusch_pagan", "testar_goldfeld_quandt", "testar_homocedasticidade_completo",
    "calcular_acf", "calcular_pacf", "testar_ljung_box", "analisar_autocorrelacao_completo",
    "decompor_serie_additive", "decompor_serie_multiplicative", "decompor_serie_automatico",
    "qq_plot", "testar_shapiro_wilk", "testar_jarque_bera", "analisar_normalidade_completo",
    "calcular_mae", "calcular_rmse", "calcular_r2", "calcular_mape", "calcular_wape", "calcular_metricas_completo", "calcular_metricas_por_grupo", "calcular_metricas_agregadas_por_serie",
    "plotar_serie_temporal", "plotar_decomposicao", "plotar_acf_pacf", "plotar_qq_residuos", "plotar_previsao_vs_real", "plotar_comparacao_modelos","plotar_outliers_por_uf_bu",
    "detectar_outliers_iqr_sazonal_por_serie", "tratar_outliers_serie"
]



