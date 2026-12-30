"""As 20 tabelas que o projeto grava (inventário A.2 do arquivo detalhado do switch)."""
TABELAS_GRAVADAS = [
    "sarimax_resultados_metricas", "sarimax_resultados_previsoes", "sarimax_previsoes_calendario",
    "decomposicao_resultados_metricas", "decomposicao_resultados_previsoes", "decomposicao_previsoes_calendario",
    "prophet_resultados_metricas", "prophet_resultados_previsoes", "prophet_previsoes_calendario",
    "proporcao_area_uf_bu",
    "combinado_resultados_metricas", "combinado_resultados_previsoes", "combinado_previsoes_calendario",
    "previsao_calendarios_carregados_novo_modelo",
    "comparacao_resultados_previsao_calendarios", "comparacao_resultados_previsao_calendarios_uf_bu",
    "comparacao_resultados_previsao_calendarios_dia_semana", "comparacao_resultados_previsao_calendarios_feriado",
    "wape_wpe_geral", "fa_realizado_horizonte",
]
assert len(TABELAS_GRAVADAS) == 20
