
from sqlalchemy import text
from modelo_novo.conexao_banco import tabela

# Releituras das tabelas que o próprio projeto grava: banco de controle
# (legado em DB_ESCRITA=legado|ambos, novo em DB_ESCRITA=novo).
# Dados de origem (acessos reais): banco de leitura (DB_LEITURA).

def metricas_sarimax(data_rodagem):
    return text(f"""
select * from {tabela('alocacao', 'sarimax_resultados_metricas', 'controle')}
where left(data_rodagem,10)::date = '{data_rodagem}'
""")

def calendarios_previstos_sarimax(data_rodagem):
    return text(f"""
select * from {tabela('alocacao', 'sarimax_previsoes_calendario', 'controle')} 
where left(data_rodagem,10)::date = '{data_rodagem}'
""")

def metricas_prophet(data_rodagem):
    return text(f"""
SELECT * FROM {tabela('alocacao', 'prophet_resultados_metricas', 'controle')}
where left(data_rodagem,10)::date = '{data_rodagem}'
""")

def calendarios_previstos_prophet(data_rodagem):
    return text(f"""
SELECT * FROM {tabela('alocacao', 'prophet_previsoes_calendario', 'controle')}
where left(data_rodagem,10)::date = '{data_rodagem}'
""")

def metricas_decomposicao(data_rodagem):
    return text(f"""
select * from {tabela('alocacao', 'decomposicao_resultados_metricas', 'controle')}
where left(data_rodagem,10)::date = '{data_rodagem}'
""")

def calendarios_previstos_decomposicao(data_rodagem):
    return text(f"""
SELECT * FROM {tabela('alocacao', 'decomposicao_previsoes_calendario', 'controle')}
where left(data_rodagem,10)::date = '{data_rodagem}'
""")

def proporcao_area_ufs_bu(data_rodagem):
    return text(f"""select * from {tabela('alocacao', 'proporcao_area_uf_bu', 'controle')} where data_rodagem = '{data_rodagem}'""") 

def metricas_combinado(data_rodagem):
    return text(f"""select * from {tabela('alocacao', 'combinado_resultados_metricas', 'controle')} where data_rodagem = '{data_rodagem}'""")

def calendarios_previstos_combinado(data_rodagem):
    return text(f"""select * from {tabela('alocacao', 'combinado_previsoes_calendario', 'controle')} where data_rodagem = '{data_rodagem}'""")

# Resultados de previsão por modelo (teste)

def resultado_previsao_sarimax(data_rodagem):
    return text(f"""select * from {tabela('alocacao', 'sarimax_resultados_previsoes', 'controle')} where data_rodagem = '{data_rodagem}'""")

def resultado_previsao_prophet(data_rodagem):
    return text(f"""select * from {tabela('alocacao', 'prophet_resultados_previsoes', 'controle')} where data_rodagem = '{data_rodagem}'""")

def resultado_previsao_decomposicao(data_rodagem):
    return text(f"""select * from {tabela('alocacao', 'decomposicao_resultados_previsoes', 'controle')} where data_rodagem = '{data_rodagem}'""")

def resultado_previsao_combinado(data_rodagem):
    return text(f"""select * from {tabela('alocacao', 'combinado_resultados_previsoes', 'controle')} where data_rodagem = '{data_rodagem}'""")

# Dados acessos reais do banco

def acessos_id_area_bu():
    return text(f"""
with base as (
SELECT
    caef.data,
    CASE WHEN tipo_produto = 'vaccines' THEN 1
        WHEN tipo_produto = 'laboratories' THEN 2
    ELSE 0 END AS id_bu,
    caef.id_area,
    caef.area,
    caef.hub,
    h.uf,
    clientes_distintos AS acessos
FROM {tabela('alocacao', 'conversoes_app_events_full', 'leitura')} caef
LEFT JOIN {tabela('last_mile', 'areas_de_atendimento', 'leitura')} ada ON caef.id_area::text = ada.id_area
LEFT JOIN {tabela('dw', 'hubs', 'leitura')} h ON caef.hub = h.hub
WHERE 1=1
    AND caef.tipo_produto <> '-'
    AND caef.id_area IS NOT NULL
    AND ada.id_area IS NOT NULL
    AND evento = 'calendario_carregado'
    AND data BETWEEN '2024-01-01' AND CURRENT_DATE - INTERVAL '1 day'
    )
    select
        data,
        uf,
        id_area,
        id_bu,
        hub,
        sum(acessos) as acessos
    from base
    group by 1,2,3,4,5
""")