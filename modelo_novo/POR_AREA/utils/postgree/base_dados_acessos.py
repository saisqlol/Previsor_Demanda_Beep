
from sqlalchemy import text
from modelo_novo.conexao_banco import tabela
from datetime import datetime, timedelta

data_rodagem = datetime.now().date()

def acessos_area_bu():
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
    select data, uf, id_bu, hub, sum(acessos) acessos from base group by 1,2,3,4
""")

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

def prophet_resultados_previsoes():
    return text(f"""
select * from {tabela('alocacao', 'prophet_resultados_previsoes', 'controle')}
where left(data_rodagem,10)::date = '{data_rodagem}'""")

