
from sqlalchemy import text
from modelo_novo.conexao_banco import tabela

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

def consulta_tabelas(nome_tabela):
    return text(f"""
SELECT * FROM {tabela('alocacao', nome_tabela, 'controle')}
""")


def previsao_calendarios_lgbm():
    return text(f"""select * from {tabela('alocacao', 'previsao_calendarios_carregados', 'leitura')} pcc
where data_hora::date = current_date - interval '61 day'""")

def previsao_futuro_lgbm():
    return text(f"""select * from {tabela('alocacao', 'previsao_calendarios_carregados', 'leitura')} pcc
where data_hora::date = current_date """)


def areas():
    return text(f"""SELECT id_area, nome_area, id_bu, areas.id_hub, h.hub, h.uf
             FROM {tabela('dw', 'areas', 'leitura')} areas
             LEFT JOIN {tabela('dw', 'hubs', 'leitura')} h ON areas.id_hub = h.id_hub
             WHERE areas.ativo IS TRUE""")
