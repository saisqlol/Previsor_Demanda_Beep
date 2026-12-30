"""
FA realizado em pandas x SQL original da view (views_fa_realizado.sql) rodada no DuckDB.

Caso feito à mão: 3 áreas x 2 rodagens x 3 horizontes, mais casos de borda (previsão de
D+0, horizonte > 60, alvo fora da janela, área sem acesso real e duas UFs).
"""
import re
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from modelo_novo.core.utils.functions.fa_realizado import calcular_fa_realizado, fa_geral, fa_por_horizonte
from modelo_novo.core.utils.postgree.querys_resultado_modelos import acessos_id_area_bu

RAIZ = Path(__file__).resolve().parents[1]
SQL_VIEW = (RAIZ / "core/utils/postgree/views_fa_realizado.sql").read_text()

# As duas consultas que o core/main.py fazia sobre a view até o switch.
SQL_FA_GERAL = """
    select sum(erro_abs) / nullif(sum(real), 0)                         as wape_geral,
           sum(greatest(-real, real - previsto)) / nullif(sum(real), 0) as wpe_geral,
           count(distinct data)                                         as dias
    from alocacao.view_fa_realizado_area
    where h between 1 and 60
      and data <  ?
      and data >= ?::date - 60
"""
SQL_FA_HORIZONTE = """
    select case when h between  1 and  7 then 'd+1 a d+7'
                when h between  8 and 14 then 'd+8 a d+14'
                when h between 15 and 30 then 'd+15 a d+30'
                when h between 31 and 60 then 'd+31 a d+60'
           end                                                          as faixa_horizonte,
           min(h)                                                       as h_min,
           max(h)                                                       as h_max,
           count(*)                                                     as pares,
           count(distinct data)                                         as datas_alvo,
           sum(erro_abs) / nullif(sum(real), 0)                         as wape,
           sum(greatest(-real, real - previsto)) / nullif(sum(real), 0) as wpe
    from alocacao.view_fa_realizado_area
    where data <  ?
      and data >= ?::date - 60
      and h between 1 and 60
    group by 1
    order by 2
"""

HOJE = date.today()


def _view_area_sql():
    """Só a primeira view do arquivo (as outras usam to_char, que o DuckDB não tem)."""
    blocos = re.split(r"(?im)^create or replace view", SQL_VIEW)
    return "create or replace view" + blocos[1].split("\n-- ----")[0]


def _montar_banco():
    con = duckdb.connect()
    for schema in ("alocacao", "last_mile", "dw"):
        con.execute(f"create schema {schema}")
    con.execute("create table dw.hubs (hub varchar, uf varchar)")
    con.execute("insert into dw.hubs values ('HUB-SP', 'SP'), ('HUB-RJ', 'RJ')")
    con.execute("create table last_mile.areas_de_atendimento (id_area varchar)")
    con.execute("insert into last_mile.areas_de_atendimento values ('10'), ('20'), ('30'), ('40')")
    con.execute("""create table alocacao.conversoes_app_events_full (
        data date, tipo_produto varchar, id_area integer, area varchar, hub varchar,
        evento varchar, clientes_distintos bigint)""")
    con.execute("""create table alocacao.previsao_calendarios_carregados_novo_modelo (
        data date, id_bu integer, id_area integer, acessos_previstos double, data_rodagem varchar)""")

    reais, previsoes = [], []
    rodagens = [HOJE - timedelta(days=20), HOJE - timedelta(days=10)]
    areas = [(10, "HUB-SP", "vaccines"), (20, "HUB-SP", "laboratories"), (30, "HUB-RJ", "laboratories")]
    rng = np.random.default_rng(7)
    for d in range(1, 70):
        dia = HOJE - timedelta(days=d)
        for id_area, hub, produto in areas:
            # dois eventos no mesmo dia/área para exercitar a soma
            for _ in range(2):
                reais.append((dia, produto, id_area, f"area-{id_area}", hub, "calendario_carregado",
                              int(rng.integers(0, 40))))
        reais.append((dia, "vaccines", 10, "area-10", "HUB-SP", "outro_evento", 999))   # filtrado
        reais.append((dia, "-", 10, "area-10", "HUB-SP", "calendario_carregado", 999))  # filtrado
    # área 40 sem hub (uf nula) e sem previsão
    reais.append((HOJE - timedelta(days=3), "vaccines", 40, "area-40", "SEM-HUB", "calendario_carregado", 5))

    for rodagem in rodagens:
        for id_area, _hub, produto in areas:
            id_bu = 1 if produto == "vaccines" else 2
            for h in (0, 1, 3, 7, 61):   # h=0 e h=61 ficam fora; h=7 da 2ª rodagem cai em data >= hoje
                previsoes.append((rodagem + timedelta(days=h), id_bu, id_area,
                                  float(rng.uniform(0, 50)), f"{rodagem} 05:00:00"))
    # rodagem antiga com alvo fora da janela [D-60, D-1]
    previsoes.append((HOJE - timedelta(days=65), 2, 20, 10.0, str(HOJE - timedelta(days=70))))

    con.executemany("insert into alocacao.conversoes_app_events_full values (?, ?, ?, ?, ?, ?, ?)", reais)
    con.executemany("insert into alocacao.previsao_calendarios_carregados_novo_modelo values (?, ?, ?, ?, ?)",
                    previsoes)
    con.execute(_view_area_sql())
    return con


@pytest.fixture(scope="module")
def banco_duckdb():
    con = _montar_banco()
    yield con
    con.close()


def _pandas(con):
    # reais: a mesma consulta que o main usa (legado/legado), rodada no DuckDB
    df_reais = con.execute(str(acessos_id_area_bu())).df()
    df_prev = con.execute("""
        select left(data_rodagem::text, 10)::date as rodagem, data::date as data, id_bu, id_area, acessos_previstos
        from alocacao.previsao_calendarios_carregados_novo_modelo""").df()
    return calcular_fa_realizado(df_prev, df_reais)


def test_grao_atomico_igual_a_view(banco_duckdb):
    esperado = banco_duckdb.execute(
        "select rodagem, data, h, uf, id_bu, id_area, previsto, real, erro_abs "
        "from alocacao.view_fa_realizado_area").df()
    obtido = _pandas(banco_duckdb)
    chaves = ["rodagem", "data", "id_area", "id_bu"]
    esperado = esperado.assign(rodagem=pd.to_datetime(esperado["rodagem"]), data=pd.to_datetime(esperado["data"])) \
                       .sort_values(chaves).reset_index(drop=True)
    obtido = obtido.sort_values(chaves).reset_index(drop=True)
    assert len(obtido) == len(esperado) > 0
    pd.testing.assert_frame_equal(obtido[chaves + ["uf"]], esperado[chaves + ["uf"]], check_dtype=False)
    for coluna in ("h", "previsto", "real", "erro_abs"):
        assert np.max(np.abs(obtido[coluna].astype(float) - esperado[coluna].astype(float))) < 1e-9


def test_fa_geral_igual_a_consulta_antiga(banco_duckdb):
    w, p, dias = banco_duckdb.execute(SQL_FA_GERAL, [HOJE, HOJE]).fetchone()
    fa = fa_geral(_pandas(banco_duckdb), HOJE)
    assert abs(fa["wape_geral"] - w) < 1e-9
    assert abs(fa["wpe_geral"] - p) < 1e-9
    assert fa["dias"] == dias


def test_fa_horizonte_igual_a_consulta_antiga(banco_duckdb):
    esperado = banco_duckdb.execute(SQL_FA_HORIZONTE, [HOJE, HOJE]).df()
    obtido = fa_por_horizonte(_pandas(banco_duckdb), HOJE)
    assert list(obtido["faixa_horizonte"]) == list(esperado["faixa_horizonte"])
    for coluna in ("h_min", "h_max", "pares", "datas_alvo"):
        assert list(obtido[coluna]) == [int(v) for v in esperado[coluna]]
    for coluna in ("wape", "wpe"):
        assert np.max(np.abs(obtido[coluna] - esperado[coluna].astype(float))) < 1e-9


def test_sem_dados_na_janela():
    vazio_prev = pd.DataFrame(columns=["rodagem", "data", "id_bu", "id_area", "acessos_previstos"])
    vazio_reais = pd.DataFrame(columns=["data", "uf", "id_area", "id_bu", "hub", "acessos"])
    df = calcular_fa_realizado(vazio_prev, vazio_reais)
    assert fa_geral(df, HOJE) == {"wape_geral": None, "wpe_geral": None, "dias": 0}
    horizonte = fa_por_horizonte(df, HOJE)
    assert horizonte.empty and "wape" in horizonte.columns


def test_real_zero_da_wape_nulo():
    prev = pd.DataFrame({"rodagem": [HOJE - timedelta(days=5)], "data": [HOJE - timedelta(days=2)],
                         "id_bu": [1], "id_area": [10], "acessos_previstos": [3.0]})
    reais = pd.DataFrame({"data": [HOJE - timedelta(days=2)], "uf": ["SP"], "id_area": [10], "id_bu": [1],
                          "hub": ["HUB-SP"], "acessos": [0]})
    df = calcular_fa_realizado(prev, reais)
    assert fa_geral(df, HOJE)["wape_geral"] is None
    assert np.isnan(fa_por_horizonte(df, HOJE)["wape"].iloc[0])
