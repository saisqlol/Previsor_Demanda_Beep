import re
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from modelo_novo import conexao_banco as cb
from modelo_novo.core import main
from modelo_novo.core.executar_modelos import FalhaModelo
from modelo_novo.tests.tabelas_projeto import TABELAS_GRAVADAS

RAIZ = Path(cb.__file__).parent


@pytest.fixture
def cliente():
    return TestClient(main.app)


@pytest.fixture
def engines_falsos(monkeypatch):
    """Um objeto por banco no lugar do engine; registra quem pediu o quê."""
    falsos = {"legado": object(), "novo": object()}
    monkeypatch.setattr(cb, "engine_do_banco", lambda nome: falsos[nome])
    return falsos


def test_falha_de_modelo_responde_500(cliente, monkeypatch):
    def explode():
        raise FalhaModelo("SARIMAX/model_config/model_v1.py falhou com código 1")
    monkeypatch.setattr(main, "executar_modelos", explode)
    resposta = cliente.post("/executar-previsao")
    assert resposta.status_code == 500
    assert "SARIMAX" in resposta.json()["detail"]


def test_log_de_inicio_sem_segredo(cliente, monkeypatch, capsys):
    monkeypatch.setenv("username", "usuario_legado")
    monkeypatch.setenv("password", "SENHA_LEGADO")
    monkeypatch.setenv("host", "host-legado")
    monkeypatch.setattr(main, "executar_modelos", lambda: (_ for _ in ()).throw(FalhaModelo("parar aqui")))
    cliente.post("/executar-previsao")
    saida = capsys.readouterr().out
    primeira = [linha for linha in saida.splitlines() if linha.strip()][0]
    assert primeira.startswith("[banco] executar-previsao")
    assert "leitura=legado" in primeira and "escrita=legado" in primeira
    assert "usuario_legado" not in saida and "SENHA_LEGADO" not in saida


def test_configuracao_invalida_para_antes_dos_modelos(cliente, monkeypatch):
    chamado = []
    monkeypatch.setenv("DB_ESCRITA", "os_dois")
    monkeypatch.setattr(main, "executar_modelos", lambda: chamado.append(1))
    resposta = cliente.post("/executar-previsao")
    assert resposta.status_code == 500 and "DB_ESCRITA" in resposta.json()["detail"]
    assert chamado == []


def test_ambos_sem_url_do_novo_para_antes_dos_modelos(cliente, monkeypatch):
    chamado = []
    monkeypatch.setenv("DB_ESCRITA", "ambos")
    monkeypatch.setattr(main, "executar_modelos", lambda: chamado.append(1))
    resposta = cliente.post("/executar-previsao")
    assert resposta.status_code == 500 and "DB_NOVO_URL" in resposta.json()["detail"]
    assert chamado == []


@pytest.mark.parametrize("escrita, banco_releitura", [("legado", "legado"), ("ambos", "legado"), ("novo", "novo")])
def test_releituras_usam_banco_de_controle(monkeypatch, engines_falsos, escrita, banco_releitura):
    """Com DB_LEITURA=legado, nenhuma tabela da A.2 é consultada pelo engine de leitura
    quando DB_ESCRITA=novo; em legado/ambos a releitura fica no legado."""
    monkeypatch.setenv("DB_LEITURA", "legado")
    monkeypatch.setenv("DB_ESCRITA", escrita)
    consultas = []
    monkeypatch.setattr(main.pd, "read_sql_query",
                        lambda sql, engine, **_: consultas.append((str(sql), engine)) or pd.DataFrame())
    main.ler_resultados_modelos(pd.Timestamp("2026-12-16").date())
    main.ler_previsoes_publicadas(pd.Timestamp("2026-12-16").date())
    assert len(consultas) == 14
    for sql, engine in consultas:
        assert any(t in sql for t in TABELAS_GRAVADAS), sql
        assert engine is engines_falsos[banco_releitura], sql


def test_acessos_reais_usam_banco_de_leitura(monkeypatch):
    from modelo_novo.core.utils.postgree.querys_resultado_modelos import acessos_id_area_bu
    sql = str(acessos_id_area_bu())
    assert "FROM alocacao.conversoes_app_events_full caef" in sql
    assert "LEFT JOIN last_mile.areas_de_atendimento ada" in sql and "LEFT JOIN dw.hubs h" in sql
    monkeypatch.setenv("DB_LEITURA", "novo")
    sql = str(acessos_id_area_bu())
    assert "alocacao.areas_de_atendimento" in sql and "alocacao.hubs" in sql and "dw." not in sql


def test_scripts_de_modelo_releem_pelo_engine_de_controle():
    """Revisão estática: nos 5 scripts, toda leitura de tabela gravada pelo projeto usa
    engine_controle, e toda leitura de origem usa engine_leitura."""
    scripts = ["SARIMAX/model_config/model_v1.py", "Decomposicao/model_config/decomposicao_v2.py",
               "PROPHET/model_config/model_v2.py", "POR_AREA/model_config/model_v1.py",
               "Modelo_Combinatorio/model_config/model_v1.py"]
    for script in scripts:
        codigo = (RAIZ / script).read_text()
        assert "create_engine(" not in codigo, script
        assert 'log_modo("' in codigo and "encerrar_script(" in codigo, script
        for linha in re.findall(r".*pd\.read_sql\(.*", codigo):
            if "consulta_tabelas(" in linha or "prophet_resultados_previsoes(" in linha:
                assert "engine_controle" in linha, (script, linha)
            else:
                assert "engine_leitura" in linha, (script, linha)



def test_tabelas_saida_do_main_batem_com_o_inventario():
    assert sorted(main.TABELAS_SAIDA) == sorted(TABELAS_GRAVADAS)
    assert main.TABELAS_RODAGEM_COM_HORA <= set(main.TABELAS_SAIDA)
