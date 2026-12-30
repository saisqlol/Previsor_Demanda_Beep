import pandas as pd
import pytest
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.pool import StaticPool

from modelo_novo import conexao_banco as cb

URL_NOVO_OK = "postgresql://usuario_teste:SEGREDO@h-novo:5432/d-novo?sslmode=require"


# ─── Modo e nomes ─────────────────────────────────────────────────────────────
def test_padrao_sem_variaveis_e_legado_legado():
    assert cb.modo_leitura() == "legado"
    assert cb.modo_escrita() == "legado"
    assert cb.bancos_escrita() == ["legado"]
    assert cb.banco_controle() == "legado"
    assert cb.validar_configuracao() == ("legado", "legado")


@pytest.mark.parametrize("escrita, controle, destinos", [
    ("legado", "legado", ["legado"]),
    ("ambos", "legado", ["legado", "novo"]),
    ("novo", "novo", ["novo"]),
])
def test_banco_controle_e_destinos(monkeypatch, escrita, controle, destinos):
    monkeypatch.setenv("DB_ESCRITA", escrita)
    assert cb.banco_controle() == controle
    assert cb.banco("controle") == controle
    assert cb.banco("escrita") == controle
    assert cb.bancos_escrita() == destinos


def test_valores_aceitam_maiusculas_e_espacos(monkeypatch):
    monkeypatch.setenv("DB_ESCRITA", "  AMBOS ")
    assert cb.modo_escrita() == "ambos"


@pytest.mark.parametrize("variavel, valor", [
    ("DB_LEITURA", "ambos"),      # ambos só existe para escrita
    ("DB_LEITURA", "postgres"),
    ("DB_ESCRITA", "os_dois"),
    ("DB_ESCALA", "novo"),        # escala só legado nesta fase
])
def test_valor_invalido_levanta_value_error(monkeypatch, variavel, valor):
    monkeypatch.setenv(variavel, valor)
    with pytest.raises(ValueError):
        cb.validar_configuracao()


@pytest.mark.parametrize("variavel", ["DB_LEITURA", "DB_ESCRITA"])
def test_bigquery_reservado(monkeypatch, variavel):
    monkeypatch.setenv(variavel, "bigquery")
    with pytest.raises(NotImplementedError):
        cb.validar_configuracao()


def test_novo_sem_url_levanta_runtime_error(monkeypatch):
    monkeypatch.setenv("DB_ESCRITA", "ambos")
    with pytest.raises(RuntimeError, match="DB_NOVO_URL"):
        cb.validar_configuracao()


def test_novo_sem_sslmode_levanta_runtime_error(monkeypatch):
    monkeypatch.setenv("DB_LEITURA", "novo")
    monkeypatch.setenv(cb.ENV_URL_NOVO, "postgresql://u:SEGREDO@h:5432/d")
    with pytest.raises(RuntimeError, match="sslmode"):
        cb.validar_configuracao()
    monkeypatch.setenv(cb.ENV_URL_NOVO, "postgresql://u:SEGREDO@h:5432/d?sslmode=disable")
    with pytest.raises(RuntimeError, match="sslmode"):
        cb.validar_configuracao()


def test_legado_legado_nao_exige_url_do_novo():
    cb.validar_configuracao()   # não levanta


@pytest.mark.parametrize("schema, nome, legado, novo", [
    ("dw", "hubs", "dw.hubs", "alocacao.hubs"),
    ("dw", "areas", "dw.areas", "alocacao.areas"),
    ("last_mile", "areas_de_atendimento", "last_mile.areas_de_atendimento", "alocacao.areas_de_atendimento"),
    ("outro_schema", "tabela_exemplo", "outro_schema.tabela_exemplo",
     "alocacao.tabela_exemplo_renomeada"),
    ("alocacao", "conversoes_app_events_full", "alocacao.conversoes_app_events_full",
     "alocacao.conversoes_app_events_full"),
    ("alocacao", "previsao_calendarios_carregados_novo_modelo",
     "alocacao.previsao_calendarios_carregados_novo_modelo",
     "alocacao.previsao_calendarios_carregados_novo_modelo"),
])
def test_tabela_de_para(monkeypatch, schema, nome, legado, novo):
    assert cb.tabela(schema, nome, "leitura") == legado
    monkeypatch.setenv("DB_LEITURA", "novo")
    assert cb.tabela(schema, nome, "leitura") == novo


def test_tabela_de_controle_segue_db_escrita(monkeypatch):
    monkeypatch.setenv("DB_LEITURA", "novo")
    monkeypatch.setenv("DB_ESCRITA", "ambos")
    # em ambos a releitura vem do legado, mesmo com a leitura de origem no novo
    assert cb.tabela("dw", "hubs", "controle") == "dw.hubs"
    assert cb.tabela("dw", "hubs", "leitura") == "alocacao.hubs"


def test_uso_invalido():
    with pytest.raises(ValueError):
        cb.banco("qualquer")
    assert cb.banco("trava") == "legado"
    assert cb.banco("escala") == "legado"


# ─── Engine em cache por banco ────────────────────────────────────────────────
def test_engine_em_cache_por_banco(monkeypatch):
    criados = []
    monkeypatch.setattr(cb, "create_engine", lambda url: criados.append(url) or object())
    monkeypatch.setenv(cb.ENV_URL_NOVO, URL_NOVO_OK)

    e1 = cb.conexao("leitura")
    e2 = cb.conexao("controle")
    assert e1 is e2 and len(criados) == 1          # legado/legado: um engine só

    monkeypatch.setenv("DB_ESCRITA", "novo")
    e3 = cb.conexao("controle")
    assert e3 is not e1 and len(criados) == 2
    assert cb.conexao("controle") is e3 and len(criados) == 2


def test_url_legado_igual_a_de_antes_do_switch(monkeypatch):
    for nome, valor in {"db_type": "postgresql", "username": "u", "password": "p", "host": "h",
                        "port": "5432", "database_name": "d"}.items():
        monkeypatch.setenv(nome, valor)
    assert cb._url_legado() == "postgresql://u:p@h:5432/d"   # sem sslmode, como hoje


def test_nada_conecta_no_import():
    # importar o módulo e resolver nomes não cria engine
    cb.tabela("dw", "hubs", "leitura")
    cb.log_modo("teste")
    assert cb._ENGINES == {}


# ─── Log sem segredo ──────────────────────────────────────────────────────────
def test_log_modo_sem_usuario_e_sem_senha(monkeypatch, capsys):
    monkeypatch.setenv("DB_ESCRITA", "ambos")
    monkeypatch.setenv(cb.ENV_URL_NOVO, "postgresql://u:SEGREDO@h:5432/d?sslmode=require")
    monkeypatch.setenv("username", "usuario_legado")
    monkeypatch.setenv("password", "SENHA_LEGADO")
    monkeypatch.setenv("host", "host-legado")
    monkeypatch.setenv("database_name", "db-legado")
    cb.log_modo("teste")
    saida = capsys.readouterr().out
    assert "leitura=legado" in saida and "escrita=ambos" in saida
    assert "host=h, db=d" in saida and "host=host-legado" in saida
    for proibido in ("SEGREDO", "u:", "usuario_legado", "SENHA_LEGADO"):
        assert proibido not in saida


# ─── gravar() com SQLite em memória ───────────────────────────────────────────
def _engine_sqlite():
    engine = create_engine("sqlite://", poolclass=StaticPool,
                           connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _anexar_schema(dbapi_conn, _):
        dbapi_conn.execute("ATTACH DATABASE ':memory:' AS alocacao")

    return engine


@pytest.fixture
def bancos(monkeypatch):
    """Dois SQLite em memória no lugar do legado e do novo."""
    engines = {"legado": _engine_sqlite(), "novo": _engine_sqlite()}
    pedidos = []

    def engine_do_banco(nome):
        pedidos.append(nome)
        return engines[nome]

    monkeypatch.setattr(cb, "engine_do_banco", engine_do_banco)
    engines["pedidos"] = pedidos
    # registro de dono no novo: o projeto é dono de tabela_saida
    _criar(engines["novo"], cb.TABELA_DONOS, "tabela text, dono text")
    with engines["novo"].begin() as conn:
        conn.execute(text(f"insert into alocacao.{cb.TABELA_DONOS} values ('tabela_saida', :p)"), {"p": cb.PROJETO})
    return engines


def _df(n=3, data_rodagem="2026-12-16"):
    return pd.DataFrame({"data": [f"2026-12-{17 + i}" for i in range(n)],
                         "id_area": list(range(n)),
                         "acessos_previstos": [1.5] * n,
                         "data_rodagem": [data_rodagem] * n})


def _linhas(engine, nome="tabela_saida"):
    if not inspect(engine).has_table(nome, schema="alocacao"):
        return None
    with engine.connect() as conn:
        return conn.execute(text(f"select count(*) from alocacao.{nome}")).scalar()


def _criar(engine, nome="tabela_saida", colunas="data text, id_area integer, acessos_previstos real, data_rodagem text"):
    with engine.begin() as conn:
        conn.execute(text(f"create table alocacao.{nome} ({colunas})"))


def test_gravar_legado_append_normal_e_nao_toca_no_novo(bancos):
    cb.gravar(_df(), "tabela_saida", "2026-12-16")
    assert _linhas(bancos["legado"]) == 3
    assert "novo" not in bancos["pedidos"]


def test_gravar_legado_cria_tabela_como_hoje(bancos):
    assert _linhas(bancos["legado"]) is None
    cb.gravar(_df(), "tabela_saida", "2026-12-16")
    assert _linhas(bancos["legado"]) == 3


def test_gravar_mesma_data_rodagem_nao_grava_de_novo(bancos):
    cb.gravar(_df(), "tabela_saida", "2026-12-16")
    cb.gravar(_df(), "tabela_saida", "2026-12-16")
    assert _linhas(bancos["legado"]) == 3


def test_gravar_acrescenta_data_rodagem_se_faltar(bancos):
    df = _df().drop(columns="data_rodagem")
    cb.gravar(df, "tabela_saida", "2026-12-16")
    with bancos["legado"].connect() as conn:
        assert conn.execute(text("select distinct data_rodagem from alocacao.tabela_saida")).scalar() == "2026-12-16"


def test_dry_run_nao_grava(bancos, monkeypatch):
    monkeypatch.setenv("DRY_RUN", "1")
    monkeypatch.setenv("DB_ESCRITA", "ambos")
    _criar(bancos["novo"])
    cb.gravar(_df(), "tabela_saida", "2026-12-16")
    assert _linhas(bancos["legado"]) is None
    assert _linhas(bancos["novo"]) == 0
    assert cb.falhas_novo() == []


def test_erro_de_insert_propaga_no_legado(bancos):
    _criar(bancos["legado"], colunas="outra_coluna text, data_rodagem text")
    with pytest.raises(Exception):
        cb.gravar(_df(), "tabela_saida", "2026-12-16")


def test_ambos_grava_nos_dois_legado_primeiro(bancos, monkeypatch):
    monkeypatch.setenv("DB_ESCRITA", "ambos")
    _criar(bancos["novo"])
    cb.gravar(_df(), "tabela_saida", "2026-12-16")
    assert _linhas(bancos["legado"]) == 3
    assert _linhas(bancos["novo"]) == 3
    assert bancos["pedidos"][0] == "legado" and set(bancos["pedidos"]) == {"legado", "novo"}
    assert cb.falhas_novo() == []


def test_ambos_idempotencia_por_banco(bancos, monkeypatch):
    monkeypatch.setenv("DB_ESCRITA", "ambos")
    _criar(bancos["novo"])
    cb.gravar(_df(), "tabela_saida", "2026-12-16")
    # legado já tem; uma segunda rodada grava só onde falta
    with bancos["novo"].begin() as conn:
        conn.execute(text("delete from alocacao.tabela_saida"))
    cb.gravar(_df(), "tabela_saida", "2026-12-16")
    assert _linhas(bancos["legado"]) == 3
    assert _linhas(bancos["novo"]) == 3


def test_ambos_novo_sem_tabela_nao_cria_e_registra_falha(bancos, monkeypatch):
    monkeypatch.setenv("DB_ESCRITA", "ambos")
    cb.gravar(_df(), "tabela_saida", "2026-12-16")     # não levanta
    assert _linhas(bancos["legado"]) == 3
    assert _linhas(bancos["novo"]) is None              # sem DDL no novo
    assert cb.falhas_novo() == ["tabela_saida"]


def test_ambos_novo_com_coluna_faltando_registra_falha(bancos, monkeypatch):
    monkeypatch.setenv("DB_ESCRITA", "ambos")
    _criar(bancos["novo"], colunas="data text, data_rodagem text")
    cb.gravar(_df(), "tabela_saida", "2026-12-16")
    assert _linhas(bancos["legado"]) == 3
    assert _linhas(bancos["novo"]) == 0
    assert cb.falhas_novo() == ["tabela_saida"]


def test_ambos_falha_no_legado_levanta_e_nao_grava_no_novo(bancos, monkeypatch):
    monkeypatch.setenv("DB_ESCRITA", "ambos")
    _criar(bancos["legado"], colunas="outra_coluna text, data_rodagem text")
    _criar(bancos["novo"])
    with pytest.raises(Exception):
        cb.gravar(_df(), "tabela_saida", "2026-12-16")
    assert _linhas(bancos["novo"]) == 0
    assert "novo" not in bancos["pedidos"]


def test_so_novo_falha_levanta(bancos, monkeypatch):
    monkeypatch.setenv("DB_ESCRITA", "novo")
    with pytest.raises(RuntimeError, match="não existe no banco novo"):
        cb.gravar(_df(), "tabela_saida", "2026-12-16")
    assert "legado" not in bancos["pedidos"]


def test_so_novo_grava_so_no_novo(bancos, monkeypatch):
    monkeypatch.setenv("DB_ESCRITA", "novo")
    _criar(bancos["novo"])
    cb.gravar(_df(), "tabela_saida", "2026-12-16")
    assert _linhas(bancos["novo"]) == 3
    assert _linhas(bancos["legado"]) is None


@pytest.mark.parametrize("escrita", ["ambos", "novo"])
@pytest.mark.parametrize("nome", sorted(cb.EXCECOES_SO_LEGADO))
def test_lista_de_excecoes_forca_legado(bancos, monkeypatch, escrita, nome):
    monkeypatch.setenv("DB_ESCRITA", escrita)
    cb.gravar(_df(), nome, "2026-12-16")
    assert _linhas(bancos["legado"], nome) == 3
    assert "novo" not in bancos["pedidos"]


def test_excecoes_contem_as_obrigatorias():
    obrigatorias = {"log_compartilhado_exemplo", "trava_execucao_exemplo"}
    assert obrigatorias <= cb.EXCECOES_SO_LEGADO


def test_nenhuma_saida_do_projeto_esta_nas_excecoes():
    from modelo_novo.tests.tabelas_projeto import TABELAS_GRAVADAS
    assert not (set(TABELAS_GRAVADAS) & cb.EXCECOES_SO_LEGADO)


def test_encerrar_script_sai_com_codigo_proprio_se_novo_falhou(bancos, monkeypatch):
    monkeypatch.setenv("DB_ESCRITA", "ambos")
    cb.gravar(_df(), "tabela_saida", "2026-12-16")
    with pytest.raises(SystemExit) as saida:
        cb.encerrar_script("TESTE")
    assert saida.value.code == cb.CODIGO_SAIDA_FALHA_SO_NOVO


def test_encerrar_script_sem_falha_nao_sai():
    cb.encerrar_script("TESTE")    # não levanta SystemExit


def test_wrappers_subir_df_para_banco_sao_identicos():
    import hashlib
    from pathlib import Path
    raiz = Path(cb.__file__).parent
    arquivos = [raiz / "core/utils/postgree/query_subida_modelo.py"] + \
        [raiz / m / "utils/postgree/subir_dados_banco.py"
         for m in ("SARIMAX", "Decomposicao", "PROPHET", "POR_AREA", "Modelo_Combinatorio")]
    assert len({hashlib.md5(a.read_bytes()).hexdigest() for a in arquivos}) == 1


# ─── Registro de dono, rodagem com hora e reconciliação ───────────────────────
def test_ambos_tabela_de_outro_dono_nao_grava_no_novo(bancos, monkeypatch):
    monkeypatch.setenv("DB_ESCRITA", "ambos")
    _criar(bancos["novo"], "tabela_carga")
    cb.gravar(_df(), "tabela_carga", "2026-12-16")         # não registrada -> dono 'carga'
    assert _linhas(bancos["legado"], "tabela_carga") == 3
    assert _linhas(bancos["novo"], "tabela_carga") == 0
    assert cb.falhas_novo() == ["tabela_carga"]


def test_ambos_sem_registro_de_dono_nao_grava_no_novo(bancos, monkeypatch):
    monkeypatch.setenv("DB_ESCRITA", "ambos")
    with bancos["novo"].begin() as conn:
        conn.execute(text(f"drop table alocacao.{cb.TABELA_DONOS}"))
    _criar(bancos["novo"])
    cb.gravar(_df(), "tabela_saida", "2026-12-16")
    assert _linhas(bancos["legado"]) == 3 and _linhas(bancos["novo"]) == 0
    assert cb.falhas_novo() == ["tabela_saida"]


def test_rodagem_com_hora_nao_duplica_no_mesmo_dia(bancos):
    cb.gravar(_df(data_rodagem="2026-12-16 08:01:02"), "tabela_saida", "2026-12-16")
    cb.gravar(_df(data_rodagem="2026-12-16 15:30:00"), "tabela_saida", "2026-12-16")
    assert _linhas(bancos["legado"]) == 3
    cb.gravar(_df(data_rodagem="2026-12-17 08:01:02"), "tabela_saida", "2026-12-17")
    assert _linhas(bancos["legado"]) == 6


def _gravar_direto(engine, df, nome="tabela_saida"):
    df.to_sql(nome, engine, schema="alocacao", if_exists="append", index=False)


def test_reconciliacao_copia_so_rodagens_que_faltam(bancos, monkeypatch):
    monkeypatch.setenv("DB_ESCRITA", "ambos")
    _criar(bancos["novo"])
    for dia in ("2026-12-14", "2026-12-15", "2026-12-16"):
        _gravar_direto(bancos["legado"], _df(data_rodagem=dia))
    _gravar_direto(bancos["novo"], _df(data_rodagem="2026-12-15"))      # já está no novo
    copiadas = cb.reconciliar_novo(["tabela_saida"], "2026-12-16", 7)
    assert copiadas == [("tabela_saida", "2026-12-14", 3), ("tabela_saida", "2026-12-16", 3)]
    assert _linhas(bancos["novo"]) == 9
    assert cb.reconciliar_novo(["tabela_saida"], "2026-12-16", 7) == []   # idempotente
    assert cb.falhas_novo() == []


def test_reconciliacao_respeita_janela(bancos, monkeypatch):
    monkeypatch.setenv("DB_ESCRITA", "ambos")
    _criar(bancos["novo"])
    _gravar_direto(bancos["legado"], _df(data_rodagem="2026-12-01"))
    assert cb.reconciliar_novo(["tabela_saida"], "2026-12-16", 7) == []


def test_reconciliacao_rodagem_com_hora(bancos, monkeypatch):
    monkeypatch.setenv("DB_ESCRITA", "ambos")
    _criar(bancos["novo"])
    _gravar_direto(bancos["legado"], _df(data_rodagem="2026-12-15 08:01:02"))
    copiadas = cb.reconciliar_novo(["tabela_saida"], "2026-12-16", 7, tabelas_com_hora={"tabela_saida"})
    assert copiadas == [("tabela_saida", "2026-12-15", 3)]


@pytest.mark.parametrize("escrita", ["legado", "novo"])
def test_reconciliacao_so_em_ambos(bancos, monkeypatch, escrita):
    monkeypatch.setenv("DB_ESCRITA", escrita)
    assert cb.reconciliar_novo(["tabela_saida"], "2026-12-16", 7) == []
    assert bancos["pedidos"] == []


def test_reconciliacao_dry_run_nao_copia(bancos, monkeypatch):
    monkeypatch.setenv("DB_ESCRITA", "ambos")
    monkeypatch.setenv("DRY_RUN", "1")
    _criar(bancos["novo"])
    _gravar_direto(bancos["legado"], _df(data_rodagem="2026-12-16"))
    assert cb.reconciliar_novo(["tabela_saida"], "2026-12-16", 7) == []
    assert _linhas(bancos["novo"]) == 0


def test_reconciliacao_falha_vira_falha_do_novo_e_segue(bancos, monkeypatch):
    monkeypatch.setenv("DB_ESCRITA", "ambos")
    _criar(bancos["novo"], colunas="data text, data_rodagem text")       # faltam colunas no novo
    _gravar_direto(bancos["legado"], _df(data_rodagem="2026-12-16"))
    _gravar_direto(bancos["legado"], _df(data_rodagem="2026-12-16"), "tabela_carga")
    assert cb.reconciliar_novo(["tabela_saida", "tabela_carga"], "2026-12-16", 7) == []
    assert cb.falhas_novo() == ["tabela_saida (reconciliação)", "tabela_carga (reconciliação)"]
    assert _linhas(bancos["legado"]) == 3                                # legado intocado


def test_reconciliacao_ignora_excecoes(bancos, monkeypatch):
    monkeypatch.setenv("DB_ESCRITA", "ambos")
    assert cb.reconciliar_novo(["log_compartilhado_exemplo"], "2026-12-16", 7) == []
    assert cb.falhas_novo() == []
