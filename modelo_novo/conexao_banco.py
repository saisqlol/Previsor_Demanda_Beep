"""
Switch de banco de leitura e escrita do modelo de previsão de calendários.

Ponto ÚNICO de conexão do projeto: nenhum outro arquivo de produção chama
``create_engine`` nem monta nome de tabela com schema fixo.

Configuração (variáveis de ambiente)
-----------------------------------------------------------------------------------

``DB_LEITURA``  -> de onde vêm os dados de ORIGEM (conversoes_app_events_full, hubs, areas...)
    legado   (padrão) Postgres de origem, o de sempre
    novo     Postgres novo (schema único ``alocacao``)
    bigquery reservado -> NotImplementedError

``DB_ESCRITA``  -> onde as 20 tabelas de SAÍDA são gravadas
    legado   (padrão) só no legado
    ambos    grava no legado e DEPOIS no novo; as releituras vêm do legado
    novo     só no novo; as releituras vêm do novo
    bigquery reservado -> NotImplementedError

``DB_ESCALA``   -> só ``legado`` nesta fase (qualquer outro valor -> ValueError)

``DB_NOVO_URL`` -> URL SQLAlchemy do banco novo, com ``sslmode=require``.
    Vem do Secret Manager (``--set-secrets``). Só é exigida se algum lado for ``novo``/``ambos``.

Legado: as mesmas variáveis de sempre (db_type, username, password, host, port, database_name).

Sem nenhuma variável definida, o comportamento é exatamente o de antes do switch (legado/legado).

Regras
------
* Tabela que o projeto grava e relê é lida em ``banco_controle()``:
  ``novo`` se DB_ESCRITA=novo, senão ``legado`` (em ``ambos`` a verdade continua no legado).
* No banco novo nunca se cria tabela (sem DDL): se ela não existir, é erro.
* Em ``ambos``, se o novo falhar depois que o legado gravou, a rodada segue no legado e
  termina com erro no fim (ver ``encerrar_script`` / ``falhas_novo``).
* Nada conecta no import: o engine só é criado na primeira consulta.
* Nenhum log mostra usuário ou senha.
"""

import os
import sys
from datetime import date, timedelta

import pandas as pd
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url

# ─── Valores aceitos ──────────────────────────────────────────────────────────
LEGADO = "legado"
NOVO = "novo"
AMBOS = "ambos"
BIGQUERY = "bigquery"

VALORES_LEITURA = (LEGADO, NOVO, BIGQUERY)
VALORES_ESCRITA = (LEGADO, NOVO, AMBOS, BIGQUERY)
VALORES_ESCALA = (LEGADO,)

PADRAO_LEITURA = LEGADO
PADRAO_ESCRITA = LEGADO

ENV_URL_NOVO = "DB_NOVO_URL"
SCHEMA_SAIDA = "alocacao"          # tudo o que o projeto grava fica em alocacao.* nos dois bancos
SCHEMA_NOVO = "alocacao"           # no novo não existe prefixo de schema
SSLMODES_ACEITOS = ("require", "verify-ca", "verify-full")

# Registro de dono no banco novo: a carga recorrente não toca nas tabelas
# com dono<>'carga', e o modelo só grava no novo nas tabelas em que ele é o dono.
PROJETO = "previsor-demanda"
TABELA_DONOS = "_dono_escrita"

# Código de saída de um subprocesso de modelo que gravou tudo no legado mas falhou no novo.
CODIGO_SAIDA_FALHA_SO_NOVO = 3

# De-para de leitura legado -> novo. Todo o resto vira alocacao.<mesmo nome>.
_DE_PARA_NOVO = {
    ("outro_schema", "tabela_exemplo"): "tabela_exemplo_renomeada",
}

# Tabelas que ficam SEMPRE no legado, mesmo com DB_ESCRITA=ambos ou novo (por exemplo, as
# que têm vários escritores ou servem de trava). Nenhuma delas é gravada por este projeto;
# a lista existe para impedir que alguém passe a gravá-las no banco novo por engano.
EXCECOES_SO_LEGADO = frozenset({
    "log_compartilhado_exemplo",
    "trava_execucao_exemplo",
})

_ENGINES = {}          # cache por BANCO (não por uso): legado/legado usa um engine só
_FALHAS_NOVO = []      # tabelas que gravaram no legado e falharam no novo nesta execução
_DONOS = None          # cache do registro alocacao._dono_escrita (lido uma vez por processo)


# ─── Modo ─────────────────────────────────────────────────────────────────────
def _ler_variavel(nome, validos, padrao):
    valor = (os.getenv(nome) or "").strip().lower() or padrao
    if valor not in validos:
        raise ValueError(f"{nome}={valor!r} inválido. Valores aceitos: {', '.join(validos)}.")
    if valor == BIGQUERY:
        raise NotImplementedError(f"{nome}=bigquery é reservado e ainda não foi implementado.")
    return valor


def modo_leitura():
    return _ler_variavel("DB_LEITURA", VALORES_LEITURA, PADRAO_LEITURA)


def modo_escrita():
    return _ler_variavel("DB_ESCRITA", VALORES_ESCRITA, PADRAO_ESCRITA)


def modo_escala():
    return _ler_variavel("DB_ESCALA", VALORES_ESCALA, LEGADO)


def bancos_escrita():
    """Bancos em que a gravação acontece, na ordem: legado sempre antes do novo."""
    modo = modo_escrita()
    return [LEGADO, NOVO] if modo == AMBOS else [modo]


def banco_controle():
    """Banco das tabelas que o projeto grava e relê."""
    return NOVO if modo_escrita() == NOVO else LEGADO


def banco(uso):
    """uso ∈ {leitura, controle, escrita, escala, trava}. 'escrita' é sinônimo de 'controle'
    para LER uma tabela que o projeto grava (a gravação em si é sempre por ``gravar``)."""
    if uso == "leitura":
        return modo_leitura()
    if uso in ("controle", "escrita"):
        return banco_controle()
    if uso == "escala":
        return modo_escala()
    if uso == "trava":
        return LEGADO
    raise ValueError(f"uso={uso!r} inválido. Use leitura, controle, escrita, escala ou trava.")


def validar_configuracao():
    """Valida as variáveis sem conectar. Levanta erro claro antes de a rodada começar."""
    leitura, escrita = modo_leitura(), modo_escrita()
    modo_escala()
    if NOVO in (leitura, escrita) or escrita == AMBOS:
        _url_novo()
    return leitura, escrita


# ─── Conexão ──────────────────────────────────────────────────────────────────
def _url_legado():
    # Mesma montagem de antes do switch, sem sslmode, para não mudar nada no legado.
    return (f'{os.getenv("db_type")}://{os.getenv("username")}:{os.getenv("password")}'
            f'@{os.getenv("host")}:{os.getenv("port")}/{os.getenv("database_name")}')


def _url_novo():
    url = (os.getenv(ENV_URL_NOVO) or "").strip()
    if not url:
        raise RuntimeError(f"{ENV_URL_NOVO} não definida: obrigatória quando DB_LEITURA ou "
                           f"DB_ESCRITA usam o banco novo.")
    try:
        sslmode = make_url(url).query.get("sslmode")
    except Exception as erro:
        raise RuntimeError(f"{ENV_URL_NOVO} não é uma URL SQLAlchemy válida.") from erro
    if isinstance(sslmode, tuple):
        sslmode = sslmode[-1]
    if sslmode not in SSLMODES_ACEITOS:
        raise RuntimeError(f"{ENV_URL_NOVO} precisa de sslmode=require (o banco novo exige SSL).")
    return url


def engine_do_banco(nome_banco):
    if nome_banco == BIGQUERY:
        raise NotImplementedError("bigquery é reservado e ainda não foi implementado.")
    if nome_banco not in (LEGADO, NOVO):
        raise ValueError(f"banco={nome_banco!r} inválido.")
    if nome_banco not in _ENGINES:
        url = _url_legado() if nome_banco == LEGADO else _url_novo()
        _ENGINES[nome_banco] = create_engine(url)
    return _ENGINES[nome_banco]


def conexao(uso):
    """Engine do banco que atende ao uso (ver ``banco``). Conecta só quando usado."""
    return engine_do_banco(banco(uso))


# ─── Nomes de tabela ──────────────────────────────────────────────────────────
def tabela_no_banco(schema, nome, nome_banco):
    if nome_banco == LEGADO:
        return f"{schema}.{nome}"
    if nome_banco == NOVO:
        return f"{SCHEMA_NOVO}.{_DE_PARA_NOVO.get((schema, nome), nome)}"
    raise NotImplementedError(f"banco={nome_banco!r} sem suporte a nomes de tabela.")


def tabela(schema, nome, uso):
    """('dw','hubs','leitura') -> 'dw.hubs' no legado | 'alocacao.hubs' no novo."""
    return tabela_no_banco(schema, nome, banco(uso))


# ─── Log ──────────────────────────────────────────────────────────────────────
def _descrever(nome_banco):
    """host e database do banco, NUNCA usuário ou senha."""
    try:
        if nome_banco == LEGADO:
            return f"host={os.getenv('host')}, db={os.getenv('database_name')}"
        url = make_url(_url_novo())
        return f"host={url.host}, db={url.database}"
    except Exception:
        return "sem URL configurada"


def log_modo(contexto):
    leitura, escrita = modo_leitura(), modo_escrita()
    destinos = "; ".join(f"{b}: {_descrever(b)}" for b in bancos_escrita())
    print(f"[banco] {contexto} leitura={leitura}({_descrever(leitura)}) "
          f"escrita={escrita}({destinos}) controle={banco_controle()}"
          f"{' DRY_RUN' if _dry_run() else ''}", flush=True)


# ─── Gravação ─────────────────────────────────────────────────────────────────
def _dry_run():
    return (os.getenv("DRY_RUN") or "").strip().lower() in ("1", "true", "sim", "yes")


def _rodagem_com_hora(df_upload):
    """True se a data_rodagem do DataFrame é texto com hora (ex.: '2026-12-16 08:01:02')."""
    valores = df_upload["data_rodagem"].dropna()
    return bool(len(valores)) and valores.map(lambda v: isinstance(v, str) and len(v) > 10).any()


def _ja_gravado(engine, nome_tabela, data_rodagem, com_hora=False):
    """A rodagem do dia já está na tabela? Com hora, compara só o dia (LIKE 'AAAA-MM-DD%'),
    senão a segunda rodada do mesmo dia escaparia da checagem e duplicaria."""
    with engine.connect() as conn:
        if com_hora:
            query = text(f"SELECT 1 FROM {SCHEMA_SAIDA}.{nome_tabela} "
                         f"WHERE CAST(data_rodagem AS TEXT) LIKE :prefixo LIMIT 1")
            return conn.execute(query, {"prefixo": f"{str(data_rodagem)[:10]}%"}).fetchone() is not None
        query = text(f"SELECT 1 FROM {SCHEMA_SAIDA}.{nome_tabela} WHERE data_rodagem = :data_rod LIMIT 1")
        return conn.execute(query, {"data_rod": data_rodagem}).fetchone() is not None


def _donos_novo():
    global _DONOS
    if _DONOS is None:
        engine = engine_do_banco(NOVO)
        if not inspect(engine).has_table(TABELA_DONOS, schema=SCHEMA_NOVO):
            raise RuntimeError(f"registro {SCHEMA_NOVO}.{TABELA_DONOS} não existe no banco novo: "
                               f"sem ele o modelo não grava no novo.")
        with engine.connect() as conn:
            linhas = conn.execute(text(f"SELECT tabela, dono FROM {SCHEMA_NOVO}.{TABELA_DONOS}")).fetchall()
        _DONOS = {str(t).split(".")[-1]: d for t, d in linhas}
    return _DONOS


def _conferir_dono_novo(nome_tabela):
    dono = _donos_novo().get(nome_tabela, "carga")
    if dono != PROJETO:
        raise RuntimeError(f"{SCHEMA_NOVO}.{nome_tabela}: dono no {SCHEMA_NOVO}.{TABELA_DONOS} é "
                           f"'{dono}', não '{PROJETO}'. O modelo não grava no novo em tabela de outro dono.")


def _conferir_tabela_novo(nome_tabela, colunas):
    insp = inspect(engine_do_banco(NOVO))
    rotulo = f"[Schema: {SCHEMA_SAIDA} | Tabela: {nome_tabela} | Banco: {NOVO}]"
    if not insp.has_table(nome_tabela, schema=SCHEMA_SAIDA):
        raise RuntimeError(f"{rotulo} tabela não existe no banco novo. O switch não cria tabela "
                           f"no novo (sem DDL): ela precisa ser pré-criada.")
    colunas_banco = {c["name"] for c in insp.get_columns(nome_tabela, schema=SCHEMA_SAIDA)}
    faltando = [c for c in colunas if c not in colunas_banco]
    if faltando:
        raise RuntimeError(f"{rotulo} colunas do DataFrame que não existem na tabela do banco novo: {faltando}")


def _gravar_em(nome_banco, df_upload, nome_tabela, data_rodagem):
    engine = engine_do_banco(nome_banco)
    schema = SCHEMA_SAIDA
    rotulo = f"[Schema: {schema} | Tabela: {nome_tabela} | Banco: {nome_banco}]"

    if nome_banco == NOVO:
        _conferir_dono_novo(nome_tabela)
        _conferir_tabela_novo(nome_tabela, df_upload.columns)

    if inspect(engine).has_table(nome_tabela, schema=schema):
        # Idempotência por banco: cada banco checa a própria data_rodagem.
        if _ja_gravado(engine, nome_tabela, data_rodagem, _rodagem_com_hora(df_upload)):
            print(f" {rotulo} A data_rodagem '{data_rodagem}' já existe. Append IGNORADO.")
            return
    else:
        print(f"{rotulo} Tabela não encontrada. Criando nova tabela...")

    if _dry_run():
        print(f"[banco] {schema}.{nome_tabela} ({nome_banco}): {len(df_upload)} linhas, "
              f"data_rodagem={data_rodagem} -- DRY_RUN, nada gravado")
        return

    print(f" {rotulo} Iniciando o upload de {len(df_upload)} linhas...")
    df_upload.to_sql(name=nome_tabela, con=engine, schema=schema, if_exists="append", index=False)
    print(f"[banco] {schema}.{nome_tabela} ({nome_banco}): {len(df_upload)} linhas, "
          f"data_rodagem={data_rodagem}")


def gravar(df, nome_tabela, data_rodagem):
    """
    Grava ``df`` em alocacao.<nome_tabela> respeitando DB_ESCRITA.

    * Falha no legado (ou no único banco de destino) levanta exceção: a rodada falha.
    * Em ``ambos``, falha no novo depois de o legado gravar é registrada em ``falhas_novo()``,
      a rodada segue no legado e termina com erro no fim.
    """
    df_upload = df.copy()
    if "data_rodagem" not in df_upload.columns:
        df_upload["data_rodagem"] = data_rodagem

    destinos = bancos_escrita()
    if nome_tabela in EXCECOES_SO_LEGADO:
        if destinos != [LEGADO]:
            print(f"[banco] {SCHEMA_SAIDA}.{nome_tabela} está na lista de exceções: grava só no legado.")
        destinos = [LEGADO]

    for nome_banco in destinos:
        try:
            _gravar_em(nome_banco, df_upload, nome_tabela, data_rodagem)
        except Exception as erro:
            if nome_banco == NOVO and LEGADO in destinos:
                _FALHAS_NOVO.append(nome_tabela)
                print(f"[banco][ERRO-NOVO] {SCHEMA_SAIDA}.{nome_tabela}: gravado no LEGADO, "
                      f"FALHOU no NOVO ({type(erro).__name__}: {erro}). A rodada segue no legado "
                      f"e termina com erro. Para repor só o novo: DB_ESCRITA=novo numa execução manual.",
                      flush=True)
                continue
            raise


def reconciliar_novo(tabelas, data_fim, dias, tabelas_com_hora=()):
    """
    Rede de segurança do DB_ESCRITA=ambos: para cada tabela e cada dia
    da janela [data_fim - dias, data_fim], se a rodagem existe no legado e falta no novo,
    copia as linhas do legado para o novo (uma transação por tabela e dia).

    Compara por data_rodagem, nunca por id. Só roda em ``ambos``. Falha numa tabela vira
    falha do novo (a rodada termina com erro no fim) e não impede as demais.
    Retorna a lista (tabela, data_rodagem, linhas) do que foi copiado.
    """
    if modo_escrita() != AMBOS or dias < 0:
        return []
    data_fim = date.fromisoformat(str(data_fim)[:10])
    datas = [(data_fim - timedelta(days=i)).isoformat() for i in range(dias, -1, -1)]
    legado, novo = engine_do_banco(LEGADO), engine_do_banco(NOVO)
    copiadas = []
    print(f"[banco][reconciliacao] legado -> novo, rodagens de {datas[0]} a {datas[-1]}", flush=True)

    for nome in tabelas:
        if nome in EXCECOES_SO_LEGADO:
            continue
        com_hora = nome in tabelas_com_hora
        try:
            _conferir_dono_novo(nome)
            if not inspect(legado).has_table(nome, schema=SCHEMA_SAIDA):
                continue
            for dia in datas:
                if _ja_gravado(novo, nome, dia, com_hora) or not _ja_gravado(legado, nome, dia, com_hora):
                    continue
                if com_hora:
                    filtro, parametros = "CAST(data_rodagem AS TEXT) LIKE :prefixo", {"prefixo": f"{dia}%"}
                else:
                    filtro, parametros = "data_rodagem = :data_rod", {"data_rod": dia}
                with legado.connect() as conn:
                    df = pd.read_sql_query(text(f"SELECT * FROM {SCHEMA_SAIDA}.{nome} WHERE {filtro}"),
                                           conn, params=parametros)
                _conferir_tabela_novo(nome, df.columns)
                if _dry_run():
                    print(f"[banco][reconciliacao] {SCHEMA_SAIDA}.{nome} {dia}: {len(df)} linhas "
                          f"faltam no novo -- DRY_RUN, nada copiado")
                    continue
                df.to_sql(name=nome, con=novo, schema=SCHEMA_SAIDA, if_exists="append", index=False)
                print(f"[banco][reconciliacao] {SCHEMA_SAIDA}.{nome} {dia}: {len(df)} linhas copiadas do "
                      f"legado para o novo", flush=True)
                copiadas.append((nome, dia, len(df)))
        except Exception as erro:
            _FALHAS_NOVO.append(f"{nome} (reconciliação)")
            print(f"[banco][ERRO-NOVO] reconciliação de {SCHEMA_SAIDA}.{nome} falhou "
                  f"({type(erro).__name__}: {erro}). O legado não foi alterado.", flush=True)

    print(f"[banco][reconciliacao] fim: {len(copiadas)} rodagem(ns) copiada(s)", flush=True)
    return copiadas


def falhas_novo():
    return list(_FALHAS_NOVO)


def limpar_falhas_novo():
    _FALHAS_NOVO.clear()


def encerrar_script(contexto):
    """Chamada no fim de cada script de modelo. Se algo falhou só no novo, sai com
    CODIGO_SAIDA_FALHA_SO_NOVO para o orquestrador seguir e reportar no fim."""
    if _FALHAS_NOVO:
        print(f"[banco][ERRO-NOVO] {contexto}: legado gravado; falharam no novo: "
              f"{', '.join(_FALHAS_NOVO)}", flush=True)
        sys.stdout.flush()
        sys.exit(CODIGO_SAIDA_FALHA_SO_NOVO)
