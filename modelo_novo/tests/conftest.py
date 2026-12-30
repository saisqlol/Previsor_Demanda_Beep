"""Testes sem banco e sem rede. Nada aqui conecta em Postgres: os engines são SQLite em
memória, DuckDB local ou objetos falsos."""
import sys
from pathlib import Path

import pytest

RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]
if str(RAIZ_REPOSITORIO) not in sys.path:
    sys.path.append(str(RAIZ_REPOSITORIO))

from modelo_novo import conexao_banco  # noqa: E402

VARIAVEIS_SWITCH = ("DB_LEITURA", "DB_ESCRITA", "DB_ESCALA", "DRY_RUN", conexao_banco.ENV_URL_NOVO,
                    "db_type", "username", "password", "host", "port", "database_name")


@pytest.fixture(autouse=True)
def ambiente_limpo(monkeypatch):
    """Cada teste começa sem variáveis do switch, sem engines em cache e sem falhas."""
    for nome in VARIAVEIS_SWITCH:
        monkeypatch.delenv(nome, raising=False)
    conexao_banco._ENGINES.clear()
    conexao_banco.limpar_falhas_novo()
    conexao_banco._DONOS = None
    yield
    conexao_banco._ENGINES.clear()
    conexao_banco.limpar_falhas_novo()
    conexao_banco._DONOS = None
