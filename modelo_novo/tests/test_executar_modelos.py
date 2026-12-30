import pytest

from modelo_novo.conexao_banco import CODIGO_SAIDA_FALHA_SO_NOVO
from modelo_novo.core.executar_modelos import FalhaModelo, SCRIPTS_PRODUCAO, executar_modelos


def _script(raiz, nome, corpo):
    caminho = raiz / nome / "model_config" / "modelo.py"
    caminho.parent.mkdir(parents=True)
    caminho.write_text(corpo)
    return f"{nome}/model_config/modelo.py"


def test_script_que_falha_levanta_com_nome_e_stderr(tmp_path):
    ok = _script(tmp_path, "OK", "print('ok')")
    ruim = _script(tmp_path, "RUIM", "import sys\nsys.stderr.write('explodiu aqui')\nsys.exit(1)")
    depois = _script(tmp_path, "DEPOIS", "open('rodou.txt', 'w').write('x')")
    with pytest.raises(FalhaModelo) as erro:
        executar_modelos([ok, ruim, depois], diretorio_raiz=tmp_path)
    assert "RUIM/model_config/modelo.py" in str(erro.value)
    assert "explodiu aqui" in str(erro.value)
    assert not (tmp_path / "DEPOIS/model_config/rodou.txt").exists()   # a esteira para


def test_falha_so_no_novo_segue_e_e_reportada(tmp_path):
    a = _script(tmp_path, "A", f"import sys\nsys.exit({CODIGO_SAIDA_FALHA_SO_NOVO})")
    b = _script(tmp_path, "B", "open('rodou.txt', 'w').write('x')")
    assert executar_modelos([a, b], diretorio_raiz=tmp_path) == [a]
    assert (tmp_path / "B/model_config/rodou.txt").exists()


def test_tudo_ok(tmp_path):
    a = _script(tmp_path, "A", "print('ok')")
    assert executar_modelos([a], diretorio_raiz=tmp_path) == []


def test_script_inexistente_levanta(tmp_path):
    with pytest.raises(FalhaModelo):
        executar_modelos(["NAO/existe.py"], diretorio_raiz=tmp_path)


def test_subprocesso_herda_variaveis_do_switch(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_ESCRITA", "ambos")
    a = _script(tmp_path, "A", "import os\nassert os.environ['DB_ESCRITA'] == 'ambos'")
    assert executar_modelos([a], diretorio_raiz=tmp_path) == []


def test_lista_de_producao_inalterada():
    assert SCRIPTS_PRODUCAO == [
        "SARIMAX/model_config/model_v1.py",
        "Decomposicao/model_config/decomposicao_v2.py",
        "PROPHET/model_config/model_v2.py",
        "POR_AREA/model_config/model_v1.py",
        "Modelo_Combinatorio/model_config/model_v1.py",
    ]
