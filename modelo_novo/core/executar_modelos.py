import sys
import subprocess
from pathlib import Path

from modelo_novo.conexao_banco import CODIGO_SAIDA_FALHA_SO_NOVO

SCRIPTS_PRODUCAO = [
    "SARIMAX/model_config/model_v1.py",
    "Decomposicao/model_config/decomposicao_v2.py",
    "PROPHET/model_config/model_v2.py",
    "POR_AREA/model_config/model_v1.py",
    "Modelo_Combinatorio/model_config/model_v1.py",
]

LINHAS_STDERR_NO_ERRO = 30


class FalhaModelo(RuntimeError):
    """Um script de modelo terminou com erro: a rodada não pode seguir com dados velhos."""


def executar_modelos(scripts_para_rodar=None, diretorio_raiz=None):
    """
    Roda os scripts de modelo em sequência, cada um num subprocesso que herda o ambiente
    (DB_LEITURA, DB_ESCRITA, DRY_RUN, credenciais).

    - Código 0: sucesso.
    - CODIGO_SAIDA_FALHA_SO_NOVO: gravou tudo no legado e falhou só no banco novo
      (DB_ESCRITA=ambos). A esteira segue, porque o legado é a fonte de verdade, e o nome
      do script volta na lista para o main terminar a rodada com erro.
    - Qualquer outro código: levanta FalhaModelo com o nome do script e o fim do stderr.
      Antes o loop só fazia `break` e o main seguia com resultados velhos ou vazios.

    Retorna a lista de scripts que falharam só no banco novo.
    """
    # Diretório raiz 'modelo_novo' (este arquivo está em modelo_novo/core)
    if diretorio_raiz is None:
        diretorio_raiz = Path(__file__).resolve().parent.parent
    diretorio_raiz = Path(diretorio_raiz)
    scripts_para_rodar = SCRIPTS_PRODUCAO if scripts_para_rodar is None else scripts_para_rodar

    print(f"Iniciando orquestração de {len(scripts_para_rodar)} modelos...\n" + "-"*50)
    falhas_so_novo = []

    for caminho_relativo in scripts_para_rodar:
        caminho_script = diretorio_raiz / caminho_relativo
        pasta_contexto = caminho_script.parent  # pasta 'model_config' de cada modelo
        nome_arquivo = caminho_script.name

        if not caminho_script.exists():
            raise FalhaModelo(f"Script de modelo não encontrado: {caminho_relativo}")

        print(f"Executando: {caminho_relativo}")
        print(f"Contexto (CWD): {pasta_contexto}")

        # cwd=pasta_contexto: o script roda como se tivesse dado 'cd' na pasta dele
        resultado = subprocess.run(
            [sys.executable, nome_arquivo],
            cwd=pasta_contexto,
            capture_output=True,
            text=True,
        )
        print(f" Saída:\n{resultado.stdout}")

        if resultado.returncode == CODIGO_SAIDA_FALHA_SO_NOVO:
            print(f" AVISO: {caminho_relativo} gravou no legado e falhou no banco novo. Seguindo.")
            falhas_so_novo.append(caminho_relativo)
        elif resultado.returncode != 0:
            fim_stderr = "\n".join((resultado.stderr or "").strip().splitlines()[-LINHAS_STDERR_NO_ERRO:])
            print(f" ERRO FATAL ao executar {caminho_relativo} (código {resultado.returncode}).")
            print(f"Detalhes do Erro:\n{fim_stderr}")
            raise FalhaModelo(f"{caminho_relativo} falhou com código {resultado.returncode}:\n{fim_stderr}")
        else:
            print(f"Sucesso ao rodar {nome_arquivo}.")
        print("-" * 50)

    print(" Orquestração finalizada.")
    return falhas_so_novo


if __name__ == "__main__":
    executar_modelos()
