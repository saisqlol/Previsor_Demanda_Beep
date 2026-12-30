from modelo_novo.conexao_banco import gravar


def subir_df_para_banco(df, nome_tabela, data_rodagem, engine=None):
    """
    Sobe um DataFrame para alocacao.<nome_tabela>.

    A gravação de verdade está em modelo_novo/conexao_banco.py (gravar), que escolhe o(s)
    banco(s) por DB_ESCRITA (legado | ambos | novo). Esta função é mantida, idêntica nas
    6 cópias, só para não mudar os chamadores. O parâmetro ``engine`` é ignorado.

    - Tabela inexistente: criada no legado; no novo é erro (sem DDL no banco novo).
    - data_rodagem já gravada naquele banco: append ignorado (idempotência por banco).
    - Erro de gravação levanta exceção (antes era só impresso e a rodada seguia).
    """
    gravar(df, nome_tabela, data_rodagem)
