"""
FA realizado (fora da amostra) calculado em pandas.

Reproduz alocacao.view_fa_realizado_area (core/utils/postgree/views_fa_realizado.sql,
mantida como referência) e as duas consultas que o main fazia sobre ela.

Por que saiu do banco: a view junta dados de ORIGEM (acessos reais -> DB_LEITURA) com uma
SAÍDA do próprio projeto (previsao_calendarios_carregados_novo_modelo -> banco de controle).
Com DB_LEITURA diferente de DB_ESCRITA não dá para ser uma consulta só.

Semântica SQL preservada:
* soma de nulos é nula (min_count=1), e nullif(sum(real), 0) vira NaN;
* greatest(-real, real - previsto) ignora nulos, como no Postgres (np.fmax);
* grupos com uf nula são mantidos (dropna=False).
"""

import numpy as np
import pandas as pd

FAIXAS_HORIZONTE = (
    (1, 7, "d+1 a d+7"),
    (8, 14, "d+8 a d+14"),
    (15, 30, "d+15 a d+30"),
    (31, 60, "d+31 a d+60"),
)
COLUNAS_FA_HORIZONTE = ["faixa_horizonte", "h_min", "h_max", "pares", "datas_alvo", "wape", "wpe"]


def _normalizar_chave(a, b, coluna):
    """Deixa a coluna de junção com o mesmo tipo nos dois lados."""
    if a[coluna].dtype != b[coluna].dtype:
        a[coluna] = a[coluna].astype(str)
        b[coluna] = b[coluna].astype(str)


def calcular_fa_realizado(df_previsoes, df_reais):
    """
    Grão atômico área x dia x rodagem (equivale a view_fa_realizado_area).

    df_previsoes: rodagem, data, id_bu, id_area, acessos_previstos
                  (previsao_calendarios_carregados_novo_modelo, banco de controle)
    df_reais:     data, uf, id_area, id_bu, acessos [, hub]
                  (resultado de acessos_id_area_bu(), banco de leitura)
    """
    reais = df_reais.copy()
    reais["data"] = pd.to_datetime(reais["data"]).dt.normalize()
    reais["acessos"] = pd.to_numeric(reais["acessos"], errors="coerce").astype(float)
    # a view agrega sem hub
    reais = (reais.groupby(["data", "id_bu", "id_area", "uf"], dropna=False)["acessos"]
                  .sum(min_count=1).reset_index())

    prev = df_previsoes[["rodagem", "data", "id_bu", "id_area", "acessos_previstos"]].copy()
    prev["rodagem"] = pd.to_datetime(prev["rodagem"].astype(str).str[:10]).dt.normalize()
    prev["data"] = pd.to_datetime(prev["data"]).dt.normalize()
    prev["acessos_previstos"] = pd.to_numeric(prev["acessos_previstos"], errors="coerce").astype(float)

    for coluna in ("id_area", "id_bu"):
        _normalizar_chave(prev, reais, coluna)

    df = prev.merge(reais, on=["data", "id_area", "id_bu"], how="inner")
    df = df[df["data"] > df["rodagem"]].copy()
    df["h"] = (df["data"] - df["rodagem"]).dt.days.astype("int64")
    df = df.rename(columns={"acessos_previstos": "previsto", "acessos": "real"})
    df["erro_abs"] = (df["previsto"] - df["real"]).abs()
    return df[["rodagem", "data", "h", "uf", "id_bu", "id_area", "previsto", "real", "erro_abs"]]


def _janela(df_fa, data_rodagem):
    fim = pd.Timestamp(data_rodagem).normalize()
    inicio = fim - pd.Timedelta(days=60)
    return df_fa[(df_fa["h"].between(1, 60)) & (df_fa["data"] < fim) & (df_fa["data"] >= inicio)]


def _razao(numerador, denominador):
    numerador = numerador.sum(min_count=1)
    denominador = denominador.sum(min_count=1)
    if pd.isna(numerador) or pd.isna(denominador) or denominador == 0:
        return None
    return float(numerador / denominador)


def _desvio_wpe(df):
    return pd.Series(np.fmax(-df["real"], df["real"] - df["previsto"]), index=df.index)


def fa_geral(df_fa, data_rodagem):
    """wape_geral, wpe_geral e dias na janela [D-60, D-1], h de 1 a 60."""
    df = _janela(df_fa, data_rodagem)
    return {
        "wape_geral": _razao(df["erro_abs"], df["real"]),
        "wpe_geral": _razao(_desvio_wpe(df), df["real"]),
        "dias": int(df["data"].nunique()),
    }


def fa_por_horizonte(df_fa, data_rodagem):
    """FA por faixa de horizonte na janela [D-60, D-1], ordenado por h_min."""
    df = _janela(df_fa, data_rodagem).copy()
    if df.empty:
        return pd.DataFrame(columns=COLUNAS_FA_HORIZONTE)
    df["faixa_horizonte"] = None
    for h_ini, h_fim, rotulo in FAIXAS_HORIZONTE:
        df.loc[df["h"].between(h_ini, h_fim), "faixa_horizonte"] = rotulo
    df["desvio_wpe"] = _desvio_wpe(df)

    linhas = []
    for faixa, grupo in df.groupby("faixa_horizonte", dropna=False):
        linhas.append({
            "faixa_horizonte": faixa,
            "h_min": int(grupo["h"].min()),
            "h_max": int(grupo["h"].max()),
            "pares": int(len(grupo)),
            "datas_alvo": int(grupo["data"].nunique()),
            "wape": _razao(grupo["erro_abs"], grupo["real"]),
            "wpe": _razao(grupo["desvio_wpe"], grupo["real"]),
        })
    resultado = pd.DataFrame(linhas, columns=COLUNAS_FA_HORIZONTE)
    resultado["wape"] = resultado["wape"].astype(float)
    resultado["wpe"] = resultado["wpe"].astype(float)
    return resultado.sort_values("h_min").reset_index(drop=True)
