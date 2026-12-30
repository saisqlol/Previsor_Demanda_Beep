"""Testes de Homocedasticidade (Breusch-Pagan e Goldfeld-Quandt)"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan, het_goldfeldquandt


def testar_breusch_pagan(modelo, residuos, exog, alpha=0.05):
    """
    Teste de Breusch-Pagan para heterocedasticidade.
    H0: residuos homocedasticos (variancia constante).
    H1: residuos heterocedasticos.

    Parametros
    ----------
    modelo : str
        Nome do modelo analisado (para exibicao).
    residuos : array-like
        Residuos do modelo.
    exog : array-like
        Matriz de variaveis exogenas (features) usadas no modelo.
    alpha : float
        Nivel de significancia.

    Retorna
    -------
    dict
    """
    exog_const = sm.add_constant(exog) if exog.ndim == 1 else sm.add_constant(exog, has_constant='skip')
    estatistica, valor_p, f_value, f_pval = het_breuschpagan(residuos, exog_const)

    return {
        "teste": "Breusch-Pagan",
        "modelo": modelo,
        "estatistica_lm": round(estatistica, 6),
        "p_valor_lm": round(valor_p, 6),
        "estatistica_f": round(f_value, 6),
        "p_valor_f": round(f_pval, 6),
        "homocedastico": valor_p >= alpha,
        "conclusao": "Residuos homocedasticos (variancia constante)." if valor_p >= alpha else "Residuos heterocedasticos (variancia nao constante).",
    }


def testar_goldfeld_quandt(residuos, exog, split=None, alpha=0.05):
    """
    Teste de Goldfeld-Quandt para heterocedasticidade.
    H0: variancia dos residuos e constante.
    H1: variancia dos residuos nao e constante.

    Util para amostras pequenas. Divide a amostra ao meio e compara
    as variancias dos dois grupos.

    Parametros
    ----------
    residuos : array-like
    exog : array-like
    split : int, opcional
        Ponto de divisao. Se None, divide ao meio.
    alpha : float

    Retorna
    -------
    dict
    """
    estatistica, valor_p, _ = het_goldfeldquandt(residuos, exog, split=split)

    return {
        "teste": "Goldfeld-Quandt",
        "estatistica": round(estatistica, 6),
        "p_valor": round(valor_p, 6),
        "homocedastico": valor_p >= alpha,
        "conclusao": "Residuos homocedasticos." if valor_p >= alpha else "Residuos heterocedasticos.",
    }


def testar_homocedasticidade_completo(modelo, residuos, exog, alpha=0.05, exibir=True):
    """
    Bateria completa: Breusch-Pagan + Goldfeld-Quandt.
    """
    bp = testar_breusch_pagan(modelo, residuos, exog, alpha=alpha)
    gq = testar_goldfeld_quandt(residuos, exog, alpha=alpha)

    resultado = {
        "modelo": modelo,
        "breusch_pagan": bp,
        "goldfeld_quandt": gq,
    }

    if exibir:
        print(f"--- Homocedasticidade: {modelo} ---")
        print(f"Breusch-Pagan: LM={bp['estatistica_lm']}, p-valor={bp['p_valor_lm']}, homocedastico={bp['homocedastico']}")
        print(f"Goldfeld-Quandt: estat={gq['estatistica']}, p-valor={gq['p_valor']}, homocedastico={gq['homocedastico']}")
        print()

    return resultado
