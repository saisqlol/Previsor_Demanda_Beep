"""Decomposicao de Series Temporais (aditiva e multiplicativa)"""

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose


def decompor_serie_additive(serie, period=7, extrapolate_trend='freq'):
    """
    Decomposicao aditiva: y(t) = tendencia + sazonalidade + residuo.
    Adequada quando a amplitude sazonal e constante ao longo do tempo.

    Parametros
    ----------
    serie : pd.Series
        Serie temporal com indice de data.
    period : int
        Periodo sazonal (7 = semanal).
    extrapolate_trend : str ou int
        Estrategia para extrapolar a tendencia nas bordas.

    Retorna
    -------
    dict
        Componentes: observed, trend, seasonal, resid.
    """
    resultado = seasonal_decompose(
        serie.dropna(),
        model='additive',
        period=period,
        extrapolate_trend=extrapolate_trend,
    )

    return {
        "modelo": "additive",
        "periodo": period,
        "observado": resultado.observed,
        "tendencia": resultado.trend,
        "sazonalidade": resultado.seasonal,
        "residuo": resultado.resid,
    }


def decompor_serie_multiplicative(serie, period=7, extrapolate_trend='freq'):
    """
    Decomposicao multiplicativa: y(t) = tendencia * sazonalidade * residuo.
    Adequada quando a amplitude sazonal cresce com o nivel da serie.
    """
    resultado = seasonal_decompose(
        serie.dropna(),
        model='multiplicative',
        period=period,
        extrapolate_trend=extrapolate_trend,
    )

    return {
        "modelo": "multiplicative",
        "periodo": period,
        "observado": resultado.observed,
        "tendencia": resultado.trend,
        "sazonalidade": resultado.seasonal,
        "residuo": resultado.resid,
    }


def decompor_serie_automatico(serie, period=7, exibir=True):
    """
    Testa ambos os modelos (aditivo e multiplicativo) e retorna
    o que tem residuo mais proximo de ruido branco.

    Criterio: menor desvio padrao dos residuos (apos normalizar).
    """
    add = decompor_serie_additive(serie, period=period)
    mul = decompor_serie_multiplicative(serie, period=period)

    resid_add = add["residuo"].dropna()
    resid_mul = mul["residuo"].dropna()

    # Normaliza o desvio padrao pelo valor absoluto medio da serie
    media_serie = serie.dropna().mean()

    std_add = np.std(resid_add) / media_serie
    std_mul = np.std(resid_mul) / media_serie

    if std_add <= std_mul:
        escolhido = "additive"
        resultado = add
    else:
        escolhido = "multiplicative"
        resultado = mul

    if exibir:
        print(f"--- Decomposicao Sazonal (periodo={period}) ---")
        print(f"Modelo aditivo: std(residuo)/media = {std_add:.6f}")
        print(f"Modelo multiplicativo: std(residuo)/media = {std_mul:.6f}")
        print(f"Modelo escolhido: {escolhido}")
        print()

    resultado["escolhido"] = escolhido
    resultado["std_add_normalizado"] = std_add
    resultado["std_mul_normalizado"] = std_mul

    return resultado
