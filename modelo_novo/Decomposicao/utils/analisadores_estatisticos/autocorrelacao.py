"""Analise de Autocorrelacao (ACF, PACF, Ljung-Box)"""

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox


def calcular_acf(serie, nlags=40, alpha=0.05):
    """
    Calcula a Funcao de Autocorrelacao (ACF).

    Parametros
    ----------
    serie : array-like
    nlags : int
        Numero de lags para calcular.
    alpha : float
        Nivel de significancia para intervalo de confianca.

    Retorna
    -------
    dict
    """
    valores, conf_int = acf(serie.dropna(), nlags=nlags, alpha=alpha)
    return {
        "lags": np.arange(len(valores)),
        "valores": valores,
        "conf_int": conf_int,
        "alpha": alpha,
    }


def calcular_pacf(serie, nlags=40, alpha=0.05):
    """
    Calcula a Funcao de Autocorrelacao Parcial (PACF).
    """
    valores, conf_int = pacf(serie.dropna(), nlags=nlags, alpha=alpha)
    return {
        "lags": np.arange(len(valores)),
        "valores": valores,
        "conf_int": conf_int,
        "alpha": alpha,
    }


def testar_ljung_box(serie, nlags=40, alpha=0.05):
    """
    Teste de Ljung-Box para autocorrelacao dos residuos.
    H0: Os dados sao independentes (nao ha autocorrelacao).
    H1: Ha autocorrelacao nos dados.

    Parametros
    ----------
    serie : array-like
        Residuos do modelo.
    nlags : int
        Numero de lags a testar.
    alpha : float

    Retorna
    -------
    list[dict]
        Resultados para cada lag.
    """
    resultado = acorr_ljungbox(serie.dropna(), lags=nlags, return_df=True)

    resultados = []
    for lag in range(1, nlags + 1):
        if lag in resultado.index:
            lb_stat = resultado.loc[lag, 'lb_stat']
            lb_pval = resultado.loc[lag, 'lb_pvalue']
            autocorrelado = lb_pval < alpha
            resultados.append({
                "lag": int(lag),
                "estatistica": round(lb_stat, 6),
                "p_valor": round(lb_pval, 6),
                "autocorrelado": autocorrelado,
            })

    return resultados


def analisar_autocorrelacao_completo(serie, nome="Serie", nlags=40, alpha=0.05, exibir=True):
    """
    Analise completa: ACF + PACF + Ljung-Box.
    """
    acf_result = calcular_acf(serie, nlags=nlags, alpha=alpha)
    pacf_result = calcular_pacf(serie, nlags=nlags, alpha=alpha)
    lb_result = testar_ljung_box(serie, nlags=nlags, alpha=alpha)

    # Verifica quantos lags tem autocorrelacao significativa
    lags_autocorrelados = [r for r in lb_result if r["autocorrelado"]]

    if len(lags_autocorrelados) == 0:
        conclusao = "Nenhum lag com autocorrelacao significativa. Residuos sao ruido branco."
    elif len(lags_autocorrelados) <= 5:
        lags_str = ", ".join([str(r["lag"]) for r in lags_autocorrelados])
        conclusao = f"Autocorrelacao significativa nos lags: {lags_str}"
    else:
        conclusao = f"Autocorrelacao significativa em {len(lags_autocorrelados)} de {nlags} lags testados."

    resultado = {
        "nome": nome,
        "acf": acf_result,
        "pacf": pacf_result,
        "ljung_box": lb_result,
        "n_lags_autocorrelados": len(lags_autocorrelados),
        "conclusao": conclusao,
    }

    if exibir:
        print(f"--- Autocorrelacao: {nome} ---")
        print(f"Lags testados (Ljung-Box): {nlags}")
        print(f"Lags com autocorrelacao significativa: {len(lags_autocorrelados)}")
        if len(lags_autocorrelados) <= 10:
            for r in lags_autocorrelados:
                print(f"  Lag {r['lag']}: estat={r['estatistica']}, p-valor={r['p_valor']}")
        print(f"Conclusao: {conclusao}")
        print()

    return resultado
