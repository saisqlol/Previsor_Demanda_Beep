"""Testes de Estacionariedade (ADF e KPSS)"""

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss


def testar_dickey_fuller(serie, autolag="AIC", alpha=0.05):
    """
    Teste ADF: H0 = serie tem raiz unitaria (nao estacionaria).
    """
    serie_limpa = serie.dropna()
    resultado = adfuller(serie_limpa, autolag=autolag)

    return {
        "teste": "Dickey-Fuller (ADF)",
        "estatistica": round(resultado[0], 6),
        "valor_p": round(resultado[1], 6),
        "lags": resultado[2],
        "n_obs": resultado[3],
        "valores_criticos": {str(k): round(v, 6) for k, v in resultado[4].items()},
        "estacionaria": resultado[1] < alpha,
    }


def testar_kpss(serie, regression="ct", nlags="auto", alpha=0.05):
    """
    Teste KPSS: H0 = serie estacionaria.
    Hipotese invertida em relacao ao ADF.
    """
    serie_limpa = serie.dropna()
    resultado = kpss(serie_limpa, regression=regression, nlags=nlags)

    return {
        "teste": f"KPSS (reg={regression})",
        "estatistica": round(resultado[0], 6),
        "valor_p": round(resultado[1], 6),
        "lags": resultado[2],
        "valores_criticos": {str(k): round(v, 6) for k, v in resultado[3].items()},
        "estacionaria": resultado[1] >= alpha,
    }


def testar_estacionaridade_completo(serie, nome="Serie", alpha=0.05, exibir=True):
    """
    Bateria completa: ADF + KPSS.
    Retorna dict com resultados e opcionalmente exibe resumo.

    Interpretacao combinada:
      - ADF estacionaria + KPSS estacionaria = OK
      - ADF estacionaria + KPSS nao estacionaria = tendencia deterministica
      - ADF nao estacionaria + KPSS estacionaria = borda, sugestao diferenciar
      - Ambos nao estacionarios = precisa diferenciar
    """
    adf = testar_dickey_fuller(serie, alpha=alpha)
    kpss_result = testar_kpss(serie, alpha=alpha)

    adf_ok = adf["estacionaria"]
    kpss_ok = kpss_result["estacionaria"]

    if adf_ok and kpss_ok:
        conclusao = "ADF e KPSS indicam estacionariedade."
    elif adf_ok and not kpss_ok:
        conclusao = "ADF estacionaria, KPSS nao. Possivel tendencia deterministica."
    elif not adf_ok and kpss_ok:
        conclusao = "ADF nao estacionaria, KPSS sim. Sugere-se diferenciar."
    else:
        conclusao = "Nao estacionaria pelos dois testes. Necessario diferenciar."

    resultado = {
        "nome": nome,
        "n": len(serie.dropna()),
        "adf": adf,
        "kpss": kpss_result,
        "conclusao": conclusao,
    }

    if exibir:
        print(f"--- Estacionariedade: {nome} ---")
        print(f"ADF: estat={adf['estatistica']}, p-valor={adf['valor_p']}, estacionaria={adf['estacionaria']}")
        print(f"KPSS: estat={kpss_result['estatistica']}, p-valor={kpss_result['valor_p']}, estacionaria={kpss_result['estacionaria']}")
        print(f"Conclusao: {conclusao}")
        print()

    return resultado
