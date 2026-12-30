"""Testes de Normalidade dos Residuos (Q-Q plot, Shapiro-Wilk, Jarque-Bera)"""

import numpy as np
import pandas as pd
from scipy import stats


def qq_plot(residuos, ax=None):
    """
    Gera os dados para um Q-Q plot (quantis teoricos vs quantis observados).
    Nao plota grafico, apenas retorna os dados para plotagem externa.

    Parametros
    ----------
    residuos : array-like
    ax : matplotlib axis, opcional
        Se fornecido, plota diretamente no axis.

    Retorna
    -------
    dict
        quantis_teoricos, quantis_observados, r2
    """
    residuos_clean = residuos.dropna() if isinstance(residuos, pd.Series) else np.array(residuos)
    residuos_clean = residuos_clean[np.isfinite(residuos_clean)]

    # Calcula quantis
    quantis_teoricos = np.sort(stats.norm.ppf(np.linspace(0.01, 0.99, len(residuos_clean))))
    quantis_observados = np.sort(residuos_clean)

    # Coeficiente de determinacao (r²) da reta
    mask = np.isfinite(quantis_teoricos) & np.isfinite(quantis_observados)
    slope, intercept, r_value, _, _ = stats.linregress(quantis_teoricos[mask], quantis_observados[mask])

    return {
        "quantis_teoricos": quantis_teoricos,
        "quantis_observados": quantis_observados,
        "reta_slope": slope,
        "reta_intercept": intercept,
        "r2_normalidade": r_value ** 2,
    }


def testar_shapiro_wilk(residuos):
    """
    Teste de Shapiro-Wilk para normalidade.
    H0: A amostra veio de uma distribuicao normal.
    H1: A amostra NAO veio de uma distribuicao normal.

    NOTA: Funciona melhor para amostras < 5000.
    Para amostras grandes, prefira Jarque-Bera.

    Parametros
    ----------
    residuos : array-like

    Retorna
    -------
    dict
    """
    residuos_clean = residuos.dropna() if isinstance(residuos, pd.Series) else np.array(residuos)
    residuos_clean = residuos_clean[np.isfinite(residuos_clean)]

    if len(residuos_clean) > 5000:
        residuos_clean = np.random.choice(residuos_clean, 5000, replace=False)

    estatistica, valor_p = stats.shapiro(residuos_clean)

    return {
        "teste": "Shapiro-Wilk",
        "estatistica": round(estatistica, 6),
        "p_valor": round(valor_p, 6),
        "n_amostra": len(residuos_clean),
        "normal": valor_p >= 0.05,
    }


def testar_jarque_bera(residuos):
    """
    Teste de Jarque-Bera para normalidade.
    H0: A amostra veio de uma distribuicao normal.
    H1: A amostra NAO veio de uma distribuicao normal.

    Baseado em assimetria (skewness) e curtose dos dados.
    Melhor para amostras grandes.

    Parametros
    ----------
    residuos : array-like

    Retorna
    -------
    dict
    """
    residuos_clean = residuos.dropna() if isinstance(residuos, pd.Series) else np.array(residuos)
    residuos_clean = residuos_clean[np.isfinite(residuos_clean)]

    estatistica, valor_p = stats.jarque_bera(residuos_clean)

    return {
        "teste": "Jarque-Bera",
        "estatistica": round(estatistica, 6),
        "p_valor": round(valor_p, 6),
        "n_amostra": len(residuos_clean),
        "normal": valor_p >= 0.05,
    }


def analisar_normalidade_completo(residuos, nome="Residuos", exibir=True):
    """
    Bateria completa de testes de normalidade.
    """
    qq = qq_plot(residuos)
    sw = testar_shapiro_wilk(residuos)
    jb = testar_jarque_bera(residuos)

    # Estatisticas descritivas
    residuos_clean = residuos.dropna() if isinstance(residuos, pd.Series) else np.array(residuos)
    residuos_clean = residuos_clean[np.isfinite(residuos_clean)]
    skewness = stats.skew(residuos_clean)
    kurtosis = stats.kurtosis(residuos_clean)

    if sw["normal"] and jb["normal"]:
        conclusao = "Ambos os testes indicam normalidade dos residuos."
    elif sw["normal"] or jb["normal"]:
        conclusao = "Pelo menos um teste indica normalidade. Residuos aproximadamente normais."
    else:
        conclusao = "Residuos NAO seguem distribuicao normal."

    resultado = {
        "nome": nome,
        "n": len(residuos_clean),
        "media": round(float(np.mean(residuos_clean)), 6),
        "std": round(float(np.std(residuos_clean)), 6),
        "skewness": round(float(skewness), 6),
        "curtose": round(float(kurtosis), 6),
        "shapiro_wilk": sw,
        "jarque_bera": jb,
        "qq_plot": qq,
        "conclusao": conclusao,
    }

    if exibir:
        print(f"--- Normalidade: {nome} ---")
        print(f"Media={resultado['media']}, Std={resultado['std']}, Skew={resultado['skewness']}, Curtose={resultado['curtose']}")
        print(f"Shapiro-Wilk: W={sw['estatistica']}, p-valor={sw['p_valor']}, normal={sw['normal']}")
        print(f"Jarque-Bera: JB={jb['estatistica']}, p-valor={jb['p_valor']}, normal={jb['normal']}")
        print(f"Q-Q plot r² do ajuste: {qq['r2_normalidade']:.6f}")
        print(f"Conclusao: {conclusao}")
        print()

    return resultado
