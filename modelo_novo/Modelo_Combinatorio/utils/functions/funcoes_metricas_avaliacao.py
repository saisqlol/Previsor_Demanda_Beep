import numpy as np
import statsmodels.api as sm

def calcular_wape(y_true, y_pred):
    """Calcula o Weighted Absolute Percentage Error"""
    return np.sum(np.abs(y_true - y_pred)) / np.sum(y_true)

def calcular_wpe(y_true, y_pred):
    """
    Calcula o Weighted Percentage Error truncado (viés).
    O erro de cada dia é limitado a +-100% do real; positivo = subprevisão.
    """
    y_true, y_pred = np.array(y_true, dtype=float), np.array(y_pred, dtype=float)
    soma_real = np.sum(y_true)
    if soma_real == 0:
        return np.nan
    return np.sum(np.clip(y_true - y_pred, -y_true, y_true)) / soma_real

def calcular_mape(y_true, y_pred):
    """Calcula o Mean Absolute Percentage Error (evitando divisão por zero)"""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]))

def extrair_p_valor_residuos(resultado_modelo):
    """Extrai o p-valor do teste de Ljung-Box (Lag 10) dos resíduos do modelo"""
    try:
        lb_test = sm.stats.acorr_ljungbox(resultado_modelo.resid, lags=[10], return_df=True)
        return lb_test['lb_pvalue'].values[0]
    except:
        return np.nan