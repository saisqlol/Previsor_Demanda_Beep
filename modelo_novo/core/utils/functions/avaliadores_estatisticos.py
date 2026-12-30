"""Metricas de Avaliacao de Modelos (MAE, RMSE, R², MAPE)"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calcular_mae(y_true, y_pred):
    """Mean Absolute Error"""
    return mean_absolute_error(y_true, y_pred)


def calcular_rmse(y_true, y_pred):
    """Root Mean Squared Error"""
    return np.sqrt(mean_squared_error(y_true, y_pred))


def calcular_r2(y_true, y_pred):
    """R² (coeficiente de determinacao)"""
    return r2_score(y_true, y_pred)


def calcular_mape(y_true, y_pred):
    """
    Mean Absolute Percentage Error.
    Retorna NaN se houver zeros em y_true.
    """
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    mask = y_true_arr != 0
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((y_true_arr[mask] - y_pred_arr[mask]) / y_true_arr[mask])) * 100


def calcular_metricas_completo(y_true, y_pred, nome="Modelo", exibir=True):
    """
    Calcula todas as metricas padrao.

    Retorna
    -------
    dict
    """
    y_true_arr = np.array(y_true).ravel()
    y_pred_arr = np.array(y_pred).ravel()

    mae = calcular_mae(y_true_arr, y_pred_arr)
    rmse = calcular_rmse(y_true_arr, y_pred_arr)
    r2 = calcular_r2(y_true_arr, y_pred_arr)
    mape = calcular_mape(y_true_arr, y_pred_arr)

    resultado = {
        "nome": nome,
        "n": len(y_true_arr),
        "MAE": round(float(mae), 4),
        "RMSE": round(float(rmse), 4),
        "R2": round(float(r2), 4),
        "MAPE": round(float(mape), 4) if not np.isnan(mape) else None,
    }

    if exibir:
        print(f"--- Metricas: {nome} ---")
        print(f"MAE:  {resultado['MAE']}")
        print(f"RMSE: {resultado['RMSE']}")
        print(f"R²:   {resultado['R2']}")
        if resultado["MAPE"] is not None:
            print(f"MAPE: {resultado['MAPE']}%")
        print(f"N:    {resultado['n']}")
        print()

    return resultado


def calcular_metricas_por_grupo(df, y_true_col, y_pred_col, grupo_col, nome_grupo="Grupo", exibir=True):
    """
    Calcula metricas (MAE, RMSE) para cada grupo em um DataFrame.

    Parametros
    ----------
    df : pd.DataFrame
    y_true_col : str
    y_pred_col : str
    grupo_col : str
        Coluna usada para agrupar (ex: 'id_area').
    nome_grupo : str

    Retorna
    -------
    pd.DataFrame
    """
    resultados = []

    for grupo, dados in df.groupby(grupo_col):
        y_true = dados[y_true_col].values
        y_pred = dados[y_pred_col].values
        mae = calcular_mae(y_true, y_pred)
        rmse = calcular_rmse(y_true, y_pred)
        resultados.append({
            nome_grupo: grupo,
            "n": len(dados),
            "MAE": round(float(mae), 4),
            "RMSE": round(float(rmse), 4),
            "media_real": round(float(np.mean(y_true)), 4),
            "media_previsto": round(float(np.mean(y_pred)), 4),
        })

    df_resultado = pd.DataFrame(resultados).sort_values("MAE", ascending=False)

    if exibir:
        print(f"--- Metricas por {nome_grupo} ---")
        print(f"Total de grupos: {len(df_resultado)}")
        print(f"MAE medio: {df_resultado['MAE'].mean():.4f}")
        print(f"RMSE medio: {df_resultado['RMSE'].mean():.4f}")
        print()

    return df_resultado

def calcular_wape(y_true, y_pred):
    """
    Calcula o WAPE (Weighted Absolute Percentage Error) entre valores reais e previstos.
    """
    # 1. Soma dos erros absolutos (Numerador)
    soma_erros_absolutos = np.abs(y_true - y_pred).sum()
    
    # 2. Soma total dos valores reais (Denominador)
    # Usamos abs() no denominador também por segurança, embora acessos raramente sejam negativos
    soma_valores_reais = np.abs(y_true).sum()
    
    # 3. Trava de segurança para evitar divisão por zero (ZeroDivisionError)
    if soma_valores_reais == 0:
        return np.nan
        
    # 4. Cálculo final
    wape = soma_erros_absolutos / soma_valores_reais

    return wape

def calcular_wpe(y_true, y_pred):
    """
    Calcula o WPE (Weighted Percentage Error) truncado entre valores reais e previstos.
    O erro de cada dia é limitado a +-100% do real; positivo = subprevisão.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    soma_valores_reais = y_true.sum()
    if soma_valores_reais == 0:
        return np.nan

    return np.clip(y_true - y_pred, -y_true, y_true).sum() / soma_valores_reais