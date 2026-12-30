"""Metricas de Avaliacao de Modelos (MAE, RMSE, R², MAPE, WAPE)"""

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
    return np.mean(np.abs((y_true_arr[mask] - y_pred_arr[mask]) / y_true_arr[mask])) 


def calcular_wape(y_true, y_pred):
    """
    Weighted Absolute Percentage Error (WAPE) / WMAPE.
    
    Soma dos erros absolutos / Soma dos valores reais * 100.
    Mais robusto que MAPE quando há zeros nos valores reais.
    
    Retorna
    -------
    float
        WAPE em porcentagem.
    """
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    soma_real = np.sum(np.abs(y_true_arr))
    if soma_real == 0:
        return np.nan
    return np.sum(np.abs(y_true_arr - y_pred_arr)) / soma_real


def calcular_wpe(y_true, y_pred):
    """
    Weighted Percentage Error (WPE) truncado — mede o viés.

    O erro de cada dia é limitado a +-100% do valor real antes da soma,
    seguindo a convenção de planejamento. Positivo = subprevisão.
    """
    y_true_arr = np.array(y_true, dtype=float)
    y_pred_arr = np.array(y_pred, dtype=float)
    soma_real = np.sum(y_true_arr)
    if soma_real == 0:
        return np.nan
    return np.sum(np.clip(y_true_arr - y_pred_arr, -y_true_arr, y_true_arr)) / soma_real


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
    wape = calcular_wape(y_true_arr, y_pred_arr)

    resultado = {
        "nome": nome,
        "n": len(y_true_arr),
        "MAE": round(float(mae), 4),
        "RMSE": round(float(rmse), 4),
        "R2": round(float(r2), 4),
        "MAPE": round(float(mape), 4) if not np.isnan(mape) else None,
        "WAPE": round(float(wape), 4) if not np.isnan(wape) else None,
    }

    if exibir:
        print(f"--- Metricas: {nome} ---")
        print(f"MAE:  {resultado['MAE']}")
        print(f"RMSE: {resultado['RMSE']}")
        print(f"R²:   {resultado['R2']}")
        if resultado["MAPE"] is not None:
            print(f"MAPE: {resultado['MAPE']}%")
        if resultado["WAPE"] is not None:
            print(f"WAPE: {resultado['WAPE']}%")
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


def calcular_metricas_agregadas_por_serie(df, y_true_col, y_pred_col,
                                          col_uf='uf', col_bu='id_bu',
                                          exibir=True):
    """
    Calcula WAPE, MAPE e R² agregados para cada série (UF + BU) no DataFrame de teste.

    Parametros
    ----------
    df : pd.DataFrame
        DataFrame contendo as colunas de real, previsto, UF e BU.
    y_true_col : str
        Nome da coluna com os valores reais.
    y_pred_col : str
        Nome da coluna com os valores previstos.
    col_uf : str
        Nome da coluna de UF.
    col_bu : str
        Nome da coluna de BU.
    exibir : bool
        Se True, exibe o resumo das métricas.

    Retorna
    -------
    pd.DataFrame
        DataFrame com colunas: uf, id_bu, n, WAPE(%), MAPE(%), R2.
    """
    resultados = []

    for (uf, bu), dados in df.groupby([col_uf, col_bu]):
        y_true = dados[y_true_col].values
        y_pred = dados[y_pred_col].values

        # Remove linhas com NaN (futuro sem real, por exemplo)
        mask_valida = ~(np.isnan(y_true) | np.isnan(y_pred))
        y_true = y_true[mask_valida]
        y_pred = y_pred[mask_valida]

        if len(y_true) == 0:
            continue

        wape = calcular_wape(y_true, y_pred)
        mape = calcular_mape(y_true, y_pred)
        r2 = calcular_r2(y_true, y_pred)

        resultados.append({
            'uf': uf,
            'id_bu': bu,
            'n': len(y_true),
            'WAPE': round(float(wape), 2),
            'MAPE': round(float(mape), 2),
            'R2': round(float(r2), 4),
        })

    df_resultado = pd.DataFrame(resultados)

    if exibir and not df_resultado.empty:
        print("\n========== RESUMO DE MÉTRICAS POR SÉRIE (UF / BU) ==========")
        print(df_resultado.to_string(index=False))
        print(f"\nMédia Geral:")
        print(f"  WAPE médio: {df_resultado['WAPE'].mean():.2f}%")
        print(f"  MAPE médio: {df_resultado['MAPE'].mean():.2f}%")
        print(f"  R2   médio: {df_resultado['R2'].mean():.4f}")
        print("=" * 60)

    return df_resultado

def calcular_metricas_agregadas_por_serie_com_wpe(df, y_true_col, y_pred_col,
                                          col_uf='uf', col_bu='id_bu',
                                          exibir=True):
    """
    Calcula WAPE, MAPE e R² agregados para cada série (UF + BU) no DataFrame de teste.

    Parametros
    ----------
    df : pd.DataFrame
        DataFrame contendo as colunas de real, previsto, UF e BU.
    y_true_col : str
        Nome da coluna com os valores reais.
    y_pred_col : str
        Nome da coluna com os valores previstos.
    col_uf : str
        Nome da coluna de UF.
    col_bu : str
        Nome da coluna de BU.
    exibir : bool
        Se True, exibe o resumo das métricas.

    Retorna
    -------
    pd.DataFrame
        DataFrame com colunas: uf, id_bu, n, WAPE(%), MAPE(%), R2.
    """
    resultados = []

    for (uf, bu), dados in df.groupby([col_uf, col_bu]):
        y_true = dados[y_true_col].values
        y_pred = dados[y_pred_col].values

        # Remove linhas com NaN (futuro sem real, por exemplo)
        mask_valida = ~(np.isnan(y_true) | np.isnan(y_pred))
        y_true = y_true[mask_valida]
        y_pred = y_pred[mask_valida]

        if len(y_true) == 0:
            continue

        wape = calcular_wape(y_true, y_pred)
        wpe = calcular_wpe(y_true, y_pred)
        r2 = calcular_r2(y_true, y_pred)
        mape = calcular_mape(y_true, y_pred)

        resultados.append({
            'uf': uf,
            'id_bu': bu,
            'n': len(y_true),
            'WAPE': float(wape),
            'MAPE': round(float(mape), 2),
            'wpe': float(wpe),
            'R2': round(float(r2), 4),
        })

    df_resultado = pd.DataFrame(resultados)

    if exibir and not df_resultado.empty:
        print("\n========== RESUMO DE MÉTRICAS POR SÉRIE (UF / BU) ==========")
        print(df_resultado.to_string(index=False))
        print(f"\nMédia Geral:")
        print(f"  WAPE médio: {df_resultado['WAPE'].mean():.2f}%")
        print(f"  WPE médio: {df_resultado['wpe'].mean():.2f}%")
        print(f"  R2   médio: {df_resultado['R2'].mean():.4f}")
        print(f"  MAPE médio: {df_resultado['MAPE'].mean():.2f}%")
        print("=" * 60)

    return df_resultado