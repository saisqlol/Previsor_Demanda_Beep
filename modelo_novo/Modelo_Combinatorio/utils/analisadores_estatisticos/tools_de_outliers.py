import pandas as pd
import numpy as np

def detectar_outliers_iqr_sazonal_por_serie(df, colunas_serie=['id_bu', 'uf'], coluna_valor='acessos', coluna_data='data', sazonalidade='dia_semana'):
    """
    Detecta outliers usando o método IQR, calculando os limites 
    individualmente para cada série (ex: UF e BU) e para cada fator sazonal.
    """

    df_out = df.copy()
    df_out[coluna_data] = pd.to_datetime(df_out[coluna_data])
    
    # Cria a coluna de sazonalidade
    if sazonalidade == 'dia_semana':
        df_out['fator_sazonal'] = df_out[coluna_data].dt.dayofweek 
    elif sazonalidade == 'mes':
        df_out['fator_sazonal'] = df_out[coluna_data].dt.month
    else:
        raise ValueError("A sazonalidade deve ser 'dia_semana' ou 'mes'.")

    colunas_agrupamento = colunas_serie + ['fator_sazonal']

    # Função focada: Apenas calcula os limites e retorna-os
    def calcular_limites_agg(grupo):
        if len(grupo) < 5:
            return pd.Series({'limite_inferior': np.nan, 'limite_superior': np.nan})
        
        Q1 = grupo[coluna_valor].quantile(0.25)
        Q3 = grupo[coluna_valor].quantile(0.75)
        IQR = Q3 - Q1
        
        return pd.Series({
            'limite_inferior': Q1 - 1.5 * IQR,
            'limite_superior': Q3 + 1.5 * IQR
        })

    # Cria um mini-dataframe só com as chaves e os limites calculados
    df_limites = df_out.groupby(colunas_agrupamento, observed=True).apply(calcular_limites_agg).reset_index()

    df_out = df_out.merge(df_limites, on=colunas_agrupamento, how='left')

    # Calcula quem é outlier de forma vetorizada
    df_out['is_outlier'] = False # Valor padrão
    
    # Aplica a regra do outlier apenas onde os limites não são nulos
    mask_validos = df_out['limite_inferior'].notna() & df_out['limite_superior'].notna()
    df_out.loc[mask_validos, 'is_outlier'] = (
        (df_out.loc[mask_validos, coluna_valor] < df_out.loc[mask_validos, 'limite_inferior']) | 
        (df_out.loc[mask_validos, coluna_valor] > df_out.loc[mask_validos, 'limite_superior'])
    )

    # remove apenas a coluna auxiliar
    if 'fator_sazonal' in df_out.columns:
        df_out = df_out.drop(columns=['fator_sazonal'])
    
    total_outliers = df_out['is_outlier'].sum()
    print(f"Total de outliers locais detectados: {total_outliers} ({(total_outliers/len(df_out))*100:.2f}%)")
    
    return df_out

import pandas as pd
import numpy as np

def tratar_outliers_serie(df, colunas_serie=['id_bu', 'uf'], coluna_valor='acessos', metodo='clipping'):
    """
    Trata os outliers de um DataFrame de série temporal.
    
    Parâmetros:
    -----------
    df : pd.DataFrame
        DataFrame que já passou pela detecção de outliers (possui as colunas 'is_outlier', 'limite_inferior', 'limite_superior').
    colunas_serie : list
        Colunas que definem as séries individuais (para não misturar RJ com SP na interpolação).
    coluna_valor : str
        A coluna que terá os valores alterados.
    metodo : str
        'clipping' : Traz os valores extremos para dentro do limite (limite_superior ou limite_inferior).
        'interpolacao' : Apaga o outlier e faz uma média entre os dias vizinhos.
    """

    df_tratado = df.copy()
    
    # Garante que a série está ordenada cronologicamente (crucial para interpolação)
    df_tratado = df_tratado.sort_values(colunas_serie + ['data'])
    
    if metodo == 'clipping':
        # Máscaras para identificar quem estourou para cima e quem estourou para baixo
        mask_up = (df_tratado['is_outlier'] == True) & (df_tratado[coluna_valor] > df_tratado['limite_superior'])
        mask_down = (df_tratado['is_outlier'] == True) & (df_tratado[coluna_valor] < df_tratado['limite_inferior'])
        
        # Substitui pelos limites
        df_tratado.loc[mask_up, coluna_valor] = df_tratado.loc[mask_up, 'limite_superior']
        df_tratado.loc[mask_down, coluna_valor] = df_tratado.loc[mask_down, 'limite_inferior']
        
        print(f"Tratamento aplicado: Clipping (Aparando picos em {mask_up.sum()} para cima e {mask_down.sum()} para baixo).")
        
    elif metodo == 'interpolacao':
        # Transforma os outliers em NaN
        mask_outlier = df_tratado['is_outlier'] == True
        df_tratado.loc[mask_outlier, coluna_valor] = np.nan
        
        # Interpolação linear respeitando os grupos (UF e BU)
        df_tratado[coluna_valor] = df_tratado.groupby(colunas_serie)[coluna_valor].transform(lambda x: x.interpolate(method='linear'))
        
        # Caso o outlier seja exatamente a primeira ou última linha da série, a interpolação linear gera NaN. 
        # Usamos forward fill e backward fill para cobrir essas bordas isoladas.
        df_tratado[coluna_valor] = df_tratado.groupby(colunas_serie)[coluna_valor].transform(lambda x: x.bfill().ffill())
        
        print(f"Tratamento aplicado: Interpolação linear ({mask_outlier.sum()} valores substituídos pela tendência local).")
        
    else:
        raise ValueError("Método inválido. Escolha 'clipping' ou 'interpolacao'.")
        
    return df_tratado