import pandas as pd
import numpy as np

def avaliar_modelos(df_sarimax: pd.DataFrame, df_prophet: pd.DataFrame, df_decomp: pd.DataFrame, df_comb:pd.DataFrame) -> tuple:
    """
    Padroniza os dataframes de entrada, calcula o Score customizado
    e determina o melhor modelo por combinação de 'uf' e 'id_bu'.
    """
    # 1. Cria cópias para evitar SettingWithCopyWarning
    sarimax = df_sarimax.copy()
    prophet = df_prophet.copy()
    decomp = df_decomp.copy()
    comb = df_comb.copy()
    
    # 2. Padroniza o nome das colunas para minúsculo
    sarimax.columns = sarimax.columns.str.lower()
    prophet.columns = prophet.columns.str.lower()
    decomp.columns = decomp.columns.str.lower()
    comb.columns = comb.columns.str.lower()
    
    # 3. Adiciona a identificação do modelo correspondente
    sarimax['modelo'] = 'Sarimax'
    prophet['modelo'] = 'Prophet'
    decomp['modelo'] = 'Decomposição'
    # O comb modelo vai ser a coluna 'Modelo' do df comb que tem o nome dos modelos combinados
    comb['modelo'] = comb['modelo'] 

    
    # 4. Trata a ausência da coluna 'wpe' no modelo de Decomposição (temporário ajustar depois que subir a coluna no df)
    if 'wpe' not in decomp.columns:
        print("[AVISO] Coluna 'WPE' não encontrada no modelo Decomposição. "
              "Assumindo WPE = 0 (sem viés) para o cálculo.")
        decomp['wpe'] = 0.0

    # 5. Seleciona apenas as colunas necessárias para o consolidado
    colunas_foco = ['uf', 'id_bu', 'modelo', 'wape', 'wpe', 'r2']
    
    # 6. Consolida os dados de todos os modelos em um único DataFrame
    df_consolidado = pd.concat([
        sarimax[colunas_foco], 
        prophet[colunas_foco], 
        decomp[colunas_foco],
        comb[colunas_foco]
    ], ignore_index=True)
    
    # 7. Aplica a fórmula de Score: 6*(1 - WAPE) + 3*(1 - |WPE|) + 1*R²
    # Usamos .abs() para garantir o cálculo correto de |WPE|
    df_consolidado['score'] = (
        6 * (1 - df_consolidado['wape']) + 
        3 * (1 - df_consolidado['wpe'].abs()) + 
        1 * df_consolidado['r2']
    )
    
    # 8. Identifica o melhor modelo para cada par de (uf, id_bu) baseado no maior Score
    # O idxmax() localiza o índice do maior valor dentro de cada grupo
    idx_melhores = df_consolidado.groupby(['uf', 'id_bu'])['score'].idxmax()
    df_melhores_modelos = df_consolidado.loc[idx_melhores].sort_values(by=['uf', 'id_bu']).reset_index(drop=True)
    
    return df_consolidado, df_melhores_modelos