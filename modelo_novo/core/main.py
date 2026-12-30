import os
import sys
import pandas as pd
import numpy as np
import warnings
from datetime import datetime
from dotenv import load_dotenv, find_dotenv
from sqlalchemy import text
from fastapi import FastAPI, HTTPException
import uvicorn

# Desabilitar warnings para uma visualização mais limpa
warnings.filterwarnings('ignore')
load_dotenv(find_dotenv())

# --- CONFIGURAÇÃO DE CAMINHOS ---
try:
    DIRETORIO_RAIZ_POR_AREA = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
except NameError:
    DIRETORIO_RAIZ_POR_AREA = os.path.abspath(os.path.join(os.getcwd(), '..'))

if DIRETORIO_RAIZ_POR_AREA not in sys.path:
    sys.path.append(DIRETORIO_RAIZ_POR_AREA)

# Imports internos (agora que o path está configurado)
from modelo_novo.core.executar_modelos import executar_modelos
from modelo_novo.core.utils.postgree.querys_resultado_modelos import *
from modelo_novo.core.utils.postgree.query_subida_modelo import *
from modelo_novo.core.utils.functions.avaliacao import avaliar_modelos
from modelo_novo.core.utils.functions.avaliadores_estatisticos import *
from modelo_novo.core.utils.functions.fa_realizado import calcular_fa_realizado, fa_geral, fa_por_horizonte
from modelo_novo.conexao_banco import (
    NOVO, conexao, tabela, log_modo, modo_leitura, validar_configuracao,
    falhas_novo, limpar_falhas_novo, reconciliar_novo,
)

# Inicializa a aplicação FastAPI
app = FastAPI(
    title="API de Previsão de Calendários",
    description="Executa o pipeline de ML e salva os resultados no banco de dados.",
    version="1.0.0"
)

# As 20 tabelas que o projeto grava (5 scripts de modelo + este main).
TABELAS_SAIDA = [
    'sarimax_resultados_metricas', 'sarimax_resultados_previsoes', 'sarimax_previsoes_calendario',
    'decomposicao_resultados_metricas', 'decomposicao_resultados_previsoes', 'decomposicao_previsoes_calendario',
    'prophet_resultados_metricas', 'prophet_resultados_previsoes', 'prophet_previsoes_calendario',
    'proporcao_area_uf_bu',
    'combinado_resultados_metricas', 'combinado_resultados_previsoes', 'combinado_previsoes_calendario',
    'previsao_calendarios_carregados_novo_modelo',
    'comparacao_resultados_previsao_calendarios', 'comparacao_resultados_previsao_calendarios_uf_bu',
    'comparacao_resultados_previsao_calendarios_dia_semana', 'comparacao_resultados_previsao_calendarios_feriado',
    'wape_wpe_geral', 'fa_realizado_horizonte',
]
# data_rodagem gravada com hora ('%Y-%m-%d %H:%M:%S', SARIMAX/model_config/model_v1.py:117)
TABELAS_RODAGEM_COM_HORA = {'sarimax_resultados_metricas'}
# Janela da reconciliação legado -> novo em DB_ESCRITA=ambos (dias para trás, além de hoje)
RECONCILIAR_DIAS_PADRAO = 7


# Histórico mínimo que os modelos exigem do banco de leitura (a série começa em 2024-01-01).
COBERTURA_INICIO_MAXIMO = pd.Timestamp('2024-01-31')
COBERTURA_ATRASO_MAXIMO_DIAS = 2


class FalhaSoNoBancoNovo(RuntimeError):
    """DB_ESCRITA=ambos: o legado foi gravado por inteiro, mas o banco novo falhou."""


def checar_cobertura_leitura(data_rodagem):
    """
    Pré-checagem quando DB_LEITURA=novo: o banco de leitura precisa ter
    o histórico desde o começo de 2024 e estar em dia. Sem isso o modelo rodaria com poucos
    pontos de série e publicaria lixo sem erro ("plano vazio sem erro").
    """
    consulta = text(f"""
        select min(data)::date as inicio, max(data)::date as fim
        from {tabela('alocacao', 'conversoes_app_events_full', 'leitura')}
        where evento = 'calendario_carregado'
    """)
    with conexao('leitura').connect() as conn:
        cobertura = conn.execute(consulta).mappings().first()
    inicio, fim = cobertura['inicio'], cobertura['fim']
    limite_fim = pd.Timestamp(data_rodagem) - pd.Timedelta(days=COBERTURA_ATRASO_MAXIMO_DIAS)
    if inicio is None or pd.Timestamp(inicio) > COBERTURA_INICIO_MAXIMO or pd.Timestamp(fim) < limite_fim:
        raise RuntimeError(
            f"DB_LEITURA=novo sem cobertura suficiente em conversoes_app_events_full "
            f"(tem {inicio} a {fim}; precisa começar até {COBERTURA_INICIO_MAXIMO.date()} e ir até "
            f"pelo menos {limite_fim.date()}). Rodada abortada antes de rodar os modelos."
        )
    print(f"[banco] cobertura de leitura OK: {inicio} a {fim}")


def ler_resultados_modelos(data_rodagem):
    """Relê o que os modelos acabaram de gravar. Sempre no banco de controle."""
    engine = conexao('controle')
    consultas = {
        'sarimax_metricas': metricas_sarimax,
        'sarimax_calendarios': calendarios_previstos_sarimax,
        'prophet_metricas': metricas_prophet,
        'prophet_calendarios': calendarios_previstos_prophet,
        'decomposicao_metricas': metricas_decomposicao,
        'decomposicao_calendarios': calendarios_previstos_decomposicao,
        'combinado_metricas': metricas_combinado,
        'combinado_calendarios': calendarios_previstos_combinado,
        'proporcao_area_uf_bu': proporcao_area_ufs_bu,
        'resultados_previsao_combinado': resultado_previsao_combinado,
        'resultados_previsao_sarimax': resultado_previsao_sarimax,
        'resultados_previsao_prophet': resultado_previsao_prophet,
        'resultados_previsao_decomposicao': resultado_previsao_decomposicao,
    }
    return {nome: pd.read_sql_query(consulta(data_rodagem), engine) for nome, consulta in consultas.items()}


def ler_previsoes_publicadas(data_rodagem):
    """Previsões já publicadas (rodagens anteriores) para o FA realizado. Banco de controle."""
    consulta = text(f"""
        select left(data_rodagem::text, 10)::date as rodagem,
               data::date                         as data,
               id_bu,
               id_area,
               acessos_previstos
        from {tabela('alocacao', 'previsao_calendarios_carregados_novo_modelo', 'controle')}
        where left(data_rodagem::text, 10)::date >= :inicio_rodagem
          and data::date >= :inicio
          and data::date <  :fim
    """)
    fim = pd.Timestamp(data_rodagem).date()
    parametros = {
        'inicio_rodagem': (pd.Timestamp(data_rodagem) - pd.Timedelta(days=121)).date(),
        'inicio': (pd.Timestamp(data_rodagem) - pd.Timedelta(days=60)).date(),
        'fim': fim,
    }
    return pd.read_sql_query(consulta, conexao('controle'), params=parametros)

def filtrar_janela_teste(df, nome_modelo, data_rodagem, dias_teste=60):
    """
    Mantém apenas a janela de teste comum a todos os modelos, [D-60, D-1] a partir
    da data de rodagem, e avisa se algum modelo veio com dias fora ou faltando.
    """
    data_fim = pd.Timestamp(data_rodagem) - pd.Timedelta(days=1)
    data_inicio = data_fim - pd.Timedelta(days=dias_teste - 1)

    df = df.copy()
    df['data'] = pd.to_datetime(df['data'])

    fora_da_janela = ~df['data'].between(data_inicio, data_fim)
    if fora_da_janela.any():
        print(f"[AVISO] {nome_modelo}: {fora_da_janela.sum()} linha(s) fora da janela de teste "
              f"{data_inicio.date()} a {data_fim.date()} foram descartadas.")
    df = df[~fora_da_janela]

    dias_por_serie = df.groupby(['uf', 'id_bu'])['data'].nunique()
    series_incompletas = dias_por_serie[dias_por_serie < dias_teste]
    if not series_incompletas.empty:
        print(f"[AVISO] {nome_modelo}: séries com menos de {dias_teste} dias de teste:\n{series_incompletas}")

    return df

@app.post("/executar-previsao")
def rodar_pipeline_previsao():
    """
    Endpoint que aciona a execução dos modelos e o processamento de dados.
    """
    try:
        # 0. Modo do switch (DB_LEITURA / DB_ESCRITA): valida antes de qualquer trabalho
        validar_configuracao()
        log_modo("executar-previsao")
        limpar_falhas_novo()

        data_rodagem = datetime.now().date()
        print(f'Rodando o modelo para a data: {data_rodagem}')

        if modo_leitura() == NOVO:
            checar_cobertura_leitura(data_rodagem)

        # 1. Ativar os modelos
        print("Executando modelos primários...")
        scripts_falha_novo = executar_modelos()

        # 2. e 3. Consultar resultados (releitura no banco de controle)
        print("Coletando métricas e previsões no banco de dados...")
        resultados = ler_resultados_modelos(data_rodagem)
        sarimax_metricas = resultados['sarimax_metricas']
        sarimax_calendarios = resultados['sarimax_calendarios']
        prophet_metricas = resultados['prophet_metricas']
        prophet_calendarios = resultados['prophet_calendarios']
        decomposicao_metricas = resultados['decomposicao_metricas']
        decomposicao_calendarios = resultados['decomposicao_calendarios']
        combinado_metricas = resultados['combinado_metricas']
        combinado_calendarios = resultados['combinado_calendarios']

        proporcao_area_uf_bu = resultados['proporcao_area_uf_bu']
        resultados_previsao_combinado = resultados['resultados_previsao_combinado']
        resultados_previsao_sarimax = resultados['resultados_previsao_sarimax']
        resultados_previsao_prophet = resultados['resultados_previsao_prophet']
        resultados_previsao_decomposicao = resultados['resultados_previsao_decomposicao']

        # 4. Avaliando os modelos
        df_todos_resultados, df_ranking_final = avaliar_modelos(
            sarimax_metricas, prophet_metricas, decomposicao_metricas, combinado_metricas
        )

        print("\n--- MELHORES MODELOS POR UF E ID_BU ---")
        print(df_ranking_final[['uf', 'id_bu', 'modelo', 'score', 'wape', 'wpe', 'r2']])

        # 5. Ajuste de Previsões
        combinado_previsoes = combinado_calendarios[['data','uf','id_bu','acessos_previstos']].copy()
        combinado_previsoes['modelo'] = 'Combinação'

        prophet_previsoes = prophet_calendarios[['data','uf','id_bu','acessos_previstos']].copy()
        prophet_previsoes['modelo'] = 'Prophet'

        sarimax_previsoes = sarimax_calendarios[['data','uf','id_bu','acessos_previstos']].copy()
        sarimax_previsoes['modelo'] = 'Sarimax'

        decomposicao_previsoes = decomposicao_calendarios[['data','uf','id_bu','acessos_previstos']].copy()
        decomposicao_previsoes['modelo'] = 'Decomposição'

        # 6. Ajuste de Testes
        resultados_combinado = resultados_previsao_combinado[['data','uf','id_bu','melhor_previsao','acessos_reais']].rename(columns={'melhor_previsao': 'acessos_previstos'})
        resultados_sarimax = resultados_previsao_sarimax[['data','uf','id_bu','acessos_previstos','acessos_reais']]
        resultados_decomposicao = resultados_previsao_decomposicao[['data','uf','id_bu','acessos_previstos','acessos_reais']]
        resultados_prophet = resultados_previsao_prophet[['data','uf','id_bu','acessos_previstos','acessos_reais']]

        # Todos os modelos avaliados na mesma janela de teste
        resultados_combinado = filtrar_janela_teste(resultados_combinado, 'Combinação', data_rodagem)
        resultados_sarimax = filtrar_janela_teste(resultados_sarimax, 'Sarimax', data_rodagem)
        resultados_decomposicao = filtrar_janela_teste(resultados_decomposicao, 'Decomposição', data_rodagem)
        resultados_prophet = filtrar_janela_teste(resultados_prophet, 'Prophet', data_rodagem)

        resultados_combinado['modelo'] = 'Combinação'
        resultados_sarimax['modelo'] = 'Sarimax'
        resultados_decomposicao['modelo'] = 'Decomposição'
        resultados_prophet['modelo'] = 'Prophet'

        # 7. Consolidação e Cruzamentos
        df_todas_previsoes = pd.concat([combinado_previsoes, prophet_previsoes, sarimax_previsoes, decomposicao_previsoes], ignore_index=True)
        
        df_ranking_final_2 = df_ranking_final.copy()

        # Localiza as linhas onde a coluna 'modelo' começa com 'Modelo' e altera o valor da célula inteira para 'Combinação'
        df_ranking_final_2.loc[df_ranking_final_2['modelo'].str.startswith('Modelo', na=False), 'modelo'] = 'Combinação'
        
        
        df_previsoes_campeas = pd.merge(df_todas_previsoes, df_ranking_final_2[['uf', 'id_bu', 'modelo']], on=['uf', 'id_bu', 'modelo'], how='inner').sort_values(by=['uf', 'id_bu', 'data']).reset_index(drop=True)

        df_todos_resultados = pd.concat([resultados_combinado, resultados_prophet, resultados_sarimax, resultados_decomposicao], ignore_index=True)
        df_resultados_campeas = pd.merge(df_todos_resultados, df_ranking_final_2[['uf', 'id_bu', 'modelo']], on=['uf', 'id_bu', 'modelo'], how='inner').sort_values(by=['uf', 'id_bu', 'data']).reset_index(drop=True)
        
        # Acesso não pode ser negativo. Os modelos já limitam em 0; aqui é a última barreira
        # antes de publicar, com aviso para rastrear qual modelo deixou passar.
        for nome, df_prev in [('previsões campeãs', df_previsoes_campeas), ('testes campeões', df_resultados_campeas)]:
            negativos = df_prev[df_prev['acessos_previstos'] < 0]
            if not negativos.empty:
                print(f"[AVISO] {len(negativos)} {nome} negativas, limitadas em 0 "
                      f"(modelos: {sorted(negativos['modelo'].unique())}).")
            df_prev['acessos_previstos'] = df_prev['acessos_previstos'].clip(lower=0)

        # 8. Alocação
        df_alocacao = pd.merge(df_previsoes_campeas, proporcao_area_uf_bu[['uf', 'id_bu', 'id_area', 'prop_acessos']], on=['uf', 'id_bu'], how='inner')
        df_alocacao['acessos_previstos'] = df_alocacao['acessos_previstos'] * df_alocacao['prop_acessos']
        
        df_previsoes_area = df_alocacao[['data', 'id_bu', 'id_area', 'acessos_previstos']].copy().sort_values(by=['data', 'id_bu', 'id_area']).reset_index(drop=True)
        df_previsoes_area['data'] = pd.to_datetime(df_previsoes_area['data'], format='mixed').dt.date

        # 9. Testes de Área
        df_teste_areas = pd.merge(df_resultados_campeas, proporcao_area_uf_bu[['uf', 'id_bu', 'id_area', 'prop_acessos']], on=['uf', 'id_bu'], how='inner')
        df_teste_areas['acessos_previstos'] = df_teste_areas['acessos_previstos'] * df_teste_areas['prop_acessos']
        
        df_resultados_area = df_teste_areas[['data', 'id_bu', 'id_area', 'acessos_previstos']].copy().sort_values(by=['data', 'id_bu', 'id_area']).reset_index(drop=True)
        df_resultados_area['data'] = pd.to_datetime(df_resultados_area['data'], format='mixed').dt.date

        # 10. Comparação com Acessos Reais
        acessos_area_id_bu_df = pd.read_sql_query(acessos_id_area_bu(), conexao('leitura'))
        acessos_reais = acessos_area_id_bu_df[['data', 'id_area', 'id_bu', 'acessos']]
        
        comparacao_resultados = pd.merge(df_resultados_area, acessos_reais, on=['data', 'id_area', 'id_bu'], how='inner')

        # Imputar data de rodagem
        df_previsoes_area['data_rodagem'] = data_rodagem
        comparacao_resultados['data_rodagem'] = data_rodagem

        # Calculo dos indicadores estratificados
        df_todos_resultados_analises = df_todos_resultados.copy()
        # Pegando o dataframe de feriados para colocar isso na tabela da previsao final
        diretorio_atual = os.path.dirname(os.path.abspath(__file__))

        # Montando o caminho correto até o CSV
        caminho_csv_feriados = os.path.join(diretorio_atual, 'utils', 'Calendario_Feriados', 'feriados.csv')

        # Lendo o DataFrame
        df_feriados = pd.read_csv(caminho_csv_feriados, delimiter=';')

        # colocando todas as colunas em minúsculo para evitar problemas de merge
        df_feriados.columns = df_feriados.columns.str.lower()

        df_feriados['data'] = pd.to_datetime(df_feriados['data'], format='%d/%m/%Y')

        # Adicionando à comparação dos resultados se a data é feriado ou não

        df_todos_resultados_analises['data'] = pd.to_datetime(df_todos_resultados_analises['data'], format='mixed')

        df_todos_resultados_analises = pd.merge(
            df_todos_resultados_analises,
            df_feriados[['data', 'uf', 'feriado']],
            on=['data','uf'],
            how='left'
        )

        # Colocando 1 para feriado e 0 para dia normal
        df_todos_resultados_analises['feriado'] = df_todos_resultados_analises['feriado'].fillna(0).apply(lambda x: 0 if x == 0 else 1)

        # Colocando o dia da semana para análise
        df_todos_resultados_analises['dia_semana'] = pd.to_datetime(df_todos_resultados_analises['data']).dt.day_name()

        # Em brasileiro
        df_todos_resultados_analises['dia_semana'] = df_todos_resultados_analises['dia_semana'].replace({
            'Monday': 'Segunda-feira',
            'Tuesday': 'Terça-feira',
            'Wednesday': 'Quarta-feira',
            'Thursday': 'Quinta-feira',
            'Friday': 'Sexta-feira',
            'Saturday': 'Sábado',
            'Sunday': 'Domingo'
        })

        # Ajustando a categoria com a ordem correta dos dias da semana
        dias_semana_ordenados = ['Segunda-feira', 'Terça-feira', 'Quarta-feira', 'Quinta-feira', 'Sexta-feira', 'Sábado', 'Domingo']
        df_todos_resultados_analises['dia_semana'] = df_todos_resultados_analises['dia_semana'].astype('category')
        df_todos_resultados_analises['dia_semana'] = df_todos_resultados_analises['dia_semana'].cat.set_categories(dias_semana_ordenados, ordered=True)

        # Dropar colunas com Nan nos resultados
        df_todos_resultados_analises = df_todos_resultados_analises.dropna()

        # Calculando o WAPE, WPE por dias da semana

        # Fazendo a mesma coisa para se é feriado ou não, para ver se os modelos têm mais erro em feriados ou dias normais
        WAPE_WPE_R2_Modelo_Dia_Semana = df_todos_resultados_analises.groupby(['modelo', 'dia_semana']).apply(lambda x: pd.Series({
            'WAPE': calcular_wape(x['acessos_reais'], x['acessos_previstos']),
            'WPE': calcular_wpe(x['acessos_reais'], x['acessos_previstos']),
            'R2': calcular_r2(x['acessos_reais'], x['acessos_previstos'])
        })).reset_index()

        # Adicionando a data_rodagem para referência
        WAPE_WPE_R2_Modelo_Dia_Semana['data_rodagem'] = data_rodagem

        # Calculando o WAPE, WPE por feriado ou não feriado
        # Fazendo a mesma coisa para se é feriado ou não, para ver se os modelos têm mais erro em feriados ou dias normais
        WAPE_WPE_R2_Modelo_Feriado = df_todos_resultados_analises.groupby(['modelo', 'feriado']).apply(lambda x: pd.Series({
            'WAPE': calcular_wape(x['acessos_reais'], x['acessos_previstos']),
            'WPE': calcular_wpe(x['acessos_reais'], x['acessos_previstos']),
            'R2': calcular_r2(x['acessos_reais'], x['acessos_previstos'])
        })).reset_index()

        # Adicionando a data_rodagem para referência
        WAPE_WPE_R2_Modelo_Feriado['data_rodagem'] = data_rodagem

        # Calculando o WAPE, WPE por UF / BU
        WAPE_WPE_R2_Modelo_uf_bu = df_todos_resultados_analises.groupby(['modelo', 'uf','id_bu']).apply(lambda x: pd.Series({
            'WAPE': calcular_wape(x['acessos_reais'], x['acessos_previstos']),
            'WPE': calcular_wpe(x['acessos_reais'], x['acessos_previstos']),
            'R2': calcular_r2(x['acessos_reais'], x['acessos_previstos'])
        })).reset_index()

        # Adicionando a data_rodagem para referência
        WAPE_WPE_R2_Modelo_uf_bu['data_rodagem'] = data_rodagem

        # WAPE/WPE gerais: medidos FORA DA AMOSTRA.
        #
        # Antes vinham de 'comparacao_resultados', que e o backtest do modelo
        # campeao na janela [D-60, D-1] -- a MESMA janela usada para escolher o
        # campeao. Reportar o desempenho da amostra onde se escolheu o melhor
        # entre 7 candidatos infla o numero (vies do vencedor).
        #
        # Agora vem do FA realizado (mesma logica de alocacao.view_fa_realizado_area,
        # calculada em pandas por fa_realizado.py), que compara a previsao publicada
        # com o acesso que de fato aconteceu depois. Saiu da view porque ela junta
        # origem (DB_LEITURA) com saida do projeto (banco de controle).
        #
        # Cobre TODO o horizonte que o modelo entrega -- d+1 a d+60 -- sobre uma
        # janela de 60 datas-alvo. Nao e um recorte de horizonte: cada par
        # (data, area, h) e uma previsao distinta e todas entram.
        df_fa_realizado = calcular_fa_realizado(ler_previsoes_publicadas(data_rodagem), acessos_area_id_bu_df)
        fa = fa_geral(df_fa_realizado, data_rodagem)

        wape_geral, wpe_geral = fa['wape_geral'], fa['wpe_geral']
        if wape_geral is None:
            print('[AVISO] Sem dados realizados na janela; WAPE/WPE gerais ficarao nulos.')
        else:
            print(f'WAPE/WPE gerais (realizado, d+1 a d+60, {fa["dias"]} datas-alvo): '
                  f'WAPE {wape_geral:.4f} | WPE {wpe_geral:.4f} | FA {1 - wape_geral:.1%}')

        wape_WPE_geral = pd.DataFrame({'wape_geral': [wape_geral], 'WPE_geral': [wpe_geral], 'data_rodagem': [data_rodagem]})

        # FA realizado por faixa de horizonte.
        #
        # O wape_geral acima usa h = 7, que descreve bem o complemento diario
        # (cada data e reprevista ate acontecer), mas nao a abertura de agenda
        # em D+60 -- e essa e a decisao cara, porque agenda aberta errado vira
        # ociosidade ou demanda represada.
        #
        fa_horizonte = fa_por_horizonte(df_fa_realizado, data_rodagem)
        fa_horizonte['fa'] = 1 - fa_horizonte['wape']
        fa_horizonte['data_rodagem'] = data_rodagem

        if fa_horizonte.empty:
            print('[AVISO] Sem dados realizados para o FA por faixa de horizonte.')
        else:
            print('FA realizado por faixa de horizonte (janela de 60 datas-alvo):')
            for _, linha in fa_horizonte.iterrows():
                print(f'  {linha["faixa_horizonte"]:<13} WAPE {linha["wape"]:.4f} | '
                      f'WPE {linha["wpe"]:.4f} | FA {linha["fa"]:.1%} '
                      f'({linha["datas_alvo"]} datas, {linha["pares"]:,} pares)')


        # 11. Exportação para o Banco
        print("\n" + "="*50)
        print("INICIANDO EXPORTAÇÃO PARA O BANCO DE DADOS...")
        print("="*50)

        tabelas = {
            'previsao_calendarios_carregados_novo_modelo': df_previsoes_area,
            'comparacao_resultados_previsao_calendarios': comparacao_resultados,
            'comparacao_resultados_previsao_calendarios_uf_bu': WAPE_WPE_R2_Modelo_uf_bu,
            'comparacao_resultados_previsao_calendarios_dia_semana': WAPE_WPE_R2_Modelo_Dia_Semana,
            'comparacao_resultados_previsao_calendarios_feriado': WAPE_WPE_R2_Modelo_Feriado,
            'wape_wpe_geral': wape_WPE_geral,
            'fa_realizado_horizonte': fa_horizonte
        }

        for nome_tabela, df_alvo in tabelas.items():
            subir_df_para_banco(
                df=df_alvo,
                nome_tabela=nome_tabela,
                data_rodagem=data_rodagem
            )

        # Reconciliação (só em DB_ESCRITA=ambos): copia do legado para o novo as rodagens
        # dos últimos dias que faltarem no novo (por exemplo, um dia em que o novo caiu).
        reconciliar_novo(TABELAS_SAIDA, data_rodagem,
                         int(os.getenv('RECONCILIAR_DIAS', RECONCILIAR_DIAS_PADRAO)),
                         TABELAS_RODAGEM_COM_HORA)

        # DB_ESCRITA=ambos: o legado foi gravado por inteiro; se o novo falhou em algum
        # passo, a rodada termina com erro dizendo o que ficou onde.
        tabelas_falha_novo = falhas_novo()
        if scripts_falha_novo or tabelas_falha_novo:
            raise FalhaSoNoBancoNovo(
                f"Legado gravado por inteiro para {data_rodagem}. Falhou no banco NOVO: "
                f"scripts={scripts_falha_novo or '-'}; tabelas do main={tabelas_falha_novo or '-'}. "
                f"Para repor só o novo, rode uma execução manual com DB_ESCRITA=novo."
            )

        print("\n" + "="*50)
        print("PIPELINE MODELO FINALIZADO!")
        print("="*50)
        return {"status": "sucesso", "mensagem": f"Pipeline finalizado com sucesso para a data {data_rodagem}"}

    except Exception as e:
        print(f"Erro durante a execução: {e}")
        # Retorna erro 500 caso algo quebre no meio do caminho
        raise HTTPException(status_code=500, detail=str(e))

# Bloco de execução local (não afeta o Cloud Run)
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8080, reload=True)