# Previsor de Demanda

Pipeline de séries temporais que prevê, para os **próximos 60 dias**, quantos clientes vão carregar o calendário de agendamento em cada área de atendimento. A previsão serve para planejar a abertura de agendas: agenda demais vira ociosidade, agenda de menos vira demanda represada.

A cada rodada, o pipeline treina três modelos (SARIMAX, Decomposição Sazonal e Prophet), combina as previsões deles, escolhe o melhor candidato para cada **UF × unidade de negócio**, distribui o resultado entre as áreas e grava tudo em PostgreSQL.

> **Sobre os dados.** Este repositório não contém dados reais nem credenciais. **Todos os números dos exemplos são sintéticos**, gerados para demonstração, e não representam volumes nem desempenho reais.

## Sumário

1. [Visão geral](#1-visão-geral)
2. [Estrutura do repositório](#2-estrutura-do-repositório)
3. [Dados de entrada](#3-dados-de-entrada)
4. [Modelos](#4-modelos): [SARIMAX](#41-sarimax) · [Decomposição](#42-decomposição-sazonal) · [Prophet](#43-prophet) · [Por área](#44-por-área) · [Combinatório](#45-combinatório)
5. [Core e main](#5-core-e-main)
6. [Gravação no banco](#6-gravação-no-banco)
7. [Dados de saída](#7-dados-de-saída)
8. [Métricas](#8-métricas)
9. [Como executar](#9-como-executar)
10. [Testes](#10-testes)
11. [Segurança](#11-segurança)
12. [Limitações conhecidas](#12-limitações-conhecidas)

## 1. Visão geral

```mermaid
flowchart TD
    API["POST /executar-previsao<br/>core/main.py"] --> ORQ["core/executar_modelos.py"]
    BD[("PostgreSQL<br/>dados de origem")] --> S & D & P & A
    ORQ --> S["1. SARIMAX"] --> D["2. Decomposição"] --> P["3. Prophet"] --> A["4. Por área"] --> C["5. Combinatório"]
    C --> R["main relê os resultados<br/>e calcula o score"]
    R --> E["Escolhe o campeão<br/>por UF × BU"]
    E --> AL["Distribui entre as áreas"]
    AL --> OUT[("PostgreSQL<br/>tabelas de saída")]
```

| Termo | Significado |
|---|---|
| `acessos` | Clientes distintos que carregaram o calendário no dia. É a variável prevista |
| `id_bu` | Unidade de negócio: `1` = vacinas, `2` = laboratório |
| `uf` | Estado: `RJ`, `SP` ou `DF` |
| `id_area` | Área de atendimento, o nível mais fino da previsão |
| `data_rodagem` | Dia em que o pipeline rodou (**D**) |
| Janela de teste | `[D-60, D-1]`, igual para todos os modelos |
| Horizonte | Até `D+60`, contado a partir da rodagem |

São **6 séries** (3 UFs × 2 BUs). Os modelos trabalham nesse nível, em que o sinal é mais estável, e só depois o volume é dividido entre as áreas.

## 2. Estrutura do repositório

```text
.
├── Dockerfile
├── requirements.txt / constraints.txt   # dependências diretas / versões travadas
├── requirements-dev.txt                 # pytest e duckdb
├── .env.example                         # modelo de configuração, sem valores
└── modelo_novo/
    ├── conexao_banco.py                 # único ponto de conexão e gravação
    ├── core/
    │   ├── main.py                      # API e consolidação
    │   ├── executar_modelos.py          # roda os 5 scripts em sequência
    │   └── utils/                       # score, métricas, FA realizado, queries
    ├── SARIMAX/model_config/model_v1.py
    ├── Decomposicao/model_config/decomposicao_v2.py
    ├── PROPHET/model_config/model_v2.py
    ├── POR_AREA/model_config/model_v1.py
    ├── Modelo_Combinatorio/model_config/model_v1.py
    └── tests/
```

Cada pasta de modelo tem o próprio `utils/`, com query de origem, métricas, tratamento de outliers e calendário de feriados.

## 3. Dados de entrada

### 3.1 Eventos de acesso: `alocacao.conversoes_app_events_full`

É a fonte principal, com histórico a partir de 2024-01-01 e até D-1.

| data | tipo_produto | id_area | area | hub | evento | clientes_distintos |
|---|---|---|---|---|---|---|
| 2024-01-01 | vaccines | 101 | Area Exemplo 101 | HUB_RJ_01 | calendario_carregado | 376 |
| 2024-01-02 | vaccines | 101 | Area Exemplo 101 | HUB_RJ_01 | calendario_carregado | 354 |
| 2024-01-03 | vaccines | 101 | Area Exemplo 101 | HUB_RJ_01 | calendario_carregado | 326 |

Só entram linhas com `evento = 'calendario_carregado'`, `tipo_produto` diferente de `-` e área cadastrada. A query converte `vaccines` em `id_bu = 1` e `laboratories` em `id_bu = 2`.

### 3.2 Cadastros

| Tabela | Colunas usadas | Para quê |
|---|---|---|
| `dw.hubs` | `id_hub`, `hub`, `uf` | Descobrir a UF de cada hub |
| `last_mile.areas_de_atendimento` | `id_area` (texto) | Manter só áreas cadastradas |
| `dw.areas` | `id_area`, `nome_area`, `id_bu`, `id_hub`, `ativo` | Áreas ativas (combinatório) |
| `alocacao.previsao_calendarios_carregados` | `id_area`, `data`, `previsao_calendarios_carregados`, `data_hora` | Previsão do modelo anterior (LGBM), só lida pelo combinatório |

### 3.3 Feriados: `utils/Calendario_Feriados/feriados.csv`

```csv
Data;Dia da Semana;Feriado;UF
01/01/2023;domingo;Confraternização Universal;RJ
20/02/2023;segunda-feira;Carnaval;RJ
```

A Black Friday não está no CSV. Ela é calculada em `utils/functions/eventos.py`: a sexta-feira após a quarta quinta-feira de novembro, com janela **de sexta a segunda**.

### 3.4 Ajuste de 2024 (opcional): `PROPHET/utils/Beeps_2024.csv`

Histórico de visitas usado só pelo Prophet para corrigir dias de 2024 com registro incompleto de acessos. É dado interno e **não acompanha o repositório**. Sem o arquivo, o Prophet avisa no log e segue sem o ajuste. Formato: uma linha por visita, com a coluna `data`.

## 4. Modelos

SARIMAX, Decomposição e Prophet seguem o mesmo roteiro:

1. **Teste:** treinam com dados até D-61, preveem `[D-60, D-1]` e comparam com o real.
2. **Futuro:** treinam de novo com o histórico até o fim e preveem até D+60.
3. **Gravação:** cada um grava três tabelas: `*_resultados_metricas`, `*_resultados_previsoes` (teste) e `*_previsoes_calendario` (futuro).

Previsões negativas são sempre limitadas a zero.

### 4.1 SARIMAX

`modelo_novo/SARIMAX/model_config/model_v1.py`

Modelo autorregressivo com sazonalidade semanal (período 7) e variáveis externas.

1. Soma os acessos por data, UF e BU.
2. Aplica `log1p`, porque a oscilação cresce junto com o volume. No fim, desfaz com `expm1`.
3. Monta as variáveis externas. No teste: `is_feriado`, `is_inicio_mes` (dia ≤ 5), `is_fim_mes` (dia ≥ 28) e `is_black_friday`. No futuro: `is_feriado` e `is_black_friday`.
4. Testa de uma a três configurações por série (`grid_configs`) e fica com a de **menor AIC**.
5. Para o futuro, descarta os 3 últimos dias da extração, que podem estar incompletos, e calcula quantos passos faltam até D+60.

```python
grid_configs = {
    ('RJ', 1): [((1,0,0), (0,1,1,7)), ((1,0,1), (0,1,1,7)), ((1,0,0), (1,1,1,7))],
    ('DF', 1): [((1,0,0), (0,1,1,7))],
    # ... uma entrada por UF × BU
}
```

**Saída** (`sarimax_resultados_metricas`):

| uf | id_bu | melhor_ordem | melhor_ordem_sazonal | wape | mape | wpe | r2 | tipo_validacao | data_rodagem |
|---|---|---|---|---|---|---|---|---|---|
| RJ | 1 | (1, 0, 1) | (0, 1, 1, 7) | 0.0580 | 0.0568 | 0.0532 | 0.9466 | Corte Único (60d) | 2026-12-30 10:29:43 |
| RJ | 2 | (2, 0, 0) | (0, 1, 1, 7) | 0.0588 | 0.0534 | 0.0486 | 0.9457 | Corte Único (60d) | 2026-12-30 10:29:43 |

### 4.2 Decomposição Sazonal

`modelo_novo/Decomposicao/model_config/decomposicao_v2.py`

Separa a série em partes que se multiplicam, projeta só a tendência e remonta tudo:

```text
previsão = tendência × fator_mensal × fator_semanal × fator_feriado × fator_black_friday
```

| Componente | Como é calculado |
|---|---|
| Fator mensal | STL (período 12) sobre o log do total mensal, só com meses completos e com feriados e Black Friday mascarados |
| Fator semanal | Média do dia da semana ÷ média geral |
| Fator feriado | Média em feriados ÷ média em dias comuns, separando dia de semana e fim de semana |
| Fator Black Friday | Média do evento ÷ média das duas semanas anteriores. Vale 1 se não houver Black Friday no treino |
| Tendência | Média móvel de 30 dias + suavização exponencial de Holt amortecida |

Antes do treino, outliers são detectados por IQR (por série e dia da semana) e substituídos por interpolação. A Black Friday é preservada, porque é um pico real. Os dias 26 a 30 de dezembro contam como feriado e a Quarta-feira de Cinzas não. O treino usa até 730 dias. No teste, o pré-processamento é refeito só com dados até o corte, para não vazar informação do futuro.

**Saída** (`decomposicao_resultados_previsoes`, período de teste):

| data | uf | id_bu | acessos_previstos | acessos_reais | data_rodagem |
|---|---|---|---|---|---|
| 2026-10-31 | DF | 1 | 177.35 | 187 | 2026-12-30 |
| 2026-11-01 | DF | 1 | 115.48 | 121 | 2026-12-30 |

### 4.3 Prophet

`modelo_novo/PROPHET/model_config/model_v2.py`

Modelo aditivo da Meta, aqui com sazonalidade multiplicativa (anual e semanal) e feriados por UF.

1. Aplica o ajuste de 2024, se o arquivo existir.
2. Corta outliers nos limites do IQR (*clipping*), preservando a Black Friday.
3. Preenche com zero os dias sem registro.
4. Cria janelas de feriado: feriado na terça inclui a segunda, feriado na quinta inclui a sexta e feriados a partir de 25/12 se estendem por 7 dias.
5. Testa **60 combinações** de hiperparâmetros e escolhe a de menor WAPE somando as 6 séries.
6. Gera o teste e o futuro com os parâmetros vencedores.

| Hiperparâmetro | Valores testados |
|---|---|
| `changepoint_prior_scale` | 0.01, 0.05, 0.1, 0.25, 0.5 |
| `holidays_prior_scale` | 0.1, 1, 10 |
| `seasonality_prior_scale` | 0.01, 0.1, 1, 10 |

A escolha usa uma janela de **validação** separada, os 60 dias anteriores ao teste. Se os parâmetros fossem escolhidos pelo erro do teste, o Prophet entraria no ranking com vantagem indevida. É a etapa mais demorada: são 360 treinos só na busca.

**Saída** (`prophet_resultados_metricas`):

| uf | id_bu | n | wape | mape | r2 | wpe | data_rodagem |
|---|---|---|---|---|---|---|---|
| DF | 1 | 60 | 0.0859 | 0.08 | 0.8921 | 0.0822 | 2026-12-30 |
| RJ | 1 | 60 | 0.0976 | 0.10 | 0.8681 | 0.0973 | 2026-12-30 |

### 4.4 Por área

`modelo_novo/POR_AREA/model_config/model_v1.py`

Não prevê volume. Calcula **que fração** dos acessos de cada UF × BU pertence a cada área:

```text
prop_acessos = acessos da área nos últimos X dias ÷ acessos da UF × BU nos últimos X dias
```

O melhor X é escolhido por teste: para cada X em `5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 365`, calcula as proporções com dados até D-61, aplica sobre a previsão de teste do Prophet e mede o WAPE por área. O X de menor erro é usado para calcular as proporções finais com os dados mais recentes. Por isso esta etapa roda depois do Prophet.

**Saída** (`proporcao_area_uf_bu`). As proporções somam 1 dentro de cada UF × BU:

| id_bu | uf | id_area | prop_acessos | data_rodagem |
|---|---|---|---|---|
| 1 | RJ | 101 | 0.4980 | 2026-12-30 |
| 1 | RJ | 102 | 0.3011 | 2026-12-30 |
| 1 | RJ | 103 | 0.2010 | 2026-12-30 |

### 4.5 Combinatório

`modelo_novo/Modelo_Combinatorio/model_config/model_v1.py`

Tira a **média simples** das previsões, porque erros de modelos diferentes tendem a se compensar. Cada modelo tem uma letra:

| Letra | Modelo | Entra nas combinações? |
|---|---|---|
| A | LGBM (modelo anterior) | Não, só é carregado |
| B | Decomposição | Sim |
| C | SARIMAX | Sim |
| D | Prophet | Sim |

São quatro combinações: `Modelo BC`, `Modelo BD`, `Modelo CD` e `Modelo BCD`. O script:

1. Lê do banco as previsões que os três modelos gravaram na mesma rodada.
2. Junta tudo pela chave `(data, uf, id_bu)`, nunca pela posição da linha.
3. Calcula WAPE, WPE e R² de cada combinação no teste.
4. Escolhe a combinação de **menor WAPE** para cada UF × BU e a aplica de D+1 a D+60.

**Saída** (`combinado_resultados_metricas`):

| modelo | uf | id_bu | wape | wpe | r2 | data_rodagem |
|---|---|---|---|---|---|---|
| **Modelo BC** | RJ | 1 | **0.0550** | 0.0450 | 0.9554 | 2026-12-30 |
| Modelo BD | RJ | 1 | 0.0710 | 0.0670 | 0.9293 | 2026-12-30 |
| Modelo CD | RJ | 1 | 0.0769 | 0.0753 | 0.9135 | 2026-12-30 |
| Modelo BCD | RJ | 1 | 0.0662 | 0.0624 | 0.9367 | 2026-12-30 |

Neste exemplo, `Modelo BC` tem o menor WAPE e é o escolhido para RJ/vacinas.

## 5. Core e main

### 5.1 Orquestração: `core/executar_modelos.py`

Roda os cinco scripts **em sequência**, cada um em um subprocesso que herda as variáveis de ambiente. A ordem importa: *por área* depende do Prophet e o *combinatório* depende dos três modelos.

| Código de saída | Significado | O que acontece |
|---|---|---|
| `0` | Sucesso | Segue para o próximo |
| `3` | Gravou no banco legado e falhou só no novo | Segue, e a rodada termina com erro no fim |
| Outro | Falha do modelo | Interrompe a rodada, para não publicar resultado velho |

### 5.2 Consolidação: `core/main.py`

É uma API FastAPI com um único endpoint, `POST /executar-previsao`. A chamada é síncrona e só responde no fim da rodada. Etapas:

1. **Valida a configuração** do banco antes de qualquer trabalho.
2. **Executa os modelos.**
3. **Relê do banco** métricas, previsões e proporções da rodada.
4. **Calcula o score** dos 7 candidatos (3 modelos + 4 combinações) em cada UF × BU. O maior vence:

   ```text
   score = 6 × (1 − WAPE) + 3 × (1 − |WPE|) + 1 × R²
   ```

   O WAPE pesa mais por ser o erro total; o WPE penaliza viés; o R² mede a aderência ao formato da série. O máximo é 10.
5. **Garante a janela comum** de teste `[D-60, D-1]` e avisa se faltar algum dia.
6. **Filtra a previsão do campeão** e limita valores negativos a zero.
7. **Distribui por área:** `acessos da área = acessos previstos da UF × BU × prop_acessos`.
8. **Compara com o real** e calcula WAPE, WPE e R² por UF × BU, dia da semana e feriado.
9. **Calcula o FA realizado** ([seção 8](#8-métricas)).
10. **Grava** as sete tabelas finais.

**Exemplo da etapa 7:** se o campeão prevê 1.000 acessos para RJ/vacinas e a área 101 tem `prop_acessos = 0.50`, ela recebe 500.

Resposta de sucesso:

```json
{"status": "sucesso", "mensagem": "Pipeline finalizado com sucesso para a data 2026-12-30"}
```

Em caso de falha, a resposta é HTTP 500 com o motivo em `detail`.

## 6. Gravação no banco

Toda conexão e gravação passa por `modelo_novo/conexao_banco.py`. Os scripts chamam `subir_df_para_banco(df, nome_tabela, data_rodagem)`, que delega para `gravar()`:

```mermaid
flowchart TD
    G["gravar(df, tabela, data_rodagem)"] --> C["Adiciona data_rodagem, se faltar"]
    C --> X{"Já existe essa data_rodagem?"}
    X -- Sim --> I["Ignora: não duplica"]
    X -- Não --> DR{"DRY_RUN=1?"}
    DR -- Sim --> L["Só registra no log"]
    DR -- Não --> W["pandas.to_sql, if_exists='append'"]
```

- **Só acrescenta.** Cada rodada adiciona linhas e o histórico fica preservado. Nada é atualizado nem apagado.
- **Não duplica.** Se a `data_rodagem` já está na tabela, a gravação é ignorada. Para refazer uma rodada no mesmo dia, apague antes as linhas daquele dia **em todas as tabelas de saída**.
- **Erro para a rodada.** Falha de gravação levanta exceção.
- **Cada tabela é independente.** Não há uma transação única: se a rodada cair no meio, as tabelas já gravadas permanecem.
- **Criação de tabela.** No banco legado, a tabela é criada na primeira gravação. No novo, precisa existir antes.

### Switch de banco

Permite migrar de um PostgreSQL (`legado`) para outro (`novo`) sem mudar o código:

| Variável | Valores | Padrão | Controla |
|---|---|---|---|
| `DB_LEITURA` | `legado`, `novo` | `legado` | De onde vêm os dados de origem |
| `DB_ESCRITA` | `legado`, `ambos`, `novo` | `legado` | Onde as saídas são gravadas e relidas |
| `DB_NOVO_URL` | URL com `sslmode=require` | vazio | Conexão com o banco novo |
| `DRY_RUN` | `1` ou vazio | vazio | Executa sem gravar |
| `RECONCILIAR_DIAS` | inteiro ≥ 0 | `7` | Dias verificados na reconciliação |

Com `DB_ESCRITA=ambos`:

- O legado é gravado primeiro e continua sendo a fonte de verdade.
- Se o novo falhar, a rodada termina no legado e responde HTTP 500 listando o que faltou.
- No fim, a **reconciliação** copia para o novo as rodagens recentes que só existem no legado.
- O pipeline só grava no novo em tabelas registradas como suas em `alocacao._dono_escrita` (colunas `tabela` e `dono`, com `dono = 'previsor-demanda'`).

`DRY_RUN=1` só faz sentido se os modelos já gravaram no mesmo dia: o combinatório e o main releem do banco o que foi gravado antes.

## 7. Dados de saída

### 7.1 Tabela principal: `alocacao.previsao_calendarios_carregados_novo_modelo`

É a que os consumidores usam: uma linha por dia, BU e área.

| data | id_bu | id_area | acessos_previstos | data_rodagem |
|---|---|---|---|---|
| 2026-12-31 | 1 | 101 | 395.62 | 2026-12-30 |
| 2026-12-31 | 1 | 102 | 239.19 | 2026-12-30 |
| 2026-12-31 | 1 | 103 | 159.66 | 2026-12-30 |
| 2026-12-31 | 1 | 107 | 613.21 | 2026-12-30 |

### 7.2 Todas as tabelas

| Tabela (schema `alocacao`) | Conteúdo |
|---|---|
| `previsao_calendarios_carregados_novo_modelo` | **Previsão final por área** |
| `comparacao_resultados_previsao_calendarios` | Previsto × real por área, no teste |
| `comparacao_resultados_previsao_calendarios_uf_bu` | Métricas por modelo, UF e BU |
| `comparacao_resultados_previsao_calendarios_dia_semana` | Métricas por modelo e dia da semana |
| `comparacao_resultados_previsao_calendarios_feriado` | Métricas por modelo, feriado × dia comum |
| `wape_wpe_geral` | WAPE e WPE realizados da rodada |
| `fa_realizado_horizonte` | Acurácia realizada por antecedência |
| `{sarimax,decomposicao,prophet,combinado}_resultados_metricas` | Métricas de cada modelo |
| `{sarimax,decomposicao,prophet,combinado}_resultados_previsoes` | Previsto × real no teste |
| `{sarimax,decomposicao,prophet,combinado}_previsoes_calendario` | Previsão futura por UF × BU |
| `proporcao_area_uf_bu` | Fração de cada área |

Exemplo de `comparacao_resultados_previsao_calendarios`:

| data | id_bu | id_area | acessos_previstos | acessos | data_rodagem |
|---|---|---|---|---|---|
| 2026-10-31 | 1 | 101 | 209.95 | 242 | 2026-12-30 |
| 2026-10-31 | 1 | 102 | 126.93 | 130 | 2026-12-30 |
| 2026-10-31 | 1 | 103 | 84.73 | 80 | 2026-12-30 |

Exemplo de `fa_realizado_horizonte`:

| faixa_horizonte | h_min | h_max | pares | datas_alvo | wape | wpe | fa | data_rodagem |
|---|---|---|---|---|---|---|---|---|
| d+1 a d+7 | 1 | 7 | 1386 | 57 | 0.0500 | -0.0500 | 0.9500 | 2026-12-30 |
| d+31 a d+60 | 31 | 59 | 1782 | 29 | 0.0500 | -0.0500 | 0.9500 | 2026-12-30 |

O erro é idêntico nas faixas porque as rodadas anteriores deste exemplo foram simuladas com 5% a mais que o real. Com previsões de verdade, ele varia com a antecedência.

Cada modelo também salva cópias em CSV e JSON em `<MODELO>/model_results/`, pasta ignorada pelo git.

## 8. Métricas

| Métrica | Fórmula | Leitura |
|---|---|---|
| WAPE | `Σ|real − previsto| ÷ Σ real` | Erro total. Quanto menor, melhor |
| WPE | `Σ(real − previsto) ÷ Σ real`, com o erro de cada linha limitado a ±100% do real | Viés. Positivo = previu de menos |
| R² | Coeficiente de determinação | Aderência. Máximo 1 |
| FA | `1 − WAPE` | Acurácia da previsão |

**FA realizado.** O erro do campeão na janela de teste é otimista, porque foi nessa janela que ele venceu. Por isso, `wape_wpe_geral` e `fa_realizado_horizonte` comparam as previsões **publicadas em rodadas anteriores** com o que aconteceu depois, nos últimos 60 dias. O resultado também é aberto por antecedência: d+1 a d+7, d+8 a d+14, d+15 a d+30 e d+31 a d+60.

## 9. Como executar

Requisitos: Python 3.12 e um PostgreSQL com as tabelas da [seção 3](#3-dados-de-entrada).

```bash
python3.12 -m venv venv && source venv/bin/activate
pip install -r requirements.txt -c constraints.txt
cp .env.example .env      # preencha com as credenciais do seu ambiente
```

Em um banco vazio, crie antes a tabela principal. O main a consulta para calcular o FA realizado antes de gravar nela pela primeira vez:

```sql
CREATE SCHEMA IF NOT EXISTS alocacao;
CREATE TABLE alocacao.previsao_calendarios_carregados_novo_modelo (
    data date, id_bu bigint, id_area bigint,
    acessos_previstos double precision, data_rodagem date
);
```

Suba a API na raiz do repositório e dispare a rodada:

```bash
uvicorn modelo_novo.core.main:app --port 8080
curl -X POST http://localhost:8080/executar-previsao
```

Com Docker, passe as credenciais na execução; elas não entram na imagem:

```bash
docker build -t previsor-demanda .
docker run --env-file .env -p 8080:8080 previsor-demanda
```

Dentro do container, `localhost` é o próprio container: aponte `host` para o endereço do banco.

## 10. Testes

Não usam rede nem banco externo (SQLite, DuckDB e objetos falsos):

```bash
pip install -r requirements-dev.txt -c constraints.txt
pytest modelo_novo/tests
```

Cobrem o switch de banco, a idempotência, a reconciliação, a orquestração, os erros da API e a equivalência entre o FA realizado em pandas e a view SQL.

## 11. Segurança

- As credenciais vêm só de variáveis de ambiente. O `.env` é ignorado pelo git e pelo build do Docker.
- Em produção, use um gerenciador de segredos.
- Os logs mostram host e nome do banco, nunca usuário ou senha.
- **A API não tem autenticação própria.** Não a exponha na internet: publique atrás de IAM, gateway ou rede privada.
- Use um usuário de banco com o mínimo de permissão: leitura na origem e escrita só nas tabelas de saída.
- Não versione notebooks com saída, CSVs de resultado nem extrações do banco.

## 12. Limitações conhecidas

- **UFs fixas.** O código considera só RJ, SP e DF. Uma nova UF exige mudar os scripts.
- **Dois critérios de escolha.** O combinatório elege a combinação pelo menor WAPE e o main ranqueia pelo score. Se uma combinação vencer no main, a previsão publicada é a eleita pelo combinatório, que pode não ser a mesma.
- **Feriado estadual no SARIMAX.** A marcação usa só a data, então um feriado de uma UF vale para as três.
- **Áreas novas.** Uma área sem acessos na janela escolhida não recebe previsão.
- **Início do horizonte.** SARIMAX e combinatório começam em D+1; Decomposição e Prophet incluem também o próprio D.
