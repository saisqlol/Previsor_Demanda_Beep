-- =============================================================================
-- FA realizado (fora da amostra) -- views de acompanhamento
-- =============================================================================
-- Por que existe:
--   alocacao.wape_wpe_geral mede o FA na janela [D-60, D-1], que e a MESMA
--   janela usada para escolher o modelo campeao. Escolher o melhor entre 7
--   candidatos numa amostra e reportar o desempenho dessa amostra infla o
--   numero (vies do vencedor).
--
-- O que estas views fazem:
--   Comparam a previsao publicada na rodagem D com o acesso que de fato
--   aconteceu, usando SO datas posteriores a D. Nao ha como vazar: na hora da
--   previsao o resultado ainda nao existia.
--
-- O que NAO fazem:
--   Nao alteram treino, selecao de campeao, horizonte nem os valores previstos.
--   Nenhuma tabela do pipeline e escrita ou modificada. E leitura pura.
--
-- FA = 1 - WAPE,  WAPE = soma(|previsto - real|) / soma(real)
-- =============================================================================


-- -----------------------------------------------------------------------------
-- 1) GRAO ATOMICO: area x dia x rodagem
--
-- ATENCAO ao agregar: cada data-alvo aparece uma vez por rodagem que a previu
-- (ate 61). Somar sem filtrar 'h' multiplica real e previsto. Sempre filtre
-- um horizonte (h = 7) ou uma rodagem.
-- -----------------------------------------------------------------------------
create or replace view alocacao.view_fa_realizado_area as
with reais as (
    select caef.data::date as data,
           case when tipo_produto = 'vaccines'     then 1
                when tipo_produto = 'laboratories' then 2
                else 0 end                          as id_bu,
           caef.id_area,
           h.uf,
           sum(clientes_distintos)                  as acessos
    from alocacao.conversoes_app_events_full caef
    left join last_mile.areas_de_atendimento ada on caef.id_area::text = ada.id_area
    left join dw.hubs h                          on caef.hub = h.hub
    where caef.tipo_produto <> '-'
      and caef.id_area is not null
      and ada.id_area  is not null
      and evento = 'calendario_carregado'
      and data between '2024-01-01' and current_date - interval '1 day'
    group by 1, 2, 3, 4
),
previsto as (
    -- left(...,10) porque data_rodagem e texto e algumas tabelas gravam com hora
    select left(data_rodagem::text, 10)::date as rodagem,
           data::date                         as data,
           id_bu,
           id_area,
           acessos_previstos
    from alocacao.previsao_calendarios_carregados_novo_modelo
)
select p.rodagem,
       p.data,
       (p.data - p.rodagem)                                     as h,
       r.uf,
       p.id_bu,
       p.id_area,
       p.acessos_previstos                                      as previsto,
       r.acessos                                                as real,
       abs(p.acessos_previstos - r.acessos)                     as erro_abs,
       -- FA da linha. Instavel em area de volume baixo (pode ficar negativo) e
       -- nulo quando o dia nao teve acesso. Para leitura, use os agregados.
       1 - abs(p.acessos_previstos - r.acessos) / nullif(r.acessos, 0) as fa_real
from previsto p
join reais r
  on r.data    = p.data
 and r.id_area = p.id_area
 and r.id_bu   = p.id_bu
where p.data > p.rodagem;


-- -----------------------------------------------------------------------------
-- 2) DIARIO -- horizonte fixo em 7 dias
-- -----------------------------------------------------------------------------
create or replace view alocacao.view_fa_realizado_dia as
select data,
       count(*)                                              as areas,
       round(sum(real)::numeric, 0)                          as real,
       round(sum(previsto)::numeric, 0)                      as previsto,
       round((1 - sum(erro_abs) / nullif(sum(real), 0))::numeric, 4) as fa_real
from alocacao.view_fa_realizado_area
where h = 7
group by data;


-- -----------------------------------------------------------------------------
-- 3) MENSAL -- agrega do grao atomico, nao a media dos FA diarios
--    (media de razao nao e a razao das somas)
-- -----------------------------------------------------------------------------
create or replace view alocacao.view_fa_realizado_mes as
select to_char(data, 'YYYY-MM')                              as mes,
       count(distinct data)                                  as dias,
       round(sum(real)::numeric, 0)                          as real,
       round(sum(previsto)::numeric, 0)                      as previsto,
       round((1 - sum(erro_abs) / nullif(sum(real), 0))::numeric, 4) as fa_real
from alocacao.view_fa_realizado_area
where h = 7
group by 1;


-- -----------------------------------------------------------------------------
-- 4) POR FAIXA DE HORIZONTE -- janela de 60 datas-alvo
--
-- O h = 7 descreve o complemento diario; a abertura de agenda em D+60 vive na
-- faixa d+31 a d+60, que e varios pontos pior. Um numero unico esconde a
-- diferenca entre as duas responsabilidades do modelo.
-- -----------------------------------------------------------------------------
create or replace view alocacao.view_fa_realizado_horizonte as
select case when h between  1 and  7 then 'd+1 a d+7'
            when h between  8 and 14 then 'd+8 a d+14'
            when h between 15 and 30 then 'd+15 a d+30'
            when h between 31 and 60 then 'd+31 a d+60'
       end                                                     as faixa_horizonte,
       min(h)                                                  as h_min,
       max(h)                                                  as h_max,
       count(*)                                                as pares,
       count(distinct data)                                    as datas_alvo,
       round(sum(real)::numeric, 0)                            as real,
       round(sum(previsto)::numeric, 0)                        as previsto,
       round((sum(erro_abs) / nullif(sum(real), 0))::numeric, 4)       as wape,
       round((1 - sum(erro_abs) / nullif(sum(real), 0))::numeric, 4)   as fa_real
from alocacao.view_fa_realizado_area
where data <  current_date
  and data >= current_date - 60
  and h between 1 and 60
group by 1;
