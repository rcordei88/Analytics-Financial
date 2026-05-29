/* ============================================================
   FINANCIAL ANALYTICS PLATFORM v2 — SQL Analítico
   SQL Server + Databricks SQL (variações comentadas)
   Técnicas: CTEs, Window Functions, Agregações, Pivoting
   ============================================================ */


/* ──────────────────────────────────────────────────────────────
   1. SEGMENTAÇÃO RFM — COMPLETA VIA SQL PURO
   Objetivo: classificar todos os clientes sem precisar de Python
   Técnica: CTEs encadeadas + CASE WHEN + NTILE
   ────────────────────────────────────────────────────────────── */

WITH
-- Passo 1: métricas brutas por cliente
metricas_rfm AS (
    SELECT
        t.client_id,
        DATEDIFF(DAY, MAX(t.tx_date), '2024-12-31')   AS recencia_dias,    -- SQL Server
     -- DATEDIFF('2024-12-31', MAX(t.tx_date))         AS recencia_dias,    -- Databricks SQL
        COUNT(CASE WHEN t.tx_date >= DATEADD(DAY,-90,'2024-12-31') THEN 1 END)
                                                       AS freq_90d,
        SUM(CASE WHEN t.tx_date >= DATEADD(DAY,-90,'2024-12-31') THEN t.amount ELSE 0 END)
                                                       AS volume_90d
    FROM financial.silver.transactions t
    GROUP BY t.client_id
),

-- Passo 2: scores individuais (1-4) por dimensão
scores AS (
    SELECT
        client_id,
        recencia_dias,
        freq_90d,
        volume_90d,

        CASE
            WHEN recencia_dias <= 15  THEN 4
            WHEN recencia_dias <= 30  THEN 3
            WHEN recencia_dias <= 60  THEN 2
            ELSE                           1
        END AS score_r,

        CASE
            WHEN freq_90d >= 15 THEN 4
            WHEN freq_90d >= 8  THEN 3
            WHEN freq_90d >= 3  THEN 2
            ELSE                     1
        END AS score_f,

        CASE
            WHEN volume_90d >= 10000 THEN 4
            WHEN volume_90d >= 3000  THEN 3
            WHEN volume_90d >= 500   THEN 2
            ELSE                          1
        END AS score_m
    FROM metricas_rfm
),

-- Passo 3: score ponderado e classificação final
rfm_final AS (
    SELECT
        s.*,
        ROUND(score_r * 0.40 + score_f * 0.35 + score_m * 0.25, 2)
                                            AS rfm_score,
        CASE
            WHEN (score_r * 0.40 + score_f * 0.35 + score_m * 0.25) >= 3.5
                THEN 'Champions'
            WHEN (score_r * 0.40 + score_f * 0.35 + score_m * 0.25) >= 3.0
                THEN 'Leais'
            WHEN score_r >= 3 AND score_f <= 2
                THEN 'Potencial'
            WHEN score_r <= 2 AND score_f >= 3
                THEN 'Em Risco'
            WHEN score_r = 1 AND score_f <= 2
                THEN 'Perdidos'
            ELSE 'Atencao'
        END                                 AS perfil_cliente
    FROM scores s
)

-- Resultado final enriquecido com dados cadastrais
SELECT
    r.*,
    c.segment,
    c.score_band,
    c.channel,
    w.qtd_produtos_ativos,
    CASE r.perfil_cliente
        WHEN 'Champions' THEN 'Programa de fidelidade — ambassador'
        WHEN 'Leais'     THEN 'Upgrade de produtos — CDB/Seguro'
        WHEN 'Potencial' THEN 'Campanha de ativacao — desconto tarifa'
        WHEN 'Em Risco'  THEN 'Ligacao proativa + oferta de retencao'
        WHEN 'Perdidos'  THEN 'Win-back + isencao 3 meses'
        ELSE                  'E-mail de engajamento'
    END                                     AS acao_recomendada

FROM rfm_final r
JOIN financial.silver.clients c ON r.client_id = c.client_id
LEFT JOIN (
    SELECT client_id, COUNT(product_id) AS qtd_produtos_ativos
    FROM financial.bronze.wallet
    WHERE status = 'Ativo'
    GROUP BY client_id
) w ON r.client_id = w.client_id
ORDER BY r.rfm_score ASC;   -- menor score = maior urgência de ação


/* ──────────────────────────────────────────────────────────────
   2. EVOLUÇÃO MENSAL DE INADIMPLÊNCIA — WINDOW FUNCTIONS
   Objetivo: ver tendência de atraso e variação mês a mês
   Técnica: LAG(), crescimento percentual, médias móveis
   ────────────────────────────────────────────────────────────── */

WITH base_mensal AS (
    SELECT
        FORMAT(ref_date, 'yyyy-MM')           AS mes,          -- SQL Server
     -- DATE_FORMAT(ref_date, 'yyyy-MM')       AS mes,          -- Databricks SQL
        segment,
        COUNT(*)                              AS total_contratos,
        SUM(CASE WHEN is_default = 1 THEN 1 ELSE 0 END)
                                              AS inadimplentes,
        SUM(installment)                      AS exposicao,
        SUM(pdd_provision)                    AS pdd_atual
    FROM financial.silver.credit_default d
    JOIN financial.silver.clients c ON d.client_id = c.client_id
    GROUP BY FORMAT(ref_date, 'yyyy-MM'), segment
),
com_taxa AS (
    SELECT
        *,
        CAST(inadimplentes AS FLOAT) / NULLIF(total_contratos, 0) * 100
                                              AS taxa_inadimplencia,
        LAG(inadimplentes) OVER
            (PARTITION BY segment ORDER BY mes) AS inadimplentes_mes_ant
    FROM base_mensal
),
com_variacao AS (
    SELECT
        *,
        ROUND(
            (inadimplentes - inadimplentes_mes_ant) * 100.0
            / NULLIF(inadimplentes_mes_ant, 0),
        1)                                    AS variacao_pct_mom,
        -- Média móvel 3 meses
        AVG(taxa_inadimplencia) OVER (
            PARTITION BY segment
            ORDER BY mes
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        )                                     AS media_movel_3m
    FROM com_taxa
)
SELECT
    mes,
    segment,
    total_contratos,
    inadimplentes,
    ROUND(taxa_inadimplencia, 2)              AS taxa_inadimplencia_pct,
    ROUND(variacao_pct_mom, 1)                AS variacao_mom_pct,
    ROUND(media_movel_3m, 2)                  AS media_movel_3m,
    exposicao,
    pdd_atual,
    CASE
        WHEN variacao_pct_mom > 10 THEN '🔴 Acelerando'
        WHEN variacao_pct_mom > 0  THEN '🟡 Crescendo'
        WHEN variacao_pct_mom < 0  THEN '🟢 Reduzindo'
        ELSE '⚪ Estável'
    END                                       AS tendencia
FROM com_variacao
ORDER BY mes DESC, taxa_inadimplencia DESC;


/* ──────────────────────────────────────────────────────────────
   3. DETECÇÃO DE TRANSAÇÕES ANÔMALAS — Z-SCORE EM SQL PURO
   Objetivo: identificar transações fora do padrão histórico
   Técnica: AVG() + STDEV() sobre janela histórica por cliente
   ────────────────────────────────────────────────────────────── */

WITH historico_cliente AS (
    -- Baseline: comportamento antes dos últimos 30 dias (dados limpos)
    SELECT
        client_id,
        AVG(amount)    AS media_historica,
        STDEV(amount)  AS desvio_padrao,
        COUNT(tx_id)   AS n_transacoes
    FROM financial.silver.transactions
    WHERE tx_date < DATEADD(DAY, -30, '2024-12-31')  -- SQL Server
 -- WHERE tx_date < DATE_SUB('2024-12-31', 30)        -- Databricks SQL
      AND is_fraud = 0
    GROUP BY client_id
    HAVING COUNT(tx_id) >= 5    -- mínimo histórico confiável
),
transacoes_recentes AS (
    -- Janela de análise: últimos 30 dias
    SELECT
        t.tx_id,
        t.client_id,
        t.tx_date,
        t.tx_type,
        t.channel,
        t.amount,
        t.is_fraud,
        h.media_historica,
        h.desvio_padrao,
        ROUND(
            (t.amount - h.media_historica) / NULLIF(h.desvio_padrao, 0),
        2)                                              AS z_score,
        ROUND(
            (t.amount - h.media_historica) / NULLIF(h.media_historica, 0.01) * 100,
        1)                                              AS variacao_percentual
    FROM financial.silver.transactions t
    JOIN historico_cliente h ON t.client_id = h.client_id
    WHERE t.tx_date >= DATEADD(DAY, -30, '2024-12-31')  -- SQL Server
)
SELECT
    tx_id,
    client_id,
    tx_date,
    tx_type,
    channel,
    ROUND(amount, 2)           AS valor_tx,
    ROUND(media_historica, 2)  AS media_cliente,
    z_score,
    variacao_percentual,
    is_fraud,
    CASE
        WHEN z_score > 4.0 THEN 'Critico   (Z > 4.0)'
        WHEN z_score > 3.0 THEN 'Alto      (Z 3.0-4.0)'
        WHEN z_score > 2.5 THEN 'Medio     (Z 2.5-3.0)'
        ELSE                    'Normal    (Z <= 2.5)'
    END                        AS nivel_alerta,
    -- Ranking dentro do cliente: 1 = transação mais anômala
    ROW_NUMBER() OVER (
        PARTITION BY client_id
        ORDER BY ABS(z_score) DESC
    )                          AS rank_anomalia_cliente
FROM transacoes_recentes
WHERE ABS(z_score) > 2.5
ORDER BY ABS(z_score) DESC;


/* ──────────────────────────────────────────────────────────────
   4. VIEW 360° DO CLIENTE — CTE COM MÚLTIPLAS FONTES
   Objetivo: visão unificada para CRM, app e gestores
   ────────────────────────────────────────────────────────────── */

CREATE OR REPLACE VIEW financial.gold.vw_cliente_360 AS
WITH
ultimas_tx AS (
    SELECT
        client_id,
        MAX(tx_date)                                    AS ultima_tx,
        COUNT(*)                                        AS tx_count_90d,
        SUM(amount)                                     AS volume_90d,
        AVG(amount)                                     AS ticket_medio,
        COUNT(DISTINCT tx_type)                         AS diversidade_tx,
        SUM(CASE WHEN channel = 'App' THEN 1 ELSE 0 END) AS tx_app,
        SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END)  AS flags_fraude
    FROM financial.silver.transactions
    WHERE tx_date >= DATEADD(DAY, -90, GETDATE())       -- SQL Server
 -- WHERE tx_date >= CURRENT_DATE - INTERVAL 90 DAYS    -- Databricks SQL
    GROUP BY client_id
),
carteira AS (
    SELECT
        w.client_id,
        COUNT(DISTINCT w.product_id)                    AS produtos_ativos,
        SUM(w.balance)                                  AS saldo_total,
        -- Concatena lista de produtos (variação de sintaxe):
        STRING_AGG(p.product_name, ' | ')               AS lista_produtos  -- SQL Server
     -- CONCAT_WS(' | ', COLLECT_LIST(p.product_name)) AS lista_produtos   -- Databricks SQL
    FROM financial.bronze.wallet w
    JOIN financial.bronze.products p ON w.product_id = p.product_id
    WHERE w.status = 'Ativo'
    GROUP BY w.client_id
),
credito AS (
    SELECT
        client_id,
        MAX(overdue_days)                               AS max_atraso_dias,
        SUM(pdd_provision)                              AS pdd_total,
        MAX(risk_tier)                                  AS pior_tier_risco
    FROM financial.silver.credit_default
    GROUP BY client_id
),
nps_cliente AS (
    SELECT
        client_id,
        AVG(CAST(nps_score AS FLOAT))                   AS nps_medio,
        MAX(survey_date)                                AS ultima_pesquisa,
        MAX(category)                                   AS ultima_categoria_nps
    FROM financial.bronze.nps
    GROUP BY client_id
)
SELECT
    c.client_id,
    c.segment,
    c.state,
    c.age,
    c.age_group,
    c.income_range,
    c.credit_score,
    c.score_band,
    c.channel                                           AS canal_preferido,
    c.onboarding_date,
    DATEDIFF(DAY, c.onboarding_date, GETDATE())         AS dias_como_cliente,  -- SQL Server

    -- Engajamento transacional
    COALESCE(t.tx_count_90d,  0)                        AS tx_count_90d,
    COALESCE(t.volume_90d,    0)                        AS volume_90d,
    COALESCE(t.ticket_medio,  0)                        AS ticket_medio,
    COALESCE(t.diversidade_tx,0)                        AS diversidade_tx,
    COALESCE(t.flags_fraude,  0)                        AS flags_fraude,
    t.ultima_tx,
    DATEDIFF(DAY, t.ultima_tx, GETDATE())               AS dias_sem_transacao, -- SQL Server

    -- Carteira de produtos
    COALESCE(ca.produtos_ativos, 0)                     AS produtos_ativos,
    COALESCE(ca.saldo_total, 0)                         AS saldo_total,
    ca.lista_produtos,

    -- Risco de crédito
    COALESCE(cr.max_atraso_dias, 0)                     AS max_atraso_dias,
    COALESCE(cr.pdd_total, 0)                           AS pdd_total,
    cr.pior_tier_risco,

    -- Satisfação
    n.nps_medio,
    n.ultima_categoria_nps,

    -- Status calculado de engajamento
    CASE
        WHEN DATEDIFF(DAY, t.ultima_tx, GETDATE()) > 60 THEN 'Inativo'
        WHEN ca.produtos_ativos <= 1                     THEN 'Baixo Engajamento'
        WHEN ca.produtos_ativos >= 4
         AND t.volume_90d > 5000                         THEN 'Alta Rentabilidade'
        ELSE 'Ativo Regular'
    END                                                 AS status_engajamento

FROM financial.silver.clients c
LEFT JOIN ultimas_tx  t  ON c.client_id = t.client_id
LEFT JOIN carteira    ca ON c.client_id = ca.client_id
LEFT JOIN credito     cr ON c.client_id = cr.client_id
LEFT JOIN nps_cliente n  ON c.client_id = n.client_id;


/* ──────────────────────────────────────────────────────────────
   5. DASHBOARD EXECUTIVO — KPIs COM COMPARATIVO MÊS ANTERIOR
   Objetivo: tabela de indicadores para relatório da diretoria
   Técnica: LAG() para variação M-o-M
   ────────────────────────────────────────────────────────────── */

WITH kpis_mensais AS (
    SELECT
        FORMAT(t.tx_date, 'yyyy-MM')                    AS mes,         -- SQL Server
        c.segment,
        COUNT(DISTINCT t.client_id)                     AS clientes_ativos,
        COUNT(t.tx_id)                                  AS total_transacoes,
        SUM(t.amount)                                   AS volume_total,
        AVG(t.amount)                                   AS ticket_medio,
        SUM(CASE WHEN t.is_fraud = 1 THEN t.amount ELSE 0 END)
                                                        AS valor_fraude,
        CAST(SUM(CASE WHEN t.is_fraud = 1 THEN 1 ELSE 0 END) AS FLOAT)
            / NULLIF(COUNT(*), 0) * 100                 AS taxa_fraude_pct
    FROM financial.silver.transactions t
    JOIN financial.silver.clients c ON t.client_id = c.client_id
    GROUP BY FORMAT(t.tx_date, 'yyyy-MM'), c.segment
),
com_lag AS (
    SELECT
        *,
        LAG(clientes_ativos) OVER (PARTITION BY segment ORDER BY mes)
                                                        AS clientes_mes_ant,
        LAG(volume_total)    OVER (PARTITION BY segment ORDER BY mes)
                                                        AS volume_mes_ant,
        LAG(taxa_fraude_pct) OVER (PARTITION BY segment ORDER BY mes)
                                                        AS fraude_mes_ant
    FROM kpis_mensais
)
SELECT
    mes,
    segment,
    clientes_ativos,
    ROUND(
        (clientes_ativos - clientes_mes_ant) * 100.0 / NULLIF(clientes_mes_ant, 0),
    1)                                                  AS var_clientes_pct,
    ROUND(volume_total / 1e6, 2)                        AS volume_mi,
    ROUND(
        (volume_total - volume_mes_ant) * 100.0 / NULLIF(volume_mes_ant, 0),
    1)                                                  AS var_volume_pct,
    ROUND(ticket_medio, 2)                              AS ticket_medio,
    ROUND(taxa_fraude_pct, 3)                           AS taxa_fraude_pct,
    ROUND(taxa_fraude_pct - COALESCE(fraude_mes_ant, taxa_fraude_pct), 3)
                                                        AS delta_fraude_pct,
    CASE
        WHEN (volume_total - volume_mes_ant) > 0 THEN '↗ Crescimento'
        WHEN (volume_total - volume_mes_ant) < 0 THEN '↘ Queda'
        ELSE '→ Estável'
    END                                                 AS tendencia_volume
FROM com_lag
ORDER BY mes DESC, volume_mi DESC;
