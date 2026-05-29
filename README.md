# 🏦 Financial Analytics Platform

> **Stack:** Python · PySpark · SQL Server · Databricks · Delta Lake  
> **Domínio:** Setor Financeiro — Banco de Varejo  
> **Perfil:** Analista de Dados Pleno  
> **Abordagem:** Análise exploratória, estatística descritiva e regras de negócio — sem Machine Learning

---

## 📌 Contexto

Como **analista de dados** de um banco de médio porte, fui chamado pelo gestor para transformar dados operacionais em **decisões de negócio concretas**. O objetivo não era construir modelos complexos, mas responder perguntas reais com análises claras, auditáveis e acionáveis.

> *"Não precisamos de rocket science — precisamos de respostas que o gerente comercial entenda e consiga usar amanhã cedo."*

---

## 🚨 Os 5 Problemas de Negócio

| # | Problema | Técnica Utilizada | Impacto Estimado |
|---|----------|-------------------|-----------------|
| 1 | **Churn silencioso** | Segmentação RFM (Recência × Frequência × Valor) | −R$ 12M/ano em receita |
| 2 | **PDD subestimado** | Régua de risco BACEN + Expected Loss (PD × LGD × EAD) | +R$ 8M em gap de provisão |
| 3 | **Fraude reativa** | Z-Score comportamental por cliente | R$ 3,5M em estornos |
| 4 | **Cross-sell massivo** | Análise de penetração e gap de carteira por segmento | Ticket 40% abaixo benchmark |
| 5 | **NPS em queda** | Decomposição por segmento/canal + matriz de impacto | −15 pts vs. concorrência |

---

## 🗂️ Estrutura do Projeto

```
financial-analytics/
├── 📁 data/
│   ├── generate_dataset.py      ← Geração do dataset sintético
│   ├── clients.csv              ← 2.000 clientes
│   ├── transactions.csv         ← ~60.000 transações (2022-2024)
│   ├── wallet.csv               ← Carteira de produtos
│   ├── credit_default.csv       ← Histórico de inadimplência (BACEN)
│   ├── nps.csv                  ← Pesquisas de satisfação
│   └── products.csv             ← Catálogo de produtos
│
├── 📁 notebooks/
│   ├── 01_setup_ingestion.py    ← Ingestão JDBC + Bronze→Silver + Data Quality
│   ├── 02_rfm_churn_crosssell.py← Segmentação RFM + gap de cross-sell
│   ├── 03_inadimplencia_fraude.py ← PDD BACEN + Z-Score de fraude
│   └── 04_nps_analysis.py       ← NPS por dimensão + matriz de impacto
│
├── 📁 sql/
│   └── financial_analytics_sql.sql ← 5 queries comentadas SQL Server/Databricks
│
└── 📄 README.md
```

---

## 🏗️ Arquitetura de Dados — Medallion

```
SQL Server (OLTP)
      │
      ▼  JDBC / Auto Loader
  ┌─────────┐    ┌─────────┐    ┌─────────┐
  │  BRONZE │ ─► │  SILVER │ ─► │  GOLD   │
  │  Raw    │    │ Cleaned │    │ Serving │
  └─────────┘    └─────────┘    └─────────┘
                                     │
              ┌──────────────────────┼──────────────────┐
              ▼                      ▼                   ▼
       CRM / CDP              Power BI             Alertas
  (crm_acoes_retencao)   (exec_dashboard)    (alertas_fraude)
```

---

## 📊 Técnicas e Conceitos Utilizados

### Python / PySpark
| Técnica | Onde é usada | Por que importa |
|---------|-------------|-----------------|
| **Window Functions** | `PARTITION BY`, `ORDER BY` no PySpark | Calcular recência e ranking sem loops |
| **Feature Engineering** | Criação de `score_band`, `age_group`, `amount_tier` | Enriquecer dados para análise |
| **Aggregations** | `groupBy().agg()` com múltiplas métricas | Base de todos os KPIs |
| **Data Quality checks** | Framework com `filter(~condition)` | Garantir confiabilidade do pipeline |

### SQL
| Técnica | Onde é usada | Por que importa |
|---------|-------------|-----------------|
| **CTEs encadeadas** | Segmentação RFM, visão 360° | Legibilidade e reuso de lógica |
| **Window Functions** | `LAG()`, `AVG() OVER`, `ROW_NUMBER()` | Tendências temporais e rankings |
| **Z-Score em SQL** | Detecção de anomalias | Fraude sem precisar de Python |
| **CASE WHEN** | Classificação de risco, tiers | Regras de negócio auditáveis |

### Metodologias de Negócio
| Metodologia | Aplicação | Referência |
|-------------|-----------|------------|
| **RFM** | Segmentação de churn/engajamento | Marketing analytics clássico |
| **BACEN Res. 2.682** | Classificação de risco de crédito | Regulação brasileira |
| **Expected Loss** | Priorização da régua de cobrança | Framework Basel III |
| **Z-Score comportamental** | Alerta de fraude por desvio individual | Estatística descritiva |
| **Matriz de Impacto** | Priorização de melhorias de NPS | Gestão de produto |

---

## 📈 Gold Tables Geradas

| Tabela Gold | Conteúdo | Consumidor |
|-------------|----------|-----------|
| `crm_acoes_retencao` | Perfil RFM + ação recomendada por cliente | CRM / Equipe Comercial |
| `regua_cobranca` | Expected Loss + etapa de cobrança por contrato | Equipe de Crédito |
| `alertas_fraude` | Transações com Z-Score > 2.5 + nível de alerta | Mesa de Prevenção |
| `nps_enriquecido` | NPS por segmento/canal com dimensões de análise | Produto / CX |
| `vw_cliente_360` | View unificada com todas as dimensões do cliente | Toda a organização |

---

## ⚙️ Como Executar no Databricks

### Pré-requisitos
- Databricks Runtime 13.x+
- Unity Catalog (ou adaptar para `hive_metastore`)
- SQL Server com driver JDBC na classpath do cluster
- Databricks Secrets configurado

### Setup Rápido

```bash
# 1. Clone o repositório
git clone https://github.com/seu-usuario/financial-analytics.git

# 2. Gere o dataset local
python data/generate_dataset.py

# 3. Faça upload para DBFS
databricks fs cp -r ./data dbfs:/FileStore/financial_analytics/

# 4. Execute os notebooks em ordem
# 01 → 02 → 03 → 04
```

### Secrets (SQL Server)
```bash
databricks secrets create-scope --scope financial-kv
databricks secrets put --scope financial-kv --key sqlserver-host
databricks secrets put --scope financial-kv --key sqlserver-db
databricks secrets put --scope financial-kv --key sqlserver-user
databricks secrets put --scope financial-kv --key sqlserver-pwd
```

---

## 🗃️ SQL Server — Queries Disponíveis

| # | Query | Técnicas Usadas |
|---|-------|-----------------|
| 1 | Segmentação RFM completa | CTEs encadeadas + CASE WHEN |
| 2 | Evolução mensal inadimplência | LAG(), média móvel, variação M-o-M |
| 3 | Detecção de anomalias (Z-Score) | AVG() + STDEV() + ROW_NUMBER() |
| 4 | View 360° do cliente | Multi-CTE + LEFT JOIN + COALESCE |
| 5 | Dashboard executivo com tendências | LAG() + cálculo de crescimento |

> ⚠️ Todas as queries têm comentários indicando as variações de sintaxe entre **SQL Server** e **Databricks SQL**.

---

## 🛠️ Tech Stack

```
Processamento   : PySpark 3.5 · Pandas · NumPy
Armazenamento   : Delta Lake (Bronze/Silver/Gold) · DBFS
Banco de dados  : SQL Server (fonte) via JDBC
Visualizações   : Matplotlib · Seaborn
Qualidade       : Framework de DQ customizado (filter + assert)
Segurança       : Databricks Secrets · Unity Catalog RBAC
```

---

## 📚 Referências

- [Databricks Delta Lake](https://docs.databricks.com/delta/index.html)
- [SQL Server JDBC no Databricks](https://docs.databricks.com/external-data/jdbc.html)
- [BACEN — Resolução 2.682 (Classificação de Risco)](https://www.bcb.gov.br)
- [Metodologia RFM — Harvard Business Review](https://hbr.org)

---

## 👤 Autor

**[Seu Nome]**  
Analista de Dados Pleno | Setor Financeiro  
[LinkedIn](https://linkedin.com/in/seu-perfil) · [GitHub](https://github.com/seu-usuario)

---

*Dataset 100% sintético gerado para fins de portfólio. Nenhum dado real foi utilizado.*
