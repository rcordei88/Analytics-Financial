# Databricks notebook source
# MAGIC %md
# MAGIC # 🏦 Financial Analytics Platform
# MAGIC ## Notebook 01 — Setup, Ingestão & Qualidade de Dados
# MAGIC
# MAGIC **Stack:** Python · PySpark · SQL Server (JDBC) · Delta Lake
# MAGIC **Perfil:** Analista de Dados Pleno — sem Machine Learning
# MAGIC
# MAGIC ---
# MAGIC ### Os 5 Problemas de Negócio (abordagem analítica)
# MAGIC
# MAGIC | # | Problema | Técnica Utilizada |
# MAGIC |---|----------|-------------------|
# MAGIC | 1 | Churn silencioso | Segmentação RFM + score de engajamento por regras de negócio |
# MAGIC | 2 | Inadimplência & PDD subestimado | Régua de risco BACEN + cálculo de Expected Loss |
# MAGIC | 3 | Fraudes não detectadas | Z-score comportamental + regras estáticas |
# MAGIC | 4 | Cross-sell sem personalização | Análise de gap de carteira por perfil de cliente |
# MAGIC | 5 | NPS em queda | Decomposição por segmento, canal e tópico com priorização |

# COMMAND ----------
# MAGIC %md ## 1. Configuração do Ambiente

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import *
from pyspark.sql.window import Window
import pandas as pd
import numpy as np
from datetime import datetime

spark = SparkSession.builder.appName("FinancialAnalytics_v2").getOrCreate()
spark.conf.set("spark.sql.adaptive.enabled", "true")
spark.conf.set("spark.databricks.delta.optimizeWrite.enabled", "true")

print(f"Spark       : {spark.version}")
print(f"Iniciado em : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# COMMAND ----------
# MAGIC %md ## 2. Conexão com SQL Server via JDBC
# MAGIC
# MAGIC > **Boas práticas de segurança:** credenciais armazenadas no Databricks Secrets — jamais em plain text no código.

# COMMAND ----------

JDBC_URL = (
    "jdbc:sqlserver://{host}:1433;"
    "database={db};"
    "user={user};"
    "password={pwd};"
    "encrypt=true;trustServerCertificate=false;loginTimeout=30;"
).format(
    host = dbutils.secrets.get("financial-kv", "sqlserver-host"),
    db   = dbutils.secrets.get("financial-kv", "sqlserver-db"),
    user = dbutils.secrets.get("financial-kv", "sqlserver-user"),
    pwd  = dbutils.secrets.get("financial-kv", "sqlserver-pwd"),
)

JDBC_PROPS = {
    "driver":    "com.microsoft.sqlserver.jdbc.SQLServerDriver",
    "fetchsize": "50000",
}

def read_sql_table(table: str, partition_col: str = None, num_parts: int = 8):
    """
    Lê tabela do SQL Server com paralelismo opcional.
    partition_col: coluna inteira para dividir a leitura em paralelo.
    """
    reader = spark.read.format("jdbc").option("url", JDBC_URL)
    for k, v in JDBC_PROPS.items():
        reader = reader.option(k, v)
    if partition_col:
        bounds = (spark.read.format("jdbc")
            .option("url", JDBC_URL)
            .option("query", f"SELECT MIN({partition_col}), MAX({partition_col}) FROM {table}")
            .options(**JDBC_PROPS).load().collect()[0])
        reader = (reader
            .option("dbtable",         table)
            .option("partitionColumn", partition_col)
            .option("lowerBound",      bounds[0])
            .option("upperBound",      bounds[1])
            .option("numPartitions",   num_parts))
    else:
        reader = reader.option("dbtable", table)
    return reader.load()

# COMMAND ----------
# MAGIC %md ## 3. Ingestão dos Dados
# MAGIC
# MAGIC > Em **desenvolvimento**: leitura a partir de CSVs no DBFS.
# MAGIC > Em **produção**: substituir `ingest_csv(...)` por `read_sql_table("dbo.tabela")`.

# COMMAND ----------

BASE_PATH = "/FileStore/financial_analytics"

def ingest_csv(filename):
    return spark.read.csv(f"{BASE_PATH}/{filename}", header=True, inferSchema=True)

df_clients  = ingest_csv("clients.csv")
df_wallet   = ingest_csv("wallet.csv")
df_tx       = ingest_csv("transactions.csv")
df_default  = ingest_csv("credit_default.csv")
df_nps      = ingest_csv("nps.csv")
df_products = ingest_csv("products.csv")

for name, df in [("clients",df_clients), ("wallet",df_wallet),
                 ("transactions",df_tx), ("credit_default",df_default), ("nps",df_nps)]:
    print(f"  {name:<18}: {df.count():>8,} linhas | {len(df.columns)} colunas")

# COMMAND ----------
# MAGIC %md ## 4. Camada Bronze → Silver (Delta Lake)
# MAGIC
# MAGIC A arquitetura **Medallion** organiza os dados em três camadas:
# MAGIC - **Bronze:** dados brutos + metadados de ingestão
# MAGIC - **Silver:** dados tipados, deduplicados e com colunas derivadas
# MAGIC - **Gold:** tabelas prontas para consumo analítico e de negócio

# COMMAND ----------

CATALOG = "financial"

# ── Bronze ────────────────────────────────────────────────────────────────────
for name, df in [("clients",df_clients), ("wallet",df_wallet),
                 ("transactions",df_tx), ("credit_default",df_default),
                 ("nps",df_nps), ("products",df_products)]:
    (df.withColumn("_ingested_at", F.current_timestamp())
       .withColumn("_source", F.lit("csv_dev"))
       .write.format("delta").mode("overwrite")
       .option("overwriteSchema", "true")
       .saveAsTable(f"{CATALOG}.bronze.{name}"))
    print(f"✅ Bronze gravado: {CATALOG}.bronze.{name}")

# ── Silver: Clients ───────────────────────────────────────────────────────────
(df_clients
 .withColumn("onboarding_date", F.to_date("onboarding_date"))
 .withColumn("credit_score",    F.col("credit_score").cast(IntegerType()))
 # Classificação de risco pelo score de crédito
 .withColumn("score_band",
     F.when(F.col("credit_score") >= 800, "A - Excelente")
      .when(F.col("credit_score") >= 650, "B - Bom")
      .when(F.col("credit_score") >= 500, "C - Regular")
      .otherwise("D - Alto Risco"))
 # Faixa etária para análise demográfica
 .withColumn("age_group",
     F.when(F.col("age") < 30, "18-29")
      .when(F.col("age") < 45, "30-44")
      .when(F.col("age") < 60, "45-59")
      .otherwise("60+"))
 .dropDuplicates(["client_id"])
 .write.format("delta").mode("overwrite").option("overwriteSchema","true")
 .saveAsTable(f"{CATALOG}.silver.clients"))

# ── Silver: Transactions ──────────────────────────────────────────────────────
(df_tx
 .withColumn("tx_date",    F.to_date("tx_date"))
 .withColumn("amount",     F.col("amount").cast(DoubleType()))
 .withColumn("is_fraud",   F.col("is_fraud").cast(IntegerType()))
 .withColumn("year_month", F.date_format("tx_date", "yyyy-MM"))
 .withColumn("weekday",    F.dayofweek("tx_date"))
 # Faixa de valor para segmentação
 .withColumn("amount_tier",
     F.when(F.col("amount") < 100,   "Micro (<100)")
      .when(F.col("amount") < 1000,  "Pequena (100-1k)")
      .when(F.col("amount") < 10000, "Média (1k-10k)")
      .otherwise("Grande (>10k)"))
 .dropDuplicates(["tx_id"])
 .write.format("delta").mode("overwrite").option("overwriteSchema","true")
 .saveAsTable(f"{CATALOG}.silver.transactions"))

# ── Silver: Credit Default ────────────────────────────────────────────────────
(df_default
 .withColumn("ref_date",      F.to_date("ref_date"))
 .withColumn("overdue_days",  F.col("overdue_days").cast(IntegerType()))
 .withColumn("pdd_provision", F.col("pdd_provision").cast(DoubleType()))
 # Classificação BACEN por dias de atraso
 .withColumn("risk_tier",
     F.when(F.col("overdue_days") == 0,   "Normal")
      .when(F.col("overdue_days") <= 30,  "AA  (1-30d)")
      .when(F.col("overdue_days") <= 60,  "A   (31-60d)")
      .when(F.col("overdue_days") <= 90,  "B   (61-90d)")
      .when(F.col("overdue_days") <= 120, "C   (91-120d)")
      .when(F.col("overdue_days") <= 180, "D   (121-180d)")
      .otherwise("E   (>180d — write-off)"))
 .write.format("delta").mode("overwrite").option("overwriteSchema","true")
 .saveAsTable(f"{CATALOG}.silver.credit_default"))

print("\n✅ Silver: clients, transactions, credit_default gravados com sucesso.")

# COMMAND ----------
# MAGIC %md ## 5. Validações de Qualidade de Dados

# COMMAND ----------

def dq_check(df, tabela: str, regras: list) -> pd.DataFrame:
    """
    Executa checagens de qualidade e retorna um resumo por regra.
    Falhas < 1% = WARN; >= 1% = FAIL.
    """
    total = df.count()
    linhas = []
    for nome, condicao in regras:
        falhas = df.filter(~condicao).count()
        pct    = round(falhas / total * 100, 2)
        status = "✅ PASS" if pct == 0 else ("⚠️  WARN" if pct < 1 else "❌ FAIL")
        linhas.append({"tabela": tabela, "regra": nome,
                       "linhas_com_falha": falhas, "pct_falha": pct, "status": status})
    return pd.DataFrame(linhas)

df_cli_s = spark.table("financial.silver.clients")
df_tx_s  = spark.table("financial.silver.transactions")

resultado_dq = pd.concat([
    dq_check(df_cli_s, "silver.clients", [
        ("client_id não nulo",    F.col("client_id").isNotNull()),
        ("age entre 18-100",      F.col("age").between(18, 100)),
        ("credit_score 300-1000", F.col("credit_score").between(300, 1000)),
        ("segment não nulo",      F.col("segment").isNotNull()),
    ]),
    dq_check(df_tx_s, "silver.transactions", [
        ("tx_id não nulo",      F.col("tx_id").isNotNull()),
        ("amount > 0",          F.col("amount") > 0),
        ("data não nula",       F.col("tx_date").isNotNull()),
        ("status válido",       F.col("status").isin("Concluída","Bloqueada")),
    ]),
])

print("=" * 75)
print("  RELATÓRIO DE QUALIDADE DE DADOS")
print("=" * 75)
print(resultado_dq.to_string(index=False))

# Interrompe o pipeline se houver algum FAIL
fails = resultado_dq[resultado_dq["status"].str.contains("FAIL")]
if len(fails) > 0:
    raise Exception(f"❌ {len(fails)} regra(s) com FAIL — revisar dados antes de continuar.")
print("\n✅ Todos os checks passaram. Pipeline liberado para próximos notebooks.")
