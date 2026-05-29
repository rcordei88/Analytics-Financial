# Databricks notebook source
# MAGIC %md
# MAGIC # 🏦 Financial Analytics — Problema 1
# MAGIC ## Notebook 02 — Análise de Churn por Segmentação RFM
# MAGIC
# MAGIC **Problema de negócio:**
# MAGIC > O banco perde ~18% dos clientes ao ano sem sinal antecipado.
# MAGIC > A equipe comercial só age depois que o cliente cancela.
# MAGIC
# MAGIC **Abordagem analítica (sem ML):**
# MAGIC > Utilizamos a metodologia **RFM** (Recência, Frequência, Valor Monetário),
# MAGIC > amplamente usada no mercado financeiro, para classificar cada cliente
# MAGIC > em um tier de engajamento com base em **regras de negócio claras e auditáveis**.
# MAGIC >
# MAGIC > Isso permite que qualquer gestor entenda e questione a lógica —
# MAGIC > diferente de um modelo de ML que é uma "caixa preta".

# COMMAND ----------
# MAGIC %md ## 1. Construção das Métricas RFM

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.window import Window
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

REF_DATE = "2024-12-31"   # data de corte da análise

df_tx  = spark.table("financial.silver.transactions")
df_cli = spark.table("financial.silver.clients")
df_wal = spark.table("financial.bronze.wallet")

# ── Recência: dias desde a última transação ───────────────────────────────────
recencia = (
    df_tx
    .groupBy("client_id")
    .agg(F.max("tx_date").alias("last_tx_date"))
    .withColumn("recencia_dias",
        F.datediff(F.lit(REF_DATE), F.col("last_tx_date")))
)

# ── Frequência: transações nos últimos 90 dias ────────────────────────────────
frequencia = (
    df_tx
    .filter(F.col("tx_date") >= F.date_sub(F.lit(REF_DATE), 90))
    .groupBy("client_id")
    .agg(
        F.count("tx_id")                                        .alias("freq_90d"),
        F.countDistinct("tx_type")                             .alias("diversidade_tx"),
        F.sum(F.when(F.col("channel") == "App", 1).otherwise(0)).alias("tx_app"),
    )
    .withColumn("pct_app",
        F.round(F.col("tx_app") / F.col("freq_90d"), 3))
)

# ── Monetário: volume transacionado nos últimos 90 dias ───────────────────────
monetario = (
    df_tx
    .filter(F.col("tx_date") >= F.date_sub(F.lit(REF_DATE), 90))
    .groupBy("client_id")
    .agg(
        F.sum("amount")  .alias("volume_90d"),
        F.avg("amount")  .alias("ticket_medio"),
    )
)

# ── Produtos ativos ───────────────────────────────────────────────────────────
produtos = (
    df_wal
    .filter(F.col("status") == "Ativo")
    .groupBy("client_id")
    .agg(F.count("product_id").alias("qtd_produtos_ativos"))
)

# ── Consolidação ──────────────────────────────────────────────────────────────
rfm = (
    df_cli.select("client_id","segment","age_group","score_band","churn","channel")
    .join(recencia,   "client_id", "left")
    .join(frequencia, "client_id", "left")
    .join(monetario,  "client_id", "left")
    .join(produtos,   "client_id", "left")
    .fillna({
        "recencia_dias":     999,
        "freq_90d":          0,
        "diversidade_tx":    0,
        "volume_90d":        0.0,
        "ticket_medio":      0.0,
        "qtd_produtos_ativos": 0,
        "pct_app":           0.0,
    })
)

rfm_pd = rfm.toPandas()
print(f"Base RFM: {len(rfm_pd):,} clientes")
print(rfm_pd[["recencia_dias","freq_90d","volume_90d","qtd_produtos_ativos"]].describe().round(1))

# COMMAND ----------
# MAGIC %md ## 2. Score de Engajamento — Regras de Negócio
# MAGIC
# MAGIC Cada dimensão RFM recebe uma nota de 1 a 4.
# MAGIC O score final é a média ponderada: **Recência (40%) + Frequência (35%) + Monetário (25%)**.
# MAGIC
# MAGIC Os thresholds foram definidos com base no comportamento real da base
# MAGIC e validados com o time comercial — são auditáveis e ajustáveis.

# COMMAND ----------

def score_recencia(dias):
    """Quanto mais recente, melhor."""
    if dias <= 15:  return 4
    if dias <= 30:  return 3
    if dias <= 60:  return 2
    return 1

def score_frequencia(qtd):
    """Quanto mais transações, mais engajado."""
    if qtd >= 15:  return 4
    if qtd >= 8:   return 3
    if qtd >= 3:   return 2
    return 1

def score_monetario(volume):
    """Maior volume = maior valor para o banco."""
    if volume >= 10000: return 4
    if volume >= 3000:  return 3
    if volume >= 500:   return 2
    return 1

rfm_pd["score_r"] = rfm_pd["recencia_dias"].apply(score_recencia)
rfm_pd["score_f"] = rfm_pd["freq_90d"].apply(score_frequencia)
rfm_pd["score_m"] = rfm_pd["volume_90d"].apply(score_monetario)

# Score ponderado (0–4)
rfm_pd["rfm_score"] = (
    rfm_pd["score_r"] * 0.40 +
    rfm_pd["score_f"] * 0.35 +
    rfm_pd["score_m"] * 0.25
).round(2)

# Classificação final do cliente
def classificar_cliente(row):
    s = row["rfm_score"]
    r = row["score_r"]
    f = row["score_f"]
    p = row["qtd_produtos_ativos"]
    if s >= 3.5 and p >= 3:              return "⭐ Champions"
    if s >= 3.0:                          return "💚 Leais"
    if r >= 3 and f <= 2:                return "🔄 Potencial"
    if r <= 2 and f >= 3:                return "⚠️  Em Risco"
    if r == 1 and f <= 2 and p <= 1:     return "🔴 Perdidos"
    return "🟡 Atenção"

rfm_pd["perfil_cliente"] = rfm_pd.apply(classificar_cliente, axis=1)

# Ação recomendada por perfil
acoes = {
    "⭐ Champions":  "Programa de fidelidade — ambassador do banco",
    "💚 Leais":      "Oferta de upgrade de produtos — CDB / Seguro",
    "🔄 Potencial":  "Campanha de ativação — desconto em tarifas",
    "⚠️  Em Risco":  "Ligação proativa do gerente + oferta de retenção",
    "🔴 Perdidos":   "Campanha win-back — oferta agressiva + isenção 3 meses",
    "🟡 Atenção":    "E-mail de engajamento + sugestão de produto relevante",
}
rfm_pd["acao_recomendada"] = rfm_pd["perfil_cliente"].map(acoes)

print("\n📊 Distribuição por Perfil de Cliente:")
print(rfm_pd["perfil_cliente"].value_counts().to_string())

# COMMAND ----------
# MAGIC %md ## 3. Visualizações

# COMMAND ----------

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle("Análise de Churn — Segmentação RFM", fontsize=16, fontweight="bold")

PALETTE = {
    "⭐ Champions": "#27AE60",
    "💚 Leais":     "#2ECC71",
    "🔄 Potencial": "#3498DB",
    "🟡 Atenção":   "#F39C12",
    "⚠️  Em Risco": "#E67E22",
    "🔴 Perdidos":  "#E74C3C",
}
ORDEM = list(PALETTE.keys())

# 1 — Distribuição de perfis
ax = axes[0, 0]
contagem = rfm_pd["perfil_cliente"].value_counts().reindex(ORDEM).dropna()
bars = ax.barh(contagem.index, contagem.values,
               color=[PALETTE[p] for p in contagem.index])
ax.set_title("Carteira por Perfil RFM")
ax.set_xlabel("Qtd de Clientes")
for bar, v in zip(bars, contagem.values):
    ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2,
            f"{v:,}", va="center", fontsize=9)

# 2 — Taxa de churn real por perfil (validação)
ax = axes[0, 1]
churn_perfil = (rfm_pd.groupby("perfil_cliente")["churn"]
                .mean() * 100).reindex(ORDEM).dropna()
cores = [PALETTE[p] for p in churn_perfil.index]
ax.bar(range(len(churn_perfil)), churn_perfil.values, color=cores, edgecolor="white")
ax.set_xticks(range(len(churn_perfil)))
ax.set_xticklabels(churn_perfil.index, rotation=30, ha="right", fontsize=8)
ax.set_title("Taxa de Churn Real por Perfil (%)\n(validação: clientes que já saíram)")
ax.set_ylabel("Churn %")
for i, v in enumerate(churn_perfil.values):
    ax.text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")

# 3 — Score RFM por segmento
ax = axes[0, 2]
rfm_seg = rfm_pd.groupby("segment")["rfm_score"].mean().sort_values()
ax.barh(rfm_seg.index, rfm_seg.values,
        color=["#E74C3C" if v < 2.5 else "#F39C12" if v < 3.0 else "#2ECC71"
               for v in rfm_seg.values])
ax.set_title("Score RFM Médio por Segmento")
ax.set_xlabel("Score (1–4)")
ax.axvline(rfm_pd["rfm_score"].mean(), color="gray", linestyle="--",
           alpha=0.6, label=f"Média geral: {rfm_pd['rfm_score'].mean():.2f}")
ax.legend(fontsize=8)

# 4 — Heatmap RFM: recência × frequência
ax = axes[1, 0]
pivot = rfm_pd.pivot_table(
    values="churn", index="score_r", columns="score_f",
    aggfunc="mean").fillna(0) * 100
sns.heatmap(pivot, ax=ax, annot=True, fmt=".1f", cmap="RdYlGn_r",
            cbar_kws={"label":"Churn %"})
ax.set_title("Heatmap: Churn % por Score R × F")
ax.set_xlabel("Score Frequência (1=baixo, 4=alto)")
ax.set_ylabel("Score Recência (1=antigo, 4=recente)")

# 5 — Recência: distribuição por perfil
ax = axes[1, 1]
for perfil in ORDEM[:4]:
    sub = rfm_pd[rfm_pd["perfil_cliente"] == perfil]["recencia_dias"].clip(upper=200)
    ax.hist(sub, bins=30, alpha=0.5, label=perfil, color=PALETTE[perfil], density=True)
ax.set_title("Distribuição de Recência por Perfil")
ax.set_xlabel("Dias desde última transação")
ax.legend(fontsize=7)

# 6 — Volume médio por perfil
ax = axes[1, 2]
vol_perfil = rfm_pd.groupby("perfil_cliente")["volume_90d"].median().reindex(ORDEM).dropna()
ax.bar(range(len(vol_perfil)), vol_perfil.values / 1000,
       color=[PALETTE[p] for p in vol_perfil.index], edgecolor="white")
ax.set_xticks(range(len(vol_perfil)))
ax.set_xticklabels(vol_perfil.index, rotation=30, ha="right", fontsize=8)
ax.set_title("Volume Mediano 90d por Perfil (R$ mil)")
ax.set_ylabel("R$ mil")

plt.tight_layout()
plt.savefig("/tmp/rfm_churn.png", dpi=150, bbox_inches="tight")
plt.show()

# COMMAND ----------
# MAGIC %md ## 4. Análise de Produtos: Gap de Cross-sell

# COMMAND ----------

df_prod = spark.table("financial.bronze.products")
df_wal2 = spark.table("financial.bronze.wallet")

# Proporção de clientes que têm cada produto, por segmento
wallet_seg = (
    df_wal2
    .filter(F.col("status") == "Ativo")
    .join(df_cli.select("client_id","segment"), "client_id","left")
    .join(df_prod.select("product_id","product_name","category"), "product_id","left")
    .groupBy("segment","product_name","category")
    .agg(F.countDistinct("client_id").alias("clientes_com_produto"))
)

total_seg = df_cli.groupBy("segment").agg(F.count("client_id").alias("total"))

penetracao = (
    wallet_seg
    .join(total_seg, "segment","left")
    .withColumn("penetracao_pct",
        F.round(F.col("clientes_com_produto") / F.col("total") * 100, 1))
    .orderBy("segment","penetracao_pct", ascending=[True, False])
)

pen_pd = penetracao.toPandas()

fig, ax = plt.subplots(figsize=(14, 7))
pivot_pen = pen_pd.pivot(index="product_name", columns="segment", values="penetracao_pct").fillna(0)
pivot_pen.plot(kind="bar", ax=ax, width=0.75, edgecolor="white")
ax.set_title("Penetração de Produtos por Segmento (%)\n→ Gaps identificam oportunidades de cross-sell",
             fontsize=13)
ax.set_ylabel("% de clientes com o produto")
ax.set_xlabel("")
plt.xticks(rotation=30, ha="right")
ax.legend(title="Segmento", bbox_to_anchor=(1.01, 1))
ax.axhline(50, color="red", linestyle="--", alpha=0.4, label="Meta 50%")
plt.tight_layout()
plt.savefig("/tmp/crosssell_gap.png", dpi=150, bbox_inches="tight")
plt.show()

print("\n💡 Gaps de penetração (produtos com < 20% em algum segmento):")
gaps = pen_pd[pen_pd["penetracao_pct"] < 20].sort_values("penetracao_pct")
print(gaps[["segment","product_name","category","penetracao_pct"]].to_string(index=False))

# COMMAND ----------
# MAGIC %md ## 5. Tabela de Ação para o CRM (Gold Layer)

# COMMAND ----------

crm_table = (
    rfm_pd[["client_id","segment","rfm_score","perfil_cliente",
             "acao_recomendada","recencia_dias","freq_90d",
             "qtd_produtos_ativos","volume_90d"]]
    .sort_values("rfm_score")   # prioridade: menor score = mais urgente
    .rename(columns={
        "rfm_score":          "score_engajamento",
        "recencia_dias":      "dias_sem_transacao",
        "freq_90d":           "transacoes_90d",
        "qtd_produtos_ativos":"produtos_ativos",
    })
)

crm_spark = spark.createDataFrame(crm_table)
(crm_spark.write.format("delta").mode("overwrite")
    .saveAsTable("financial.gold.crm_acoes_retencao"))

print("✅ Gold: financial.gold.crm_acoes_retencao")
print(f"\nResumo de clientes para acionar hoje:")
print(crm_table[crm_table["perfil_cliente"].isin(["⚠️  Em Risco","🔴 Perdidos"])]
      ["segment"].value_counts().to_string())
