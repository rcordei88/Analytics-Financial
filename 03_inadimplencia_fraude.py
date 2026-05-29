# Databricks notebook source
# MAGIC %md
# MAGIC # 🏦 Financial Analytics — Problemas 2 & 3
# MAGIC ## Notebook 03 — Inadimplência (PDD/BACEN) + Detecção de Fraude (Z-Score)
# MAGIC
# MAGIC ---
# MAGIC ### Problema 2 — Inadimplência & Provisão (PDD)
# MAGIC > O banco usa uma régua única de cobrança para todos os segmentos.
# MAGIC > O modelo atual subestima a provisão em ~R$8M por não distinguir
# MAGIC > perfis de risco dentro do mesmo range de atraso.
# MAGIC >
# MAGIC > **Solução:** recalcular o PDD seguindo a Resolução BACEN 2.682,
# MAGIC > estratificando por segmento, produto e faixa de atraso.
# MAGIC
# MAGIC ### Problema 3 — Fraude Reativa
# MAGIC > Fraudes só são detectadas após liquidação, gerando R$3,5M em estornos/ano.
# MAGIC >
# MAGIC > **Solução:** usar **Z-score comportamental** — se uma transação
# MAGIC > desvia muito do padrão histórico do próprio cliente, gera alerta.
# MAGIC > Técnica simples, rápida e explicável para o time de compliance.

# COMMAND ----------
# MAGIC %md ## PARTE A — Inadimplência & PDD

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.window import Window
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

df_def = spark.table("financial.silver.credit_default")
df_cli = spark.table("financial.silver.clients")
df_prod = spark.table("financial.bronze.products")

# Enriquecer inadimplência com dados do cliente
inadimplencia = (
    df_def
    .join(df_cli.select("client_id","segment","score_band","age_group"), "client_id","left")
    .join(df_prod.select("product_id","product_name","category"), "product_id","left")
)

# COMMAND ----------
# MAGIC %md ### A1. KPIs de Inadimplência por Segmento

# COMMAND ----------

kpis = (
    inadimplencia
    .groupBy("segment")
    .agg(
        F.count("*")                                             .alias("total_parcelas"),
        F.sum("installment")                                     .alias("exposicao_total"),
        F.sum(F.when(F.col("is_default")==1, 1).otherwise(0))   .alias("parcelas_inadimplentes"),
        F.sum(F.when(F.col("is_default")==1, F.col("installment")).otherwise(0))
                                                                 .alias("exposicao_inadimplente"),
        F.avg(F.when(F.col("overdue_days")>0, F.col("overdue_days"))).alias("prazo_medio_atraso"),
        F.sum("pdd_provision")                                   .alias("pdd_provisionado"),
    )
    .withColumn("taxa_inadimplencia",
        F.round(F.col("parcelas_inadimplentes") / F.col("total_parcelas") * 100, 2))
    .withColumn("cobertura_pdd",
        F.round(F.col("pdd_provisionado") / F.col("exposicao_inadimplente") * 100, 1))
    .orderBy("taxa_inadimplencia", ascending=False)
)

kpis_pd = kpis.toPandas()
print("📊 KPIs de Inadimplência por Segmento:")
print(kpis_pd[["segment","taxa_inadimplencia","exposicao_inadimplente",
               "prazo_medio_atraso","pdd_provisionado","cobertura_pdd"]]
      .round(2).to_string(index=False))

# COMMAND ----------
# MAGIC %md ### A2. Gap de PDD — Atual vs. Mínimo BACEN (Res. 2.682)

# COMMAND ----------

# Percentuais mínimos de provisão por risk_tier (BACEN Resolução 2.682)
bacen_pdd = {
    "Normal":         0.0,
    "AA  (1-30d)":    0.005,
    "A   (31-60d)":   0.01,
    "B   (61-90d)":   0.03,
    "C   (91-120d)":  0.10,
    "D   (121-180d)": 0.30,
    "E   (>180d — write-off)": 1.0,
}

# Exposição por tier
exposicao_tier = (
    inadimplencia
    .groupBy("risk_tier","segment")
    .agg(
        F.sum("installment")   .alias("exposicao"),
        F.sum("pdd_provision") .alias("pdd_atual"),
    )
    .toPandas()
)

exposicao_tier["pdd_bacen_pct"] = exposicao_tier["risk_tier"].map(bacen_pdd).fillna(0)
exposicao_tier["pdd_minimo"]    = exposicao_tier["exposicao"] * exposicao_tier["pdd_bacen_pct"]
exposicao_tier["gap_pdd"]       = exposicao_tier["pdd_minimo"] - exposicao_tier["pdd_atual"]
exposicao_tier["gap_pdd"]       = exposicao_tier["gap_pdd"].clip(lower=0)  # gap nunca negativo

gap_total = exposicao_tier["gap_pdd"].sum()
print(f"\n⚠️  Gap total de provisionamento (PDD atual < mínimo BACEN): R$ {gap_total:,.0f}")

# Gráfico
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Provisão para Devedores Duvidosos (PDD) — Análise Regulatória BACEN", fontsize=14)

# Gap por tier
tier_gap = exposicao_tier.groupby("risk_tier")[["pdd_atual","pdd_minimo"]].sum() / 1e6
tier_gap = tier_gap.reindex([k for k in bacen_pdd if k in tier_gap.index])

x  = np.arange(len(tier_gap))
w  = 0.35
ax = axes[0]
ax.bar(x - w/2, tier_gap["pdd_atual"], w, label="PDD Atual",          color="#3498DB")
ax.bar(x + w/2, tier_gap["pdd_minimo"], w, label="Mínimo BACEN",      color="#E74C3C", alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels(tier_gap.index, rotation=35, ha="right", fontsize=8)
ax.set_title("PDD: Atual vs. Mínimo BACEN por Risk Tier (R$ Mi)")
ax.set_ylabel("R$ Milhões")
ax.legend()
ax.set_xlabel(f"Gap total: R$ {gap_total/1e6:.1f}M")

# Gap por segmento
seg_gap = exposicao_tier.groupby("segment")["gap_pdd"].sum().sort_values(ascending=False) / 1e6
ax2 = axes[1]
cores = ["#E74C3C" if v > 0.5 else "#F39C12" if v > 0.1 else "#2ECC71" for v in seg_gap.values]
ax2.barh(seg_gap.index, seg_gap.values, color=cores)
ax2.set_title("Gap de PDD por Segmento (R$ Mi)\n→ Onde está o risco subestimado")
ax2.set_xlabel("R$ Milhões")
for i, v in enumerate(seg_gap.values):
    ax2.text(v + 0.01, i, f"R${v:.2f}M", va="center", fontsize=9)

plt.tight_layout()
plt.savefig("/tmp/pdd_bacen.png", dpi=150, bbox_inches="tight")
plt.show()

# COMMAND ----------
# MAGIC %md ### A3. Régua de Cobrança Inteligente por Expected Loss

# COMMAND ----------

# Expected Loss = PD × LGD × EAD
# Estimativas baseadas em histórico (sem modelo, usando médias observadas)
pd_por_score = {"A - Excelente": 0.005, "B - Bom": 0.015,
                "C - Regular":   0.060, "D - Alto Risco": 0.200}

lgd_por_produto = {"PRD003": 0.45,   # Empréstimo Pessoal: menos garantia
                   "PRD004": 0.25}   # Financiamento Imóvel: imóvel como garantia

regua = (
    inadimplencia
    .filter(F.col("overdue_days") > 0)
    .join(df_cli.select("client_id","score_band"), "client_id","left")
    .toPandas()
)

regua["pd"]  = regua["score_band"].map(pd_por_score).fillna(0.10)
regua["lgd"] = regua["product_id"].map(lgd_por_produto).fillna(0.40)
regua["ead"] = regua["installment"]
regua["expected_loss"] = regua["pd"] * regua["lgd"] * regua["ead"]

regua["etapa_cobranca"] = pd.cut(
    regua["overdue_days"],
    bins=[0, 10, 30, 60, 90, 180, np.inf],
    labels=["1-Lembrete","2-Notificação","3-Cobrança Ativa",
            "4-Negociação","5-Jurídico","6-Write-off"]
)

print("\n📋 Resumo da Régua de Cobrança — Expected Loss por Etapa:")
resumo = (regua.groupby("etapa_cobranca", observed=True)
          .agg(contratos=("client_id","count"),
               exposicao=("ead","sum"),
               expected_loss=("expected_loss","sum"))
          .assign(exposicao=lambda d: d["exposicao"].round(0),
                  expected_loss=lambda d: d["expected_loss"].round(0))
          .reset_index())
print(resumo.to_string(index=False))

# Salvar Gold
regua_spark = spark.createDataFrame(
    regua[["client_id","product_id","overdue_days","risk_tier",
           "ead","pd","lgd","expected_loss","etapa_cobranca"]].astype(str))
(regua_spark.write.format("delta").mode("overwrite")
    .saveAsTable("financial.gold.regua_cobranca"))
print("\n✅ Gold: financial.gold.regua_cobranca")

# COMMAND ----------
# MAGIC %md ## PARTE B — Detecção de Fraude por Z-Score

# COMMAND ----------
# MAGIC %md
# MAGIC ### Como funciona o Z-Score comportamental?
# MAGIC
# MAGIC Para cada transação de um cliente, calculamos quantos **desvios padrão** ela está
# MAGIC afastada da média histórica daquele mesmo cliente.
# MAGIC
# MAGIC ```
# MAGIC Z = (valor_transacao - media_historica_cliente) / desvio_padrao_historico_cliente
# MAGIC ```
# MAGIC
# MAGIC Transações com Z > 2.5 são estatisticamente raras (< 1.2% de probabilidade
# MAGIC em distribuição normal) e merecem investigação.
# MAGIC
# MAGIC > **Por que isso funciona melhor do que um limiar fixo?**
# MAGIC > Um PIX de R$5.000 pode ser normal para um cliente Corporate,
# MAGIC > mas suspeito para um cliente Varejo que nunca passou de R$200.
# MAGIC > O Z-score adapta o alerta ao **perfil individual** do cliente.

# COMMAND ----------

df_tx = spark.table("financial.silver.transactions")

# Histórico por cliente (excluindo os últimos 30 dias para evitar contaminação)
historico = (
    df_tx
    .filter(F.col("tx_date") < F.date_sub(F.lit("2024-12-01"), 0))
    .filter(F.col("is_fraud") == 0)   # histórico limpo
    .groupBy("client_id")
    .agg(
        F.avg("amount")   .alias("media_historica"),
        F.stddev("amount").alias("desvio_padrao"),
        F.count("tx_id")  .alias("n_historico"),
    )
    .filter(F.col("n_historico") >= 5)   # mínimo de histórico confiável
)

# Transações recentes (últimos 30 dias)
recentes = (
    df_tx
    .filter(F.col("tx_date") >= F.date_sub(F.lit("2024-12-31"), 30))
    .join(historico, "client_id", "inner")
    .withColumn("z_score",
        F.round(
            (F.col("amount") - F.col("media_historica"))
            / (F.col("desvio_padrao") + F.lit(1e-6)),   # evita divisão por zero
        3))
    .withColumn("nivel_alerta",
        F.when(F.col("z_score") > 4.0,  "🔴 Crítico   (Z > 4)")
         .when(F.col("z_score") > 3.0,  "🟠 Alto      (Z 3-4)")
         .when(F.col("z_score") > 2.5,  "🟡 Médio     (Z 2.5-3)")
         .otherwise("🟢 Normal    (Z <= 2.5)"))
    .withColumn("variacao_pct",
        F.round(
            (F.col("amount") - F.col("media_historica"))
            / (F.col("media_historica") + F.lit(0.01)) * 100,
        1))
)

# COMMAND ----------
# MAGIC %md ### B1. Análise dos Alertas

# COMMAND ----------

alertas_pd = recentes.toPandas()

# Totais por nível
resumo_alertas = (alertas_pd.groupby("nivel_alerta")
    .agg(transacoes=("tx_id","count"),
         valor_total=("amount","sum"),
         z_medio=("z_score","mean"),
         pct_fraude_real=("is_fraud","mean"))
    .reset_index()
    .sort_values("z_medio", ascending=False))

resumo_alertas["pct_fraude_real"] *= 100
print("🚨 Resumo de Alertas por Nível (últimos 30 dias):")
print(resumo_alertas.round(2).to_string(index=False))

# COMMAND ----------

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("Detecção de Fraude — Z-Score Comportamental", fontsize=14, fontweight="bold")

# 1 — Distribuição do Z-Score
ax = axes[0]
z_legit = alertas_pd[alertas_pd["is_fraud"]==0]["z_score"].clip(-3, 6)
z_fraud = alertas_pd[alertas_pd["is_fraud"]==1]["z_score"].clip(-3, 6)
ax.hist(z_legit, bins=60, alpha=0.6, color="#2ECC71", label="Legítima", density=True)
ax.hist(z_fraud, bins=30, alpha=0.7, color="#E74C3C", label="Fraude",   density=True)
ax.axvline(2.5, color="orange", linestyle="--", linewidth=1.5, label="Threshold Z=2.5")
ax.axvline(4.0, color="red",    linestyle="--", linewidth=1.5, label="Threshold Z=4.0")
ax.set_title("Distribuição do Z-Score\nLegítima vs. Fraude")
ax.set_xlabel("Z-Score"); ax.legend(fontsize=8)

# 2 — Precision por threshold
ax = axes[1]
thresholds = np.arange(1.0, 5.5, 0.25)
precisoes  = []
recalls    = []
for t in thresholds:
    alertados = alertas_pd[alertas_pd["z_score"] >= t]
    if len(alertados) == 0:
        precisoes.append(0); recalls.append(0); continue
    prec = alertados["is_fraud"].mean()
    rec  = alertados["is_fraud"].sum() / max(alertas_pd["is_fraud"].sum(), 1)
    precisoes.append(prec * 100)
    recalls.append(rec * 100)

ax2_twin = ax.twinx()
ax.plot(thresholds, precisoes, color="#E74C3C", linewidth=2, label="Precisão (%)")
ax2_twin.plot(thresholds, recalls, color="#3498DB", linewidth=2, linestyle="--", label="Recall (%)")
ax.axvline(2.5, color="orange", linestyle=":", alpha=0.7)
ax.set_xlabel("Threshold Z-Score"); ax.set_ylabel("Precisão (%)", color="#E74C3C")
ax2_twin.set_ylabel("Recall (%)", color="#3498DB")
ax.set_title("Trade-off: Precisão × Recall\npor Threshold de Alerta")
ax.legend(loc="upper left", fontsize=8)
ax2_twin.legend(loc="upper right", fontsize=8)

# 3 — Valor em risco por canal
ax = axes[2]
risco_canal = (alertas_pd[alertas_pd["z_score"] >= 2.5]
    .groupby("channel")["amount"].sum() / 1e3)
cores = plt.cm.Reds(np.linspace(0.4, 0.9, len(risco_canal)))
ax.bar(risco_canal.index, risco_canal.values, color=cores, edgecolor="white")
ax.set_title("Valor em Alerta por Canal (R$ mil)\n(transações com Z ≥ 2.5)")
ax.set_ylabel("R$ mil")
plt.xticks(rotation=20)

plt.tight_layout()
plt.savefig("/tmp/fraude_zscore.png", dpi=150, bbox_inches="tight")
plt.show()

# COMMAND ----------
# MAGIC %md ### B2. Tabela de Alertas para Mesa de Prevenção (Gold)

# COMMAND ----------

alertas_criticos = (
    recentes
    .filter(F.col("z_score") >= 2.5)
    .select("tx_id","client_id","tx_date","tx_type","channel",
            "amount","media_historica","z_score",
            "variacao_pct","nivel_alerta","is_fraud")
    .orderBy(F.col("z_score").desc())
)

(alertas_criticos.write.format("delta").mode("overwrite")
    .saveAsTable("financial.gold.alertas_fraude"))

print(f"✅ Gold: financial.gold.alertas_fraude")
print(f"   Alertas gerados: {alertas_criticos.count():,}")
print(f"   Valor total sob alerta: "
      f"R$ {alertas_criticos.agg(F.sum('amount')).collect()[0][0]:,.2f}")
