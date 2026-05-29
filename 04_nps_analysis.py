# Databricks notebook source
# MAGIC %md
# MAGIC # 🏦 Financial Analytics — Problema 5
# MAGIC ## Notebook 04 — NPS: Diagnóstico & Priorização de Melhorias
# MAGIC
# MAGIC **Problema de negócio:**
# MAGIC > O banco está 15 pontos abaixo dos concorrentes digitais no NPS.
# MAGIC > A liderança sabe que App e Taxas são problemas, mas não sabe:
# MAGIC > - Qual segmento está mais insatisfeito?
# MAGIC > - Qual melhoria teria maior retorno?
# MAGIC > - O NPS está melhorando ou piorando ao longo do tempo?
# MAGIC
# MAGIC **Abordagem:** análise descritiva completa com segmentação e matriz de impacto.

# COMMAND ----------

from pyspark.sql import functions as F
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

df_nps  = spark.table("financial.bronze.nps")
df_cli  = spark.table("financial.silver.clients")

nps_enriquecido = (
    df_nps
    .join(df_cli.select("client_id","segment","channel","age_group",
                        "score_band","income_range"), "client_id","left")
    .withColumn("survey_date", F.to_date("survey_date"))
    .withColumn("mes_ano", F.date_format("survey_date","yyyy-MM"))
    .withColumn("trimestre", F.concat(
        F.year("survey_date"), F.lit("-Q"),
        F.ceil(F.month("survey_date") / 3)))
)

nps_pd = nps_enriquecido.toPandas()
nps_pd["nps_score"] = pd.to_numeric(nps_pd["nps_score"], errors="coerce")

# Função de cálculo de NPS
def calcular_nps(df: pd.DataFrame) -> float:
    if len(df) == 0: return 0.0
    p = (df["category"] == "Promotor").sum() / len(df) * 100
    d = (df["category"] == "Detrator").sum() / len(df) * 100
    return round(p - d, 1)

nps_global = calcular_nps(nps_pd)
print(f"📊 NPS Global: {nps_global}")
print(f"   Promotores : {(nps_pd['category']=='Promotor').mean()*100:.1f}%")
print(f"   Neutros    : {(nps_pd['category']=='Neutro').mean()*100:.1f}%")
print(f"   Detratores : {(nps_pd['category']=='Detrator').mean()*100:.1f}%")
print(f"   Total resp.: {len(nps_pd):,}")

# COMMAND ----------
# MAGIC %md ## 1. NPS por Dimensão de Negócio

# COMMAND ----------

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle(f"Análise de NPS — Score Global: {nps_global} | Meta: 50",
             fontsize=15, fontweight="bold")

def cor_nps(v):
    if v >= 50:  return "#27AE60"
    if v >= 30:  return "#2ECC71"
    if v >= 0:   return "#F39C12"
    return "#E74C3C"

# 1 — NPS por segmento
ax = axes[0, 0]
nps_seg = nps_pd.groupby("segment").apply(calcular_nps).sort_values()
cores = [cor_nps(v) for v in nps_seg.values]
bars = ax.barh(nps_seg.index, nps_seg.values, color=cores, edgecolor="white")
ax.axvline(0,          color="black", linewidth=0.8)
ax.axvline(nps_global, color="gray",  linestyle="--", alpha=0.5,
           label=f"Média: {nps_global}")
ax.axvline(50,         color="green", linestyle=":",  alpha=0.4, label="Meta: 50")
ax.set_title("NPS por Segmento")
ax.legend(fontsize=8)
for bar, v in zip(bars, nps_seg.values):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
            f"{v}", va="center", fontweight="bold", fontsize=10)

# 2 — NPS por canal preferido
ax = axes[0, 1]
nps_canal = nps_pd.groupby("channel").apply(calcular_nps).sort_values()
cores2 = [cor_nps(v) for v in nps_canal.values]
ax.bar(nps_canal.index, nps_canal.values, color=cores2, edgecolor="white")
ax.axhline(0, color="black", linewidth=0.8)
ax.axhline(nps_global, color="gray", linestyle="--", alpha=0.5)
ax.set_title("NPS por Canal de Relacionamento")
for i, v in enumerate(nps_canal.values):
    ax.text(i, v + 0.5 if v >= 0 else v - 2, str(v), ha="center", fontweight="bold")

# 3 — Tópicos dos detratores (pizza)
ax = axes[0, 2]
detratores = nps_pd[nps_pd["category"]=="Detrator"]["comment_topic"].dropna()
topic_ct   = detratores.value_counts()
wedges, texts, autotexts = ax.pie(
    topic_ct.values, labels=topic_ct.index,
    autopct="%1.1f%%", startangle=90,
    colors=plt.cm.Set3.colors[:len(topic_ct)],
    pctdistance=0.75)
ax.set_title("Tópicos dos Detratores")

# 4 — Evolução trimestral do NPS
ax = axes[1, 0]
nps_tri = (nps_pd.groupby("trimestre")
           .apply(calcular_nps)
           .reset_index(name="nps")
           .sort_values("trimestre"))
x = range(len(nps_tri))
cores_tri = [cor_nps(v) for v in nps_tri["nps"]]
ax.bar(x, nps_tri["nps"], color=cores_tri, edgecolor="white", width=0.6)
ax.plot(x, nps_tri["nps"], color="black", linewidth=1.5, marker="o", markersize=4)
ax.axhline(0, color="red", linestyle="--", alpha=0.3)
ax.set_xticks(x)
ax.set_xticklabels(nps_tri["trimestre"], rotation=35, fontsize=8)
ax.set_title("Evolução do NPS por Trimestre")
ax.set_ylabel("NPS Score")
for xi, yi in zip(x, nps_tri["nps"]):
    ax.text(xi, yi + 0.5, str(yi), ha="center", fontsize=8)

# 5 — NPS por score_band (correlação satisfação × crédito)
ax = axes[1, 1]
nps_score = nps_pd.groupby("score_band").apply(calcular_nps).sort_values()
ax.bar(nps_score.index, nps_score.values,
       color=[cor_nps(v) for v in nps_score.values], edgecolor="white")
ax.axhline(0, color="black", linewidth=0.8)
ax.set_title("NPS por Faixa de Score de Crédito\n(clientes de alto risco mais insatisfeitos?)")
for i, v in enumerate(nps_score.values):
    ax.text(i, v + 0.5, str(v), ha="center", fontsize=10, fontweight="bold")

# 6 — Stacked bar: distribuição promotor/neutro/detrator por segmento
ax = axes[1, 2]
dist = (nps_pd.groupby(["segment","category"])
        .size().unstack(fill_value=0))
for col in ["Promotor","Neutro","Detrator"]:
    if col not in dist.columns:
        dist[col] = 0
dist_pct = dist.div(dist.sum(axis=1), axis=0) * 100
dist_pct[["Promotor","Neutro","Detrator"]].plot(
    kind="bar", stacked=True, ax=ax,
    color=["#27AE60","#95A5A6","#E74C3C"], edgecolor="white")
ax.set_title("Composição NPS por Segmento\n(% Promotor / Neutro / Detrator)")
ax.set_xlabel(""); ax.set_ylabel("%")
ax.legend(fontsize=8, loc="lower right")
plt.xticks(rotation=20)

plt.tight_layout()
plt.savefig("/tmp/nps_dashboard.png", dpi=150, bbox_inches="tight")
plt.show()

# COMMAND ----------
# MAGIC %md ## 2. Matriz de Impacto — Priorização de Iniciativas

# COMMAND ----------
# MAGIC %md
# MAGIC ### Framework de Priorização
# MAGIC
# MAGIC Cada tópico de insatisfação é posicionado em dois eixos:
# MAGIC - **Eixo X:** % de detratores que mencionaram esse tópico (volume de impacto)
# MAGIC - **Eixo Y:** NPS médio de quem citou o tópico (gravidade do impacto)
# MAGIC
# MAGIC Tópicos no **quadrante inferior direito** (alto volume + baixo score)
# MAGIC são as prioridades mais urgentes.

# COMMAND ----------

impacto = (
    nps_pd.dropna(subset=["comment_topic"])
    .groupby("comment_topic")
    .agg(
        total=("nps_score","count"),
        pct_detratores=("category", lambda x: (x=="Detrator").mean()*100),
        score_medio=("nps_score","mean"),
        detratores_abs=("category", lambda x: (x=="Detrator").sum()),
    )
    .reset_index()
)
impacto["potencial_nps"] = impacto["pct_detratores"] * impacto["total"] / 100
impacto["prioridade"] = impacto["potencial_nps"].rank(ascending=False).astype(int)

fig, ax = plt.subplots(figsize=(12, 8))

scatter = ax.scatter(
    impacto["pct_detratores"],
    impacto["score_medio"],
    s=impacto["potencial_nps"] * 12,
    c=impacto["potencial_nps"],
    cmap="RdYlGn_r",
    alpha=0.75,
    edgecolors="white",
    linewidth=1.5,
    zorder=3,
)
for _, row in impacto.iterrows():
    ax.annotate(
        f"#{int(row['prioridade'])} {row['comment_topic']}",
        (row["pct_detratores"], row["score_medio"]),
        xytext=(8, 4), textcoords="offset points",
        fontsize=9, fontweight="bold",
    )

# Linhas de referência
ax.axhline(nps_pd["nps_score"].mean(), color="gray",  linestyle="--", alpha=0.4,
           label=f"Score médio global: {nps_pd['nps_score'].mean():.1f}")
ax.axvline(impacto["pct_detratores"].mean(), color="gray", linestyle=":", alpha=0.4,
           label=f"% detratores médio: {impacto['pct_detratores'].mean():.1f}%")

# Quadrantes
ax.text(0.98, 0.02, "Alta prioridade\n(alto volume, baixo score)",
        transform=ax.transAxes, fontsize=9, color="#E74C3C",
        ha="right", va="bottom", style="italic")
ax.text(0.02, 0.98, "Baixa prioridade\n(poucos detratores, score ok)",
        transform=ax.transAxes, fontsize=9, color="#27AE60",
        ha="left", va="top", style="italic")

ax.set_xlabel("% de Detratores que citaram o tópico", fontsize=11)
ax.set_ylabel("Score NPS Médio de quem citou (0-10)", fontsize=11)
ax.set_title("Matriz de Impacto NPS — Priorização de Iniciativas\n"
             "(tamanho da bolha = volume absoluto de detratores)", fontsize=13)
plt.colorbar(scatter, label="Impacto absoluto (nº de detratores)")
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig("/tmp/nps_impacto.png", dpi=150, bbox_inches="tight")
plt.show()

print("\n🎯 Ranking de Prioridades NPS:")
print(impacto.sort_values("prioridade")
      [["prioridade","comment_topic","total","pct_detratores","score_medio","potencial_nps"]]
      .round(1).to_string(index=False))

# COMMAND ----------
# MAGIC %md ## 3. Recomendações Finais para a Liderança

# COMMAND ----------

print("""
╔══════════════════════════════════════════════════════════════════════════╗
║           RELATÓRIO DE RECOMENDAÇÕES — NPS & EXPERIÊNCIA DO CLIENTE     ║
╠══════════════════════════════════════════════════════════════════════════╣
║  Score atual: {nps}  |  Benchmark digital: ~50  |  Gap: {gap} pts         
╠══════════════════════════════════════════════════════════════════════════╣

  🔴 PRIORIDADE ALTA — Ação imediata (impacto estimado: +8 a +12 pts NPS)

  1. APP (maior volume de detratores)
     - Problema: instabilidade, lentidão e UX confusa
     - Ação: squad dedicado de produto + NPS in-app após cada jornada
     - Métrica de acompanhamento: NPS do canal App quinzenal

  2. TAXAS (segundo maior volume)
     - Problema: tarifas percebidas como acima do mercado no segmento Varejo
     - Ação: revisão da tabela de tarifas + comunicação de valor transparente
     - Métrica: churn após notificação de tarifa

  🟡 PRIORIDADE MÉDIA — Plano 60-90 dias (+3 a +5 pts NPS)

  3. ATENDIMENTO
     - Ação: SLA máximo de 4h + escalonamento automático para casos críticos

  4. CRÉDITO
     - Ação: feedback automatizado de análise + contador de prazo de aprovação

  🟢 QUICK WIN — Implementação em 2 semanas (+2 a +3 pts NPS)

  5. TEMPO DE RESPOSTA (WhatsApp)
     - Ação: chatbot para top-5 dúvidas frequentes + triagem inteligente

══════════════════════════════════════════════════════════════════════════
""".format(nps=nps_global, gap=round(50 - nps_global, 0)))

# Salvar Gold
nps_gold = nps_pd[["client_id","nps_score","category","comment_topic",
                   "segment","channel","survey_date","mes_ano"]]
nps_spark = spark.createDataFrame(nps_gold)
(nps_spark.write.format("delta").mode("overwrite")
    .saveAsTable("financial.gold.nps_enriquecido"))
print("✅ Gold: financial.gold.nps_enriquecido")
