"""
Dashboard interactivo de la estrategia de trading con Machine Learning.

Ejecutar desde la raíz del repositorio:
    streamlit run dashboard/app.py

Lee los resultados que genera el notebook (reports/resultados/) y recalcula el
backtest en vivo con los parámetros que elija el usuario en la barra lateral.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ / "src"))
import modelo as mo  # noqa: E402

RESULTADOS = RAIZ / "reports" / "resultados"
FIGURAS = RAIZ / "reports" / "figuras"
TASA_LIBRE_RIESGO = 0.075
COLORES = {"Estrategia": "#d62728", "Pesos iguales (10)": "#1f77b4", "IPC": "#222222"}

st.set_page_config(page_title="Trading con ML · BMV", page_icon="📈", layout="wide")


# ---------------------------------------------------------------------------
# Carga de datos (se guarda en caché para que la app sea rápida)
# ---------------------------------------------------------------------------
@st.cache_data
def cargar():
    pred = pd.read_csv(RESULTADOS / "predicciones_walk_forward.csv")
    pred["Semana"] = pd.PeriodIndex(pred["Semana"].str.split("/").str[1], freq="W-FRI")
    pred = pred.set_index(["Semana", "Ticker"]).sort_index()
    return {
        "pred": pred,
        "clasif": pd.read_csv(RESULTADOS / "metricas_clasificacion.csv", index_col=0),
        "auc_anual": pd.read_csv(RESULTADOS / "auc_anual.csv", index_col=0),
        "shap": pd.read_csv(RESULTADOS / "importancia_shap.csv", index_col=0)["shap"],
        "variables": pd.read_csv(RESULTADOS / "variables.csv", index_col=0)["descripcion"],
        "senales": pd.read_csv(RESULTADOS / "senales_actuales.csv", index_col=0),
    }


@st.cache_data
def correr_backtest(modelo, n_acciones, banda, costo, anio_inicio, anio_fin):
    pred = datos["pred"]
    pred = pred[(pred["anio"] >= anio_inicio) & (pred["anio"] <= anio_fin)]
    rend, rot = mo.backtest_top_k(pred, modelo, n_acciones, banda, costo)
    ew = mo.rendimiento_pesos_iguales(pred)
    ipc = mo.rendimiento_ipc(pred).fillna(0.0)
    return pd.DataFrame({"Estrategia": rend, "Pesos iguales (10)": ew, "IPC": ipc}), rot


datos = cargar()
estrategias = ["Ensamble", "XGBoost", "Random Forest", "Regresión logística",
               "Reversión 1 semana", "Momentum 12-1"]

# ---------------------------------------------------------------------------
# Barra lateral: parámetros
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ Parámetros")
modelo = st.sidebar.selectbox("Modelo / regla de selección", estrategias, index=0)
n_acciones = st.sidebar.slider("Acciones en el portafolio", 1, 5, 3)
banda = st.sidebar.slider("Regla de retención: conservar mientras esté en el top-…", n_acciones, 10,
                          max(5, n_acciones),
                          help="Si es igual al número de acciones, se rehace el portafolio cada semana.")
costo = st.sidebar.slider("Costo por operación (%)", 0.0, 0.50, 0.25, 0.05) / 100
anios = sorted(datos["pred"]["anio"].unique())
anio_inicio, anio_fin = st.sidebar.select_slider("Periodo", options=anios, value=(anios[0], anios[-1]))
st.sidebar.markdown("---")
st.sidebar.caption("Predicciones fuera de muestra (walk-forward). "
                   "Proyecto académico, no es recomendación de inversión.")

rend, rot = correr_backtest(modelo, n_acciones, banda, costo, anio_inicio, anio_fin)
valor = 100 * (1 + rend).cumprod()
fechas = valor.index.to_timestamp()
metricas = {c: mo.metricas_estrategia(rend[c], TASA_LIBRE_RIESGO,
                                      rend["Pesos iguales (10)"] if c == "Estrategia" else None)
            for c in rend.columns}

# ---------------------------------------------------------------------------
# Encabezado
# ---------------------------------------------------------------------------
st.title("📈 Estrategia de Trading con Machine Learning · BMV")
st.markdown(
    f"Cada semana se eligen las **{n_acciones}** emisoras con mayor probabilidad de superar a la "
    f"mediana de 10 acciones del IPC, según **{modelo}**. Periodo **{anio_inicio}–{anio_fin}**, "
    f"costo de **{costo:.2%}** por operación.")

c1, c2, c3, c4, c5 = st.columns(5)
m, ref = metricas["Estrategia"], metricas["Pesos iguales (10)"]
c1.metric("Rendimiento anual", f"{m['Rend. anual (CAGR)']:.1%}",
          f"{m['Rend. anual (CAGR)'] - ref['Rend. anual (CAGR)']:+.1%} vs pesos iguales")
c2.metric("Sharpe", f"{m['Sharpe']:.2f}", f"{m['Sharpe'] - ref['Sharpe']:+.2f} vs pesos iguales")
c3.metric("Máxima caída", f"{m['Máx. drawdown']:.1%}",
          f"{m['Máx. drawdown'] - ref['Máx. drawdown']:+.1%}", delta_color="normal")
c4.metric("Ratio de información", f"{m['Ratio de información']:.2f}")
c5.metric("Rotación semanal", f"{rot.mean():.0%}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📊 Desempeño", "📅 Por año", "🤖 Modelos", "🔍 Interpretabilidad", "🎯 Señales actuales"])

# --- Desempeño -------------------------------------------------------------
with tab1:
    fig = go.Figure()
    for c in valor.columns:
        fig.add_trace(go.Scatter(x=fechas, y=valor[c], name=c, line=dict(color=COLORES[c],
                                 width=3 if c == "Estrategia" else 2)))
    fig.update_layout(title="Valor de $100 invertidos", yaxis_type="log", height=430,
                      hovermode="x unified", legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width="stretch")

    dd = valor / valor.cummax() - 1
    fig = go.Figure()
    for c in dd.columns:
        fig.add_trace(go.Scatter(x=fechas, y=dd[c], name=c, line=dict(color=COLORES[c], width=1.5)))
    fig.update_layout(title="Caída desde el máximo (drawdown)", yaxis_tickformat=".0%", height=300,
                      hovermode="x unified", showlegend=False)
    st.plotly_chart(fig, width="stretch")

    tabla = pd.DataFrame(metricas).T
    st.dataframe(tabla.style.format({c: "{:.2f}" if c in ("Sharpe", "Ratio de información") else "{:.1%}"
                                     for c in tabla.columns}, na_rep="—"), width="stretch")

# --- Por año -----------------------------------------------------------------
with tab2:
    anual = rend.groupby(rend.index.year).apply(lambda x: (1 + x).prod() - 1)
    fig = px.bar(anual.reset_index().melt(id_vars="Semana", var_name="Serie", value_name="Rendimiento"),
                 x="Semana", y="Rendimiento", color="Serie", barmode="group",
                 color_discrete_map=COLORES, title="Rendimiento por año")
    fig.update_layout(yaxis_tickformat=".0%", xaxis_title="", height=420)
    st.plotly_chart(fig, width="stretch")
    gana = (anual["Estrategia"] > anual["Pesos iguales (10)"]).sum()
    st.info(f"La estrategia superó al portafolio de pesos iguales en **{gana} de {len(anual)}** años.")

# --- Modelos -----------------------------------------------------------------
with tab3:
    st.subheader("Capacidad predictiva fuera de muestra (2017–2026)")
    st.dataframe(datos["clasif"].style.format("{:.3f}", na_rep="—"), width="stretch")
    st.caption("AUC = 0.5 equivale al azar. El intervalo de confianza se calculó con bootstrap por semanas.")
    fig = px.bar(datos["auc_anual"].reset_index().melt(id_vars="anio", var_name="Modelo", value_name="AUC"),
                 x="anio", y="AUC", color="Modelo", barmode="group", title="AUC por año")
    fig.add_hline(y=0.5, line_dash="dash", line_color="black")
    fig.update_layout(yaxis_range=[0.44, 0.60], xaxis_title="", height=400)
    st.plotly_chart(fig, width="stretch")

# --- Interpretabilidad -------------------------------------------------------
with tab4:
    col_a, col_b = st.columns([1, 1])
    imp = datos["shap"].sort_values().tail(12)
    etiquetas = [f"{v} — {datos['variables'].get(v, '')}" for v in imp.index]
    fig = go.Figure(go.Bar(x=imp.values, y=etiquetas, orientation="h", marker_color="#d62728"))
    fig.update_layout(title="Importancia de variables (|SHAP| promedio, XGBoost)", height=520)
    fig.update_yaxes(automargin=True)
    col_a.plotly_chart(fig, width="stretch")
    col_b.image(str(FIGURAS / "06_shap_resumen.png"), caption="Dirección del efecto de cada variable")
    st.markdown(
        "**Lectura:** el modelo combina **reversión de corto plazo** (acciones que subieron mucho en "
        "las últimas semanas tienden a rezagarse) con **momento de largo plazo** (acciones con tendencia "
        "anual positiva tienden a seguir mejor). Busca tendencias sanas con retrocesos recientes.")

# --- Señales -----------------------------------------------------------------
with tab5:
    s = datos["senales"]
    st.subheader(f"Probabilidades para la semana siguiente (datos al {s['Fecha de datos'].iloc[0]})")
    fig = px.bar(s.reset_index(), x="Ticker", y="Ensamble", color="Señal",
                 color_discrete_map={"COMPRAR": "#2ca02c", "—": "#bbbbbb"},
                 title="Probabilidad de superar a la mediana (Ensamble)")
    fig.add_hline(y=0.5, line_dash="dash", line_color="black")
    fig.update_layout(yaxis_tickformat=".0%", yaxis_range=[0.4, 0.6], height=400)
    st.plotly_chart(fig, width="stretch")
    cols_prob = ["Regresión logística", "Random Forest", "XGBoost", "Ensamble"]
    st.dataframe(s.style.format({c: "{:.1%}" for c in cols_prob}), width="stretch")
    st.warning("Probabilidades cercanas a 50 % indican baja convicción. Ejercicio académico: "
               "no es una recomendación de inversión.")
