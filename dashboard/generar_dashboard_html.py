"""
Genera una versión ESTÁTICA del dashboard en un solo archivo HTML
(reports/dashboard.html) que se abre con cualquier navegador, sin instalar nada.

Usa los parámetros por defecto de la estrategia (Ensamble, top-3, retención top-5,
costo 0.25 %). Para cambiar parámetros de forma interactiva, usa la app de Streamlit.

Ejecutar desde la raíz del repositorio (después de correr el notebook):
    python dashboard/generar_dashboard_html.py
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ / "src"))
import modelo as mo  # noqa: E402

RESULTADOS = RAIZ / "reports" / "resultados"
SALIDA = RAIZ / "reports" / "dashboard.html"
MODELO, N_ACCIONES, BANDA, COSTO, RF = "Ensamble", 3, 5, 0.0025, 0.075
COLORES = {"Estrategia (Ensamble)": "#d62728", "Pesos iguales (10)": "#1f77b4", "IPC": "#222222"}


def main():
    pred = pd.read_csv(RESULTADOS / "predicciones_walk_forward.csv")
    pred["Semana"] = pd.PeriodIndex(pred["Semana"].str.split("/").str[1], freq="W-FRI")
    pred = pred.set_index(["Semana", "Ticker"]).sort_index()
    senales = pd.read_csv(RESULTADOS / "senales_actuales.csv", index_col=0)
    shap_imp = pd.read_csv(RESULTADOS / "importancia_shap.csv", index_col=0)["shap"]
    clasif = pd.read_csv(RESULTADOS / "metricas_clasificacion.csv", index_col=0)

    estrategia, rot = mo.backtest_top_k(pred, MODELO, N_ACCIONES, BANDA, COSTO)
    rend = pd.DataFrame({"Estrategia (Ensamble)": estrategia,
                         "Pesos iguales (10)": mo.rendimiento_pesos_iguales(pred),
                         "IPC": mo.rendimiento_ipc(pred).fillna(0.0)})
    valor = 100 * (1 + rend).cumprod()
    fechas = valor.index.to_timestamp()
    met = {c: mo.metricas_estrategia(rend[c], RF) for c in rend}

    figuras = []
    fig = go.Figure([go.Scatter(x=fechas, y=valor[c], name=c,
                                line=dict(color=COLORES[c], width=3 if "Estrategia" in c else 2))
                     for c in valor])
    fig.update_layout(title="Valor de $100 invertidos (2017–2026, fuera de muestra, neto de costos)",
                      yaxis_type="log", hovermode="x unified", height=450, template="plotly_white")
    figuras.append(fig)

    dd = valor / valor.cummax() - 1
    fig = go.Figure([go.Scatter(x=fechas, y=dd[c], name=c, line=dict(color=COLORES[c], width=1.5))
                     for c in dd])
    fig.update_layout(title="Caída desde el máximo (drawdown)", yaxis_tickformat=".0%",
                      hovermode="x unified", height=320, template="plotly_white")
    figuras.append(fig)

    anual = rend.groupby(rend.index.year).apply(lambda x: (1 + x).prod() - 1)
    fig = px.bar(anual.reset_index().melt(id_vars="Semana", var_name="Serie", value_name="Rendimiento"),
                 x="Semana", y="Rendimiento", color="Serie", barmode="group",
                 color_discrete_map=COLORES, title="Rendimiento por año", template="plotly_white")
    fig.update_layout(yaxis_tickformat=".0%", xaxis_title="", height=400)
    figuras.append(fig)

    imp = shap_imp.sort_values().tail(12)
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color="#d62728"))
    fig.update_layout(title="Importancia de variables (|SHAP| promedio)", height=450,
                      template="plotly_white")
    figuras.append(fig)

    fig = px.bar(senales.reset_index(), x="Ticker", y="Ensamble", color="Señal",
                 color_discrete_map={"COMPRAR": "#2ca02c", "—": "#bbbbbb"}, template="plotly_white",
                 title=f"Señales para la semana siguiente (datos al {senales['Fecha de datos'].iloc[0]})")
    fig.add_hline(y=0.5, line_dash="dash")
    fig.update_layout(yaxis_tickformat=".0%", yaxis_range=[0.4, 0.6], height=400)
    figuras.append(fig)

    tarjetas = "".join(
        f"<div class='kpi'><div class='lbl'>{c}</div><div class='val'>{met[c]['Rend. anual (CAGR)']:.1%}</div>"
        f"<div class='sub'>rend. anual · Sharpe {met[c]['Sharpe']:.2f} · caída máx. {met[c]['Máx. drawdown']:.1%}</div></div>"
        for c in rend)
    tabla_clasif = clasif.to_html(float_format=lambda x: f"{x:.3f}", na_rep="—", classes="tabla")
    # La librería Plotly se incrusta en el archivo (con la primera gráfica) para que el
    # dashboard funcione sin conexión a internet.
    graficas = "".join(f.to_html(full_html=False, include_plotlyjs=(i == 0)) for i, f in enumerate(figuras))

    html = f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Trading con Machine Learning · BMV</title>
<style>
 body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:1150px;margin:auto;padding:24px;color:#222;background:#fafafa}}
 h1{{margin-bottom:4px}} .muted{{color:#666}}
 .kpis{{display:flex;gap:16px;margin:20px 0;flex-wrap:wrap}}
 .kpi{{flex:1;min-width:220px;background:#fff;border-radius:10px;padding:16px;box-shadow:0 1px 3px rgba(0,0,0,.1)}}
 .lbl{{font-size:14px;color:#555}} .val{{font-size:32px;font-weight:700}} .sub{{font-size:12px;color:#777}}
 .card{{background:#fff;border-radius:10px;padding:12px;margin:16px 0;box-shadow:0 1px 3px rgba(0,0,0,.1)}}
 .tabla{{border-collapse:collapse;width:100%;font-size:14px}} .tabla td,.tabla th{{padding:6px 10px;border-bottom:1px solid #eee;text-align:right}}
</style></head><body>
<h1>📈 Estrategia de Trading con Machine Learning · BMV</h1>
<p class="muted">Ensamble de Regresión logística, Random Forest y XGBoost. Cada semana compra las {N_ACCIONES}
emisoras con mayor probabilidad de superar a la mediana de 10 acciones del IPC; conserva una acción mientras siga
en el top-{BANDA}; costo de {COSTO:.2%} por operación. Rotación promedio: {rot.mean():.0%} semanal.</p>
<div class="kpis">{tarjetas}</div>
<div class="card">{graficas}</div>
<div class="card"><h3>Capacidad predictiva fuera de muestra</h3>{tabla_clasif}</div>
<p class="muted">Proyecto académico. Resultados pasados no garantizan rendimientos futuros; no es recomendación de inversión.
Versión interactiva: <code>streamlit run dashboard/app.py</code></p>
</body></html>"""
    SALIDA.write_text(html, encoding="utf-8")
    print(f"Dashboard generado: {SALIDA}")


if __name__ == "__main__":
    main()
