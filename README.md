# Estrategia de Trading con Machine Learning en la Bolsa Mexicana de Valores

**Proyecto 3 de 3 · Portafolio de Ciencia de Datos aplicada a Finanzas Cuantitativas**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![XGBoost](https://img.shields.io/badge/XGBoost-boosting-green) ![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-red)

¿Pueden los modelos de Machine Learning identificar qué acciones de la BMV tendrán mejor desempeño
la próxima semana? Y, sobre todo, **¿esa ventaja sobrevive a los costos de transacción?** Este
proyecto responde con una validación *walk-forward* de 10 años, backtesting con costos,
interpretabilidad con SHAP y un **dashboard interactivo**.

![Dashboard](reports/figuras/07_dashboard.png)

## Resumen ejecutivo

| | |
|---|---|
| **Problema** | Seleccionar cada semana las 3 acciones con mayor probabilidad de superar a la mediana de 10 emisoras del IPC |
| **Datos** | Precios diarios OHLCV de 10 emisoras, IPC y USD/MXN, 2012–2026 → panel de 7,260 observaciones semanales |
| **Variables** | 21 indicadores: momento, medias móviles, RSI, MACD, Bollinger, volatilidad, ATR, volumen, rankings y mercado |
| **Modelos** | Regresión logística, Random Forest, XGBoost y su ensamble, más 2 reglas simples de referencia |
| **Validación** | *Walk-forward* anual 2017–2026 con purga (5,170 predicciones fuera de muestra) y bootstrap por bloques |
| **Producto** | Dashboard en Streamlit que recalcula el backtest en vivo, más una versión HTML estática |

### Resultados principales

| Estrategia (2017–2026, fuera de muestra) | Rend. anual | Sharpe | Máx. caída | Rotación semanal |
|---|---:|---:|---:|---:|
| Ensamble **sin costos** (teórico) | 28.2 % | 0.91 | −37.6 % | 103 % |
| Ensamble con costos de 0.25 % | 12.1 % | 0.20 | −39.3 % | 103 % |
| **Ensamble con costos + regla de retención** | **17.7 %** | **0.45** | −33.5 % | 66 % |
| Pesos iguales (10 emisoras) | 13.0 % | 0.32 | −29.7 % | — |
| IPC | 4.6 % | −0.19 | −35.9 % | — |

- **Señal real pero modesta:** AUC de 0.533 (IC 95 %: 0.520–0.549), mayor a 0.5 en 9 de 10 años.
  Las acciones elegidas superaron a la mediana el 54.7 % de las semanas.
- **Los costos son decisivos:** rebalancear cada semana elimina toda la ventaja (de 28.2 % a 12.1 %).
- **La implementación importa:** una regla de retención reduce la rotación y deja un rendimiento
  neto de **17.7 % anual**, por encima de la referencia, mientras el costo sea menor a ~0.3 %.
- **Interpretabilidad (SHAP):** el modelo combina **reversión de corto plazo** con **momento de largo
  plazo**: busca acciones con tendencia anual positiva que tuvieron un retroceso reciente.

![Curvas de capital](reports/figuras/04_curvas_capital.png)

## Estructura del repositorio

```
CalculoActuarial3/
├── README.md                              ← este archivo
├── requirements.txt                       ← librerías necesarias
├── data/
│   ├── descargar_datos.py                 ← script de descarga (Yahoo Finance)
│   └── raw/
│       ├── acciones_ohlcv.csv             ← precios diarios de las 10 emisoras
│       └── mercado.csv                    ← IPC y tipo de cambio
├── src/
│   ├── variables.py                       ← ingeniería de variables (indicadores técnicos)
│   └── modelo.py                          ← modelos, walk-forward, backtest y métricas
├── notebooks/
│   └── trading_machine_learning.ipynb     ← PRODUCTO PRINCIPAL: análisis completo
├── dashboard/
│   ├── app.py                             ← dashboard interactivo (Streamlit)
│   └── generar_dashboard_html.py          ← genera la versión HTML estática
├── docs/
│   ├── documento_teorico.pdf              ← justificación, marco teórico y metodología
│   └── documento_teorico.md               ← mismo documento en Markdown
└── reports/
    ├── dashboard.html                     ← dashboard estático (se abre en cualquier navegador)
    ├── figuras/                           ← gráficas del notebook
    └── resultados/                        ← resultados exportados (los lee el dashboard)
```

## Requisitos del entorno

- **Python 3.10 o superior** (probado con Python 3.13)
- **Jupyter** (Notebook o JupyterLab), o VS Code con la extensión de Jupyter
- Librerías (ver `requirements.txt`): `numpy`, `pandas`, `scikit-learn`, `xgboost`, `shap`,
  `matplotlib`, `seaborn`, `plotly`, `streamlit`, `yfinance`
- Conexión a internet **solo** para actualizar los datos (los CSV ya están incluidos)

## Cómo ejecutar el proyecto

**1. Clonar el repositorio**

```bash
git clone https://github.com/Diegoa3105/CalculoActuarial3.git
cd CalculoActuarial3
```

**2. Crear un entorno virtual (recomendado) e instalar dependencias**

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

**3. (Opcional) Actualizar los datos**

```bash
python data/descargar_datos.py
```

**4. Ejecutar el análisis**

```bash
jupyter notebook notebooks/trading_machine_learning.ipynb
```

Usa **Kernel → Restart & Run All**. Tarda de 1 a 2 minutos (entrena 30 modelos en el
*walk-forward*). Al final exporta los resultados a `reports/resultados/`.

**5. Abrir el dashboard interactivo**

```bash
streamlit run dashboard/app.py
```

Se abre en el navegador (http://localhost:8501). Desde la barra lateral puedes cambiar el modelo,
el número de acciones, la regla de retención, el costo por operación y el periodo; el backtest se
recalcula al instante.

**Alternativa sin instalar nada:** descarga y abre `reports/dashboard.html` en cualquier navegador
(versión estática con los parámetros por defecto). Para regenerarla:
`python dashboard/generar_dashboard_html.py`.

> El repositorio ya incluye los resultados, así que el dashboard funciona aunque no se haya corrido
> el notebook. Todas las rutas son **relativas**.

## Metodología en breve

1. **Variables sin sesgo de anticipación:** todos los indicadores usan solo datos hasta el cierre del viernes.
2. **Objetivo relativo:** 1 si la acción supera a la mediana del grupo la semana siguiente (clases 50/50).
3. **Walk-forward con purga:** cada año se re-entrena solo con el pasado, quitando una semana de
   traslape entre entrenamiento y prueba.
4. **Bootstrap por bloques de semanas** para intervalos de confianza honestos.
5. **Backtest con costos** (0.25 % por operación) y análisis de sensibilidad de 0 % a 0.40 %.
6. **SHAP** para explicar qué aprendió el modelo.

El detalle matemático está en [`docs/documento_teorico.pdf`](docs/documento_teorico.pdf).

## Fuente de datos

- **Yahoo Finance**, mediante [`yfinance`](https://github.com/ranaroussi/yfinance).
- Emisoras: AC, ASURB, BIMBOA, CEMEXCPO, FEMSAUBD, GAPB, GFNORTEO, GMEXICOB, KIMBERA, WALMEX;
  más `^MXX` (IPC) y `MXN=X` (USD/MXN).
- Precios diarios ajustados, del 2 de enero de 2012 al 30 de noviembre de 2026. Descargados en
  diciembre de 2026.

## Herramientas

`Python` · `pandas` · `scikit-learn` · `XGBoost` · `SHAP` · `Streamlit` · `Plotly` · `Matplotlib` ·
`Seaborn` · `yfinance` · `Jupyter`

## Autor

**Diego** · Estudiante de Actuaría con enfoque en Ciencia de Datos para Finanzas
[GitHub: @Diegoa3105](https://github.com/Diegoa3105)

---

*Proyecto con fines académicos. Los resultados pasados no garantizan rendimientos futuros y nada
de esto constituye una recomendación de inversión.*
