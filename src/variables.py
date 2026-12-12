"""
Ingeniería de variables (feature engineering) para el modelo de trading.

Todas las variables se calculan SOLO con información disponible al cierre del día
(ventanas hacia atrás), para evitar el sesgo de anticipación (look-ahead bias).
"""

from pathlib import Path

import numpy as np
import pandas as pd

# Descripción de cada variable (se usa en el notebook, el dashboard y la documentación).
DESCRIPCION_VARIABLES = {
    "rend_1s": "Rendimiento de la última semana (5 días)",
    "rend_4s": "Rendimiento de las últimas 4 semanas (20 días)",
    "rend_12s": "Rendimiento de las últimas 12 semanas (60 días)",
    "momento_12_1": "Momento de 12 meses sin el último mes (días -250 a -20)",
    "dist_sma20": "Distancia del precio a su media móvil de 20 días",
    "dist_sma50": "Distancia del precio a su media móvil de 50 días",
    "dist_sma200": "Distancia del precio a su media móvil de 200 días",
    "dist_max52s": "Distancia al máximo de 52 semanas",
    "rsi14": "Índice de fuerza relativa (RSI) de 14 días",
    "macd_hist": "Histograma MACD (12, 26, 9) normalizado por el precio",
    "bollinger_pctb": "Posición dentro de las bandas de Bollinger (20, 2)",
    "vol20": "Volatilidad anualizada de 20 días",
    "ratio_vol": "Volatilidad de 20 días / volatilidad de 120 días",
    "atr14": "Rango verdadero promedio (ATR) de 14 días / precio",
    "volumen_z": "Volumen relativo: log(volumen 5 días / volumen 60 días)",
    "rank_rend_4s": "Ranking del rendimiento a 4 semanas entre las emisoras (0 a 1)",
    "rank_vol20": "Ranking de la volatilidad de 20 días entre las emisoras (0 a 1)",
    "ipc_rend_4s": "Rendimiento del IPC en 4 semanas",
    "ipc_vol20": "Volatilidad de 20 días del IPC",
    "ipc_dist_sma200": "Distancia del IPC a su media móvil de 200 días",
    "usd_rend_4s": "Variación del tipo de cambio USD/MXN en 4 semanas",
}
VARIABLES = list(DESCRIPCION_VARIABLES)


def cargar_datos(carpeta):
    carpeta = Path(carpeta)
    acciones = pd.read_csv(carpeta / "acciones_ohlcv.csv", parse_dates=["Fecha"])
    mercado = pd.read_csv(carpeta / "mercado.csv", index_col="Fecha", parse_dates=True)
    return acciones, mercado


def _rsi(close, n=14):
    """RSI de Wilder: 100 - 100 / (1 + ganancia promedio / pérdida promedio)."""
    delta = close.diff()
    ganancia = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    perdida = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + ganancia / perdida)


def _variables_emisora(df):
    """Indicadores técnicos de una emisora (df ordenado por fecha)."""
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    r = c.pct_change()
    out = pd.DataFrame(index=df.index)

    out["rend_1s"] = c.pct_change(5)
    out["rend_4s"] = c.pct_change(20)
    out["rend_12s"] = c.pct_change(60)
    out["momento_12_1"] = c.shift(20) / c.shift(250) - 1

    for n in (20, 50, 200):
        out[f"dist_sma{n}"] = c / c.rolling(n).mean() - 1
    out["dist_max52s"] = c / c.rolling(250).max() - 1

    out["rsi14"] = _rsi(c, 14)
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    out["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c

    sma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    out["bollinger_pctb"] = (c - (sma20 - 2 * sd20)) / (4 * sd20)

    out["vol20"] = r.rolling(20).std() * np.sqrt(252)
    out["ratio_vol"] = out["vol20"] / (r.rolling(120).std() * np.sqrt(252))
    rango_verdadero = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    out["atr14"] = rango_verdadero.rolling(14).mean() / c
    out["volumen_z"] = np.log(v.rolling(5).mean() / v.rolling(60).mean())
    out["Close"] = c
    return out


def construir_panel_semanal(acciones, mercado):
    """
    Construye el panel semanal (una fila por emisora y semana) con las variables al
    cierre del último día hábil de cada semana y la variable objetivo:

        rend_sig = rendimiento de la emisora durante la SIGUIENTE semana
        objetivo = 1 si rend_sig supera a la mediana de las emisoras esa semana, 0 si no

    La última semana disponible queda sin objetivo (se usa para las señales actuales).
    """
    diarias = []
    for ticker, df in acciones.groupby("Ticker"):
        df = df.set_index("Fecha").sort_index()
        var = _variables_emisora(df)
        var["Ticker"] = ticker
        diarias.append(var)
    diarias = pd.concat(diarias)

    # Variables de mercado (comunes a todas las emisoras).
    ipc, usd = mercado["IPC"], mercado["USDMXN"]
    m = pd.DataFrame({
        "ipc_rend_4s": ipc.pct_change(20),
        "ipc_vol20": ipc.pct_change().rolling(20).std() * np.sqrt(252),
        "ipc_dist_sma200": ipc / ipc.rolling(200).mean() - 1,
        "usd_rend_4s": usd.pct_change(20),
        "ipc_close": ipc,
    })
    diarias = diarias.join(m, how="left")

    # Muestreo semanal: último día hábil de cada semana (semanas que terminan en viernes).
    diarias = diarias.reset_index()
    diarias["Semana"] = diarias["Fecha"].dt.to_period("W-FRI")
    semanal = (diarias.sort_values("Fecha").groupby(["Ticker", "Semana"]).tail(1)
               .set_index(["Semana", "Ticker"]).sort_index())

    # Variables relativas entre emisoras (ranking transversal de cada semana).
    semanal["rank_rend_4s"] = semanal.groupby(level="Semana")["rend_4s"].rank(pct=True)
    semanal["rank_vol20"] = semanal.groupby(level="Semana")["vol20"].rank(pct=True)

    # Objetivo: rendimiento de la semana siguiente y si supera a la mediana.
    semanal["rend_sig"] = semanal.groupby(level="Ticker")["Close"].shift(-1) / semanal["Close"] - 1
    mediana = semanal.groupby(level="Semana")["rend_sig"].transform("median")
    semanal["objetivo"] = np.where(semanal["rend_sig"].isna(), np.nan,
                                   (semanal["rend_sig"] > mediana).astype(float))

    # Rendimiento semanal del IPC (para comparar contra el mercado).
    ipc_sem = semanal.groupby(level="Semana")["ipc_close"].first()
    semanal = semanal.join((ipc_sem.shift(-1) / ipc_sem - 1).rename("ipc_rend_sig"), on="Semana")

    semanal = semanal.dropna(subset=VARIABLES)
    return semanal
