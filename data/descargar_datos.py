"""
Descarga de precios diarios (OHLCV) de acciones de la Bolsa Mexicana de Valores
y de variables de mercado para el modelo de trading con Machine Learning.

Fuente: Yahoo Finance (librería `yfinance`), precios ajustados por dividendos y splits.

Uso (desde la raíz del repositorio):
    python data/descargar_datos.py

Genera:
    data/raw/acciones_ohlcv.csv   formato largo: Fecha, Ticker, Open, High, Low, Close, Volume
    data/raw/mercado.csv          IPC (^MXX) y tipo de cambio USD/MXN
"""

from pathlib import Path

import pandas as pd
import yfinance as yf

# Emisoras de alta bursatilidad con historia completa y operación continua desde 2012.
EMISORAS = [
    "WALMEX.MX", "GFNORTEO.MX", "FEMSAUBD.MX", "CEMEXCPO.MX", "GMEXICOB.MX",
    "BIMBOA.MX", "GAPB.MX", "ASURB.MX", "AC.MX", "KIMBERA.MX",
]
MERCADO = {"^MXX": "IPC", "MXN=X": "USDMXN"}

FECHA_INICIO = "2012-01-01"
FECHA_FIN = "2026-12-01"  # exclusiva: datos hasta el 30-nov-2026

CARPETA = Path(__file__).resolve().parent / "raw"


def main():
    CARPETA.mkdir(parents=True, exist_ok=True)

    datos = yf.download(EMISORAS, start=FECHA_INICIO, end=FECHA_FIN,
                        auto_adjust=True, progress=False, group_by="ticker")
    tablas = []
    for t in EMISORAS:
        df = datos[t][["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
        df = df[df["Volume"] > 0]  # se descartan días sin operación
        df.insert(0, "Ticker", t.replace(".MX", ""))
        tablas.append(df)
    acciones = pd.concat(tablas).rename_axis("Fecha").reset_index()
    acciones = acciones.sort_values(["Ticker", "Fecha"])
    columnas_precio = ["Open", "High", "Low", "Close"]
    acciones[columnas_precio] = acciones[columnas_precio].round(4)
    acciones.to_csv(CARPETA / "acciones_ohlcv.csv", index=False)

    mercado = yf.download(list(MERCADO), start=FECHA_INICIO, end=FECHA_FIN,
                          auto_adjust=True, progress=False)["Close"].rename(columns=MERCADO)
    mercado = mercado.loc[mercado["IPC"].dropna().index].ffill().round(4)
    mercado.index.name = "Fecha"
    mercado.to_csv(CARPETA / "mercado.csv")

    print(f"Acciones: {acciones['Ticker'].nunique()} emisoras, {len(acciones):,} filas, "
          f"{acciones['Fecha'].min().date()} a {acciones['Fecha'].max().date()}")
    print(f"Mercado: {len(mercado):,} días")


if __name__ == "__main__":
    main()
