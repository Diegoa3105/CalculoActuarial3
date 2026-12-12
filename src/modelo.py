"""
Modelos de clasificación, validación walk-forward y backtesting de la estrategia.

Estrategia: cada viernes se estima, para cada emisora, la probabilidad de que la
siguiente semana supere a la mediana del grupo; se compran en partes iguales las
`n_acciones` con mayor probabilidad y se mantienen una semana.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEMANAS_POR_ANIO = 52


def crear_modelos(semilla=42):
    """Modelos candidatos con hiperparámetros conservadores (evitan sobreajuste)."""
    return {
        "Regresión logística": make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
        "Random Forest": RandomForestClassifier(
            n_estimators=400, max_depth=5, min_samples_leaf=50, max_features="sqrt",
            n_jobs=-1, random_state=semilla),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=20, reg_lambda=5.0,
            eval_metric="logloss", n_jobs=2, random_state=semilla),
    }


def walk_forward(panel, variables, modelos, anios_prueba, semanas_purga=1):
    """
    Validación walk-forward con ventana creciente.

    Para cada año de prueba Y: se entrena con todas las semanas anteriores al 1 de
    enero de Y (quitando las últimas `semanas_purga` semanas, cuyo objetivo se
    traslapa con el periodo de prueba) y se pronostica todo el año Y.

    Devuelve un DataFrame con la probabilidad pronosticada por cada modelo.
    """
    datos = panel.dropna(subset=["objetivo"])
    semanas = datos.index.get_level_values("Semana")
    resultados = []

    for anio in anios_prueba:
        inicio = pd.Period(f"{anio}-01-01", freq="W-FRI")
        fin = pd.Period(f"{anio + 1}-01-01", freq="W-FRI") - 1  # sin traslapes entre años
        entrenamiento = datos[semanas < inicio - semanas_purga]
        prueba = datos[(semanas >= inicio) & (semanas <= fin)]
        if prueba.empty:
            continue

        salida = prueba[["rend_sig", "objetivo", "ipc_rend_sig"]].copy()
        for nombre, modelo in modelos.items():
            modelo.fit(entrenamiento[variables], entrenamiento["objetivo"].astype(int))
            salida[nombre] = modelo.predict_proba(prueba[variables])[:, 1]
        salida["anio"] = anio
        resultados.append(salida)

    return pd.concat(resultados)


def metricas_clasificacion(predicciones, columnas_modelo, n_acciones=3):
    """AUC, exactitud y tasa de acierto de las acciones seleccionadas (precisión top-k)."""
    filas = {}
    y = predicciones["objetivo"].astype(int)
    for m in columnas_modelo:
        p = predicciones[m]
        top = predicciones.groupby(level="Semana")[m].rank(ascending=False, method="first") <= n_acciones
        filas[m] = {
            "AUC": roc_auc_score(y, p),
            "Exactitud": accuracy_score(y, (p > 0.5).astype(int)),
            f"Acierto top-{n_acciones}": y[top].mean(),
        }
    return pd.DataFrame(filas).T


def backtest_top_k(predicciones, columna, n_acciones=3, banda=None, costo=0.0025):
    """
    Backtest semanal de la estrategia "top-k".

    Cada semana se ordenan las emisoras por `columna` (mayor = mejor) y se mantiene un
    portafolio de `n_acciones` emisoras en partes iguales durante la semana siguiente.

    Regla de retención (`banda`): una emisora que ya está en el portafolio se conserva
    mientras siga dentro de las `banda` mejores; solo se reemplaza si cae fuera. Con
    banda = n_acciones se obtiene la estrategia simple (se rehace el top-k cada semana).
    Esta regla reduce la rotación y, por lo tanto, los costos de transacción.

    Se cobra `costo` por cada peso operado (rotación de un solo sentido).
    Devuelve (rendimiento semanal neto, rotación semanal).
    """
    banda = banda or n_acciones
    puntaje = predicciones[columna].unstack("Ticker")
    rend = predicciones["rend_sig"].unstack("Ticker").fillna(0.0)
    tickers = puntaje.columns

    en_cartera = []
    pesos_previos = pd.Series(0.0, index=tickers)
    netos, rotaciones = [], []
    for semana in puntaje.index:
        ranking = puntaje.loc[semana].rank(ascending=False)
        conservar = [t for t in en_cartera if ranking[t] <= banda]
        candidatos = [t for t in ranking.sort_values().index if t not in conservar]
        en_cartera = conservar + candidatos[:n_acciones - len(conservar)]

        pesos = pd.Series(0.0, index=tickers)
        pesos[en_cartera] = 1 / n_acciones
        r = rend.loc[semana]
        rotacion = (pesos - pesos_previos).abs().sum()
        netos.append(float(pesos @ r) - costo * rotacion)
        rotaciones.append(rotacion)

        # Los pesos se mueven con los precios durante la semana.
        crecimiento = pesos * (1 + r)
        pesos_previos = crecimiento / crecimiento.sum()

    return (pd.Series(netos, index=puntaje.index, name=columna),
            pd.Series(rotaciones, index=puntaje.index, name=columna))


def auc_intervalo_bootstrap(predicciones, columna, n_boot=500, semilla=0):
    """
    Intervalo de confianza al 95 % del AUC con bootstrap por bloques de semanas
    (se remuestrean semanas completas para respetar la dependencia entre emisoras).
    """
    rng = np.random.default_rng(semilla)
    semanas = predicciones.index.get_level_values("Semana").unique()
    grupos = {s: g for s, g in predicciones.groupby(level="Semana")}
    aucs = []
    for _ in range(n_boot):
        muestra = pd.concat([grupos[s] for s in rng.choice(semanas, len(semanas))])
        aucs.append(roc_auc_score(muestra["objetivo"].astype(int), muestra[columna]))
    return np.percentile(aucs, [2.5, 97.5])


def rendimiento_pesos_iguales(predicciones):
    """Referencia: todas las emisoras en partes iguales, rebalanceo semanal."""
    return predicciones.groupby(level="Semana")["rend_sig"].mean().rename("Pesos iguales (10)")


def rendimiento_ipc(predicciones):
    return predicciones.groupby(level="Semana")["ipc_rend_sig"].first().rename("IPC")


def metricas_estrategia(rend_semanal, tasa_libre_riesgo=0.0, referencia=None):
    """Métricas de desempeño a partir de rendimientos semanales."""
    valor = (1 + rend_semanal).cumprod()
    anios = len(rend_semanal) / SEMANAS_POR_ANIO
    cagr = valor.iloc[-1] ** (1 / anios) - 1
    vol = rend_semanal.std() * np.sqrt(SEMANAS_POR_ANIO)
    mdd = (valor / valor.cummax() - 1).min()
    out = {
        "Rend. total": valor.iloc[-1] - 1,
        "Rend. anual (CAGR)": cagr,
        "Volatilidad anual": vol,
        "Sharpe": (cagr - tasa_libre_riesgo) / vol,
        "Máx. drawdown": mdd,
        "% semanas positivas": (rend_semanal > 0).mean(),
    }
    if referencia is not None:
        exceso = rend_semanal - referencia
        out["Ratio de información"] = exceso.mean() / exceso.std() * np.sqrt(SEMANAS_POR_ANIO)
    return out
