---
title: "Estrategia de Trading con Machine Learning en la Bolsa Mexicana de Valores"
subtitle: "Documento teórico y metodológico"
author: "Diego · Ciencia de Datos aplicada a Finanzas Cuantitativas"
date: "Diciembre 2026"
lang: es
---

# Resumen

Este proyecto evalúa si los modelos de Machine Learning (regresión logística, Random Forest,
XGBoost y su ensamble), alimentados con 21 indicadores técnicos y de mercado, pueden identificar
cada semana qué acciones de un grupo de 10 emisoras del IPC tendrán un mejor desempeño relativo, y
si esa capacidad se traduce en una estrategia rentable **después de costos de transacción**. Con
una validación *walk-forward* de 10 años (2017–2026), el ensamble obtuvo un AUC de 0.533 (IC 95 %:
0.520–0.549), una ventaja pequeña pero estadísticamente significativa. Sin costos, la estrategia
habría rendido 28.2 % anual; con una comisión de 0.25 % y rebalanceo semanal completo, el
rendimiento cae a 12.1 %, por debajo del portafolio de pesos iguales (13.0 %). Una regla de
retención que reduce la rotación eleva el rendimiento neto a 17.7 % anual (Sharpe 0.45 contra
0.32). El análisis SHAP muestra que el modelo combina reversión de corto plazo con momento de largo
plazo. Los resultados se presentan en un dashboard interactivo.

# 1. Problemática: ¿por qué este proyecto?

**¿Se puede predecir el mercado?** La Hipótesis de Mercados Eficientes (Fama, 1970) sostiene que los
precios reflejan toda la información disponible; en su forma débil, implica que los precios pasados
no permiten obtener rendimientos extraordinarios de forma sistemática. Sin embargo, la literatura
empírica ha documentado **anomalías** persistentes, como el momento de mediano plazo (Jegadeesh y
Titman, 1993) y la reversión de corto plazo (Jegadeesh, 1990; Lehmann, 1990).

**El auge del Machine Learning en finanzas.** Fondos cuantitativos, casas de bolsa y *fintechs* usan
modelos de Machine Learning para seleccionar activos. Gu, Kelly y Xiu (2020) mostraron que los
métodos de árboles y redes neuronales mejoran la predicción de rendimientos frente a los modelos
lineales tradicionales.

**El problema de los backtests engañosos.** La mayoría de las estrategias de trading publicadas en
internet presentan resultados espectaculares que no sobreviven a la realidad, por tres errores
frecuentes:

1. **Sesgo de anticipación:** usar, sin darse cuenta, información que no estaba disponible al
   momento de decidir.
2. **Validación inadecuada:** dividir los datos al azar (como en problemas que no son de series de
   tiempo), lo que mezcla el futuro con el pasado.
3. **Ignorar los costos de transacción:** una estrategia que opera mucho puede perder toda su ventaja
   en comisiones.

Bailey et al. (2014) advierten que, al probar muchas estrategias sobre los mismos datos, es casi
seguro encontrar alguna que parezca rentable solo por azar (*sobreajuste del backtest*).

Este proyecto aborda la pregunta con el rigor que exige la industria y aplicado al mercado mexicano,
donde hay menos estudios publicados.

# 2. Objetivo e impacto: ¿para qué?

**Objetivo general.** Desarrollar y evaluar con rigor una estrategia de selección semanal de acciones
de la BMV basada en Machine Learning, y determinar si su ventaja predictiva sobrevive a los costos
de transacción.

**Objetivos específicos.**

1. Construir variables técnicas y de mercado sin sesgo de anticipación.
2. Entrenar y comparar modelos de clasificación con validación *walk-forward* y purga.
3. Medir la capacidad predictiva con intervalos de confianza robustos.
4. Evaluar la estrategia con costos de transacción y una regla para reducir la rotación.
5. Explicar las decisiones del modelo con valores SHAP.
6. Comunicar los resultados en un dashboard interactivo.

**Impacto.** El proyecto muestra un flujo de trabajo completo de ciencia de datos, desde los datos
crudos hasta un producto que un usuario de negocio puede explorar. Su principal aporte es
metodológico: mostrar cómo una señal estadísticamente significativa puede ser rentable o no según
cómo se implemente, y cuantificar el umbral de costos a partir del cual la estrategia deja de
funcionar.

# 3. Marco teórico: ¿cómo?

## 3.1 Planteamiento como problema de clasificación

Sea $r_{i,s+1}$ el rendimiento de la acción $i$ durante la semana $s+1$. La variable objetivo es

$$
y_{i,s} = \mathbb{1}\left\{ r_{i,s+1} > \operatorname{mediana}_j\, r_{j,s+1} \right\},
$$

es decir, si la acción supera a la mediana del grupo la semana siguiente. Al ser una medida
**relativa**, (i) las clases quedan balanceadas por construcción (50/50), (ii) se elimina el efecto
del mercado en su conjunto, que es mucho más difícil de predecir, y (iii) el problema coincide con
la decisión de inversión: elegir *cuáles* acciones comprar. Con el vector de variables
$\mathbf{x}_{i,s}$ observado al cierre de la semana $s$, cada modelo estima
$\hat{p}_{i,s} = \Pr(y_{i,s} = 1 \mid \mathbf{x}_{i,s})$.

## 3.2 Variables (indicadores técnicos)

Sea $P_t$ el precio de cierre, $H_t$ y $L_t$ el máximo y el mínimo del día y $V_t$ el volumen.

- **Rendimientos y momento:** $P_t / P_{t-k} - 1$ para $k = 5, 20, 60$ días; momento 12-1:
  $P_{t-20}/P_{t-250} - 1$, que excluye el último mes para separarlo de la reversión de corto plazo.
- **Tendencia:** distancia a la media móvil, $P_t / \mathrm{SMA}_n(P)_t - 1$ con $n = 20, 50, 200$, y
  distancia al máximo de 52 semanas.
- **RSI** (Wilder, 1978): $\mathrm{RSI} = 100 - \dfrac{100}{1 + \bar{G}/\bar{L}}$, donde $\bar{G}$ y
  $\bar{L}$ son las medias exponenciales (14 días) de las ganancias y pérdidas diarias.
- **MACD:** $\mathrm{EMA}_{12} - \mathrm{EMA}_{26}$; se usa su histograma (diferencia con su EMA de 9
  días), normalizado por el precio.
- **Bandas de Bollinger:** $\%B = \dfrac{P_t - (\mathrm{SMA}_{20} - 2\sigma_{20})}{4\sigma_{20}}$.
- **Volatilidad:** desviación estándar anualizada de 20 días y su cociente con la de 120 días.
- **ATR:** media de 14 días del rango verdadero
  $\max(H_t - L_t,\; |H_t - P_{t-1}|,\; |L_t - P_{t-1}|)$, dividida entre el precio.
- **Volumen relativo:** $\ln(\bar{V}_{5} / \bar{V}_{60})$.
- **Rankings transversales:** percentil del rendimiento a 4 semanas y de la volatilidad entre las 10
  emisoras de esa semana.
- **Mercado:** rendimiento a 4 semanas, volatilidad y distancia a la media de 200 días del IPC, y
  variación a 4 semanas del tipo de cambio USD/MXN.

Todas se calculan con ventanas hacia atrás, de modo que solo usan información disponible al
cierre del viernes en que se toma la decisión.

## 3.3 Modelos

**Regresión logística.** Modela el logaritmo de la razón de momios como función lineal:

$$
\hat{p} = \sigma(\beta_0 + \boldsymbol{\beta}^\top \mathbf{x}) = \frac{1}{1 + e^{-(\beta_0 + \boldsymbol{\beta}^\top \mathbf{x})}},
$$

estimada por máxima verosimilitud con penalización L2
($\min\; -\ell(\boldsymbol\beta) + \frac{1}{2C}\lVert\boldsymbol\beta\rVert^2$, con $C = 0.1$) sobre
variables estandarizadas. La penalización controla la multicolinealidad entre indicadores.

**Random Forest** (Breiman, 2001). Promedia $B = 400$ árboles de decisión, cada uno entrenado con una
muestra *bootstrap* y considerando en cada división un subconjunto aleatorio de variables
($\sqrt{p}$). Cada árbol divide los datos minimizando la impureza de Gini, $G = 1 - \sum_k p_k^2$. El
promedio de árboles poco correlacionados reduce la varianza. Se usan árboles poco profundos
(profundidad 5, al menos 50 observaciones por hoja) para evitar el sobreajuste en datos ruidosos.

**XGBoost** (Chen y Guestrin, 2016). *Gradient boosting* (Friedman, 2001): construye árboles de forma
secuencial, donde cada árbol $f_m$ corrige los errores de los anteriores:

$$
F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta\, f_m(\mathbf{x}), \qquad
\mathcal{L} = \sum_i \ell(y_i, F(\mathbf{x}_i)) + \sum_m \left(\gamma T_m + \tfrac{\lambda}{2}\lVert \mathbf{w}_m \rVert^2\right),
$$

donde $\ell$ es la pérdida logística, $T_m$ el número de hojas y $\mathbf{w}_m$ los valores de las
hojas. Se usan 300 árboles de profundidad 3, tasa de aprendizaje $\eta = 0.03$, submuestreo de 80 %
de observaciones y variables, y regularización $\lambda = 5$.

**Ensamble.** Promedio simple de las tres probabilidades. Combinar modelos con errores parcialmente
independientes reduce la varianza del pronóstico.

**Reglas simples de referencia.** *Momentum 12-1* (comprar las de mayor momento anual) y *Reversión 1
semana* (comprar las que más cayeron la semana anterior). Sirven para saber si el Machine Learning
aporta algo más allá de una regla conocida.

## 3.4 Validación walk-forward con purga

En series de tiempo, la validación cruzada aleatoria es inválida porque entrena con el futuro. Se usa
una ventana creciente: para cada año de prueba $Y \in \{2017, \dots, 2026\}$, los modelos se entrenan
con todas las semanas anteriores a $Y$ y se evalúan sobre las semanas de $Y$. Además, se **purga**
(elimina) la última semana del entrenamiento, porque su objetivo depende del rendimiento de la
primera semana de prueba (López de Prado, 2018). Así, cada pronóstico se hace en las mismas
condiciones que habría tenido un inversionista en tiempo real.

## 3.5 Métricas de capacidad predictiva

- **AUC (área bajo la curva ROC):** probabilidad de que el modelo asigne una probabilidad mayor a una
  observación positiva elegida al azar que a una negativa. Equivale al estadístico de Mann-Whitney
  normalizado. AUC = 0.5 es azar y AUC = 1 es predicción perfecta.
- **Exactitud:** proporción de aciertos con umbral de 0.5.
- **Acierto top-k:** proporción de las $k$ acciones elegidas cada semana que superaron a la mediana.

**Intervalo de confianza por bootstrap por bloques.** Las 10 observaciones de una misma semana están
correlacionadas (comparten el mismo entorno de mercado), por lo que un intervalo que las trate como
independientes sería demasiado estrecho. Se remuestrean **semanas completas** con reemplazo (300
réplicas) y se toman los percentiles 2.5 y 97.5 del AUC.

## 3.6 Estrategia, costos y regla de retención

Cada semana se ordenan las acciones por $\hat{p}_{i,s}$ y se forma un portafolio de pesos iguales con
las $k = 3$ mejores. La **rotación** es $\tau_s = \sum_i |w_{i,s} - w_{i,s}^{-}|$, donde $w^{-}$ son los
pesos de la semana anterior después de moverse con los precios. El rendimiento neto es

$$
r^{\text{neto}}_{s+1} = \sum_i w_{i,s}\, r_{i,s+1} - c\,\tau_s ,
$$

con $c = 0.25\,\%$ por peso operado, un nivel típico de comisión para inversionistas en México.

**Regla de retención (banda).** Una acción que ya está en el portafolio se conserva mientras siga
entre las 5 mejores, y solo se reemplaza si cae fuera. Esto reduce la rotación sin cambiar la
lógica de selección: es una forma de ponderar el costo de operar frente a la ganancia esperada de
cambiar de acción.

## 3.7 Métricas de desempeño

Con rendimientos semanales ($52$ semanas por año): rendimiento anual compuesto, volatilidad anual,
**razón de Sharpe** $(\mathrm{CAGR} - r_f)/\sigma$ con $r_f = 7.5\,\%$, máximo *drawdown* y **ratio de
información** (Grinold y Kahn, 2000):

$$
\mathrm{IR} = \frac{\overline{r_p - r_b}}{\sigma(r_p - r_b)}\sqrt{52},
$$

que mide el rendimiento en exceso sobre la referencia $r_b$ (portafolio de pesos iguales) por unidad
de riesgo activo.

## 3.8 Interpretabilidad: valores SHAP

Los valores SHAP (Lundberg y Lee, 2017) aplican el valor de Shapley de la teoría de juegos cooperativos
(Shapley, 1953) para repartir una predicción entre las variables:

$$
\phi_j = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!\,(|F|-|S|-1)!}{|F|!}
\left[ f_{S \cup \{j\}}(\mathbf{x}) - f_S(\mathbf{x}) \right],
$$

de modo que $f(\mathbf{x}) = \phi_0 + \sum_j \phi_j$. Para modelos de árboles se calculan de forma exacta
y eficiente (*TreeSHAP*). La importancia global de una variable es el promedio de $|\phi_j|$.

# 4. Metodología paso a paso

**Paso 1. Datos.** Se descargan de Yahoo Finance (`data/descargar_datos.py`) precios diarios OHLCV
ajustados de 10 emisoras del IPC con historia completa desde 2012 (AC, ASUR, Bimbo, Cemex, FEMSA,
GAP, Banorte, Grupo México, Kimberly-Clark y Walmex), más el IPC y el tipo de cambio USD/MXN, del 2 de
enero de 2012 al 30 de noviembre de 2026 (3,741 días hábiles). Se verifica que no haya valores nulos
y que el porcentaje de días sin cambio de precio sea bajo (máximo 2.1 %).

**Paso 2. Variables.** Se calculan los 21 indicadores diarios por emisora y se muestrean al último día
hábil de cada semana. El primer año se pierde por las ventanas de 250 días. Resultado: un panel de
7,260 observaciones (emisora-semana) de enero de 2013 a noviembre de 2026.

**Paso 3. Objetivo.** Para cada semana se calcula el rendimiento de la semana siguiente y si supera a
la mediana de las 10 emisoras. La última semana queda sin objetivo y se usa para las señales actuales.

**Paso 4. Entrenamiento walk-forward.** Para cada año de 2017 a 2026 se entrenan los tres modelos con
todas las semanas previas (menos una de purga) y se pronostica el año completo. Resultado: 5,170
predicciones fuera de muestra en 517 semanas.

**Paso 5. Evaluación predictiva.** AUC, exactitud y acierto top-3, con intervalos de confianza por
bootstrap por bloques de semanas, y AUC por año para evaluar la estabilidad.

**Paso 6. Backtest.** Para cada estrategia se calculan tres versiones (sin costos, con costos y con
costos + retención) y se comparan con el portafolio de pesos iguales y el IPC. Se mide la
sensibilidad del rendimiento al costo por operación, de 0 % a 0.40 %.

**Paso 7. Interpretabilidad.** Se entrena XGBoost con todos los datos y se calculan los valores SHAP
sobre una muestra de 2,000 observaciones.

**Paso 8. Señales actuales y dashboard.** Se re-entrenan los modelos con toda la historia, se estiman
las probabilidades para la semana que inicia el 30 de noviembre de 2026 y se exportan los
resultados a `reports/resultados/`. La aplicación de Streamlit (`dashboard/app.py`) permite cambiar el
modelo, el número de acciones, la regla de retención, el costo y el periodo, y recalcula el backtest
en vivo. También se genera una versión estática en HTML (`reports/dashboard.html`).

# 5. Resultados

## 5.1 Capacidad predictiva (2017–2026, fuera de muestra)

| Modelo | AUC | IC 95 % | Exactitud | Acierto top-3 |
|---|---:|:---:|---:|---:|
| Regresión logística | 0.533 | [0.519, 0.548] | 0.524 | 0.533 |
| Random Forest | 0.536 | [0.522, 0.551] | 0.523 | 0.546 |
| XGBoost | 0.528 | [0.514, 0.543] | 0.515 | 0.533 |
| **Ensamble** | **0.533** | **[0.520, 0.549]** | 0.519 | **0.547** |
| Momentum 12-1 | 0.512 | [0.496, 0.528] | — | 0.505 |
| Reversión 1 semana | 0.534 | [0.520, 0.547] | — | 0.545 |

Todos los modelos de Machine Learning tienen intervalos que excluyen 0.5. El AUC del ensamble fue
mayor a 0.5 en 9 de los 10 años. El momento de 12 meses, por sí solo, no es significativo.

![AUC fuera de muestra por año.](../reports/figuras/03_auc_anual.png)

## 5.2 Backtest

| Estrategia | Versión | CAGR | Volatilidad | Sharpe | Máx. drawdown | IR | Rotación |
|---|---|---:|---:|---:|---:|---:|---:|
| Ensamble | Sin costos | 28.2 % | 22.6 % | 0.91 | −37.6 % | 1.10 | 103 % |
| Ensamble | Con costos | 12.1 % | 22.7 % | 0.20 | −39.3 % | 0.03 | 103 % |
| **Ensamble** | **Costos + retención** | **17.7 %** | 22.4 % | **0.45** | −33.5 % | **0.42** | 66 % |
| XGBoost | Costos + retención | 15.3 % | 21.6 % | 0.36 | −44.3 % | 0.23 | 68 % |
| Reversión 1 sem. | Sin costos | 29.4 % | 22.1 % | 0.99 | −36.4 % | 1.19 | 140 % |
| Reversión 1 sem. | Costos + retención | 13.5 % | 22.8 % | 0.26 | −48.0 % | 0.13 | 108 % |
| Momentum 12-1 | Costos + retención | 10.8 % | 20.7 % | 0.16 | −42.1 % | −0.09 | 9 % |
| Pesos iguales (10) | Referencia | 13.0 % | 17.0 % | 0.32 | −29.7 % | — | — |
| IPC | Referencia | 4.6 % | 15.7 % | −0.19 | −35.9 % | — | — |

![Valor de \$100 invertidos en enero de 2017.](../reports/figuras/04_curvas_capital.png)

**Sensibilidad a los costos (Ensamble, top-3):**

| Costo por operación | 0 % | 0.05 % | 0.10 % | 0.15 % | 0.25 % | 0.40 % |
|---|---:|---:|---:|---:|---:|---:|
| Sin retención | 28.2 % | 24.8 % | 21.5 % | 18.3 % | 12.1 % | 3.5 % |
| Con retención | 28.2 % | 26.0 % | 23.9 % | 21.8 % | 17.7 % | 11.7 % |
| Pesos iguales | 13.0 % | 13.0 % | 13.0 % | 13.0 % | 13.0 % | 13.0 % |

## 5.3 Interpretabilidad

Las variables más importantes son el ranking de rendimiento a 4 semanas, la distancia a la media de
200 días, el momento 12-1, las bandas de Bollinger y el RSI. Valores altos de los indicadores de corto
plazo reducen la probabilidad (**reversión de corto plazo**), mientras que valores altos de los de
largo plazo la aumentan (**momento**). El modelo favorece acciones con tendencia anual positiva que
tuvieron un retroceso reciente.

![Valores SHAP de XGBoost.](../reports/figuras/06_shap_resumen.png)

## 5.4 Dashboard

![Dashboard interactivo en Streamlit.](../reports/figuras/07_dashboard.png)

# 6. Conclusiones

1. **Existe una señal predictiva estadísticamente significativa, pero modesta** (AUC 0.533, acierto
   top-3 de 54.7 % contra 50 % del azar), consistente con la idea de que los mercados son eficientes
   pero no perfectamente.
2. **Los costos de transacción son decisivos.** La ventaja teórica de 15 puntos porcentuales anuales
   sobre la referencia desaparece por completo con rebalanceo semanal y una comisión de 0.25 %.
3. **La implementación importa tanto como el modelo.** Con la regla de retención, la estrategia rinde
   17.7 % anual neto de costos contra 13.0 % de la referencia, con mejor Sharpe. Supera a la referencia
   mientras el costo por operación sea menor a aproximadamente 0.3 %.
4. **El Machine Learning aporta estabilidad sobre las reglas simples.** La reversión de 1 semana
   tiene un poder predictivo similar, pero rota demasiado; el modelo, al combinar reversión con
   momento, elige acciones más estables y obtiene un mejor resultado neto.

**Limitaciones.** (i) Riesgo de *data snooping*: se compararon varias estrategias y la regla de
retención fue elegida por el analista; (ii) sesgo de selección y supervivencia en las 10 emisoras;
(iii) no se modelan el *spread* ni el impacto de mercado; (iv) mayor volatilidad y caída máxima que la
referencia; (v) universo pequeño; (vi) los patrones pueden cambiar con el tiempo.

**Trabajo futuro.** Ampliar el universo de emisoras; calibrar la regla de retención solo con datos de
entrenamiento; incorporar variables fundamentales y de sentimiento de noticias; ponderar por
convicción o por riesgo; y aplicar el *Deflated Sharpe Ratio* (Bailey y López de Prado, 2014) para
corregir por el número de estrategias probadas.

# Referencias

- Bailey, D. H., Borwein, J., López de Prado, M. y Zhu, Q. J. (2014). Pseudo-Mathematics and Financial Charlatanism: The Effects of Backtest Overfitting on Out-of-Sample Performance. *Notices of the American Mathematical Society*, 61(5), 458–471.
- Bailey, D. H. y López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality. *The Journal of Portfolio Management*, 40(5), 94–107.
- Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
- Chen, T. y Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.
- Fama, E. F. (1970). Efficient Capital Markets: A Review of Theory and Empirical Work. *The Journal of Finance*, 25(2), 383–417.
- Friedman, J. H. (2001). Greedy Function Approximation: A Gradient Boosting Machine. *The Annals of Statistics*, 29(5), 1189–1232.
- Grinold, R. y Kahn, R. (2000). *Active Portfolio Management* (2.ª ed.). McGraw-Hill.
- Gu, S., Kelly, B. y Xiu, D. (2020). Empirical Asset Pricing via Machine Learning. *The Review of Financial Studies*, 33(5), 2223–2273.
- Jegadeesh, N. (1990). Evidence of Predictable Behavior of Security Returns. *The Journal of Finance*, 45(3), 881–898.
- Jegadeesh, N. y Titman, S. (1993). Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency. *The Journal of Finance*, 48(1), 65–91.
- Lehmann, B. N. (1990). Fads, Martingales, and Market Efficiency. *The Quarterly Journal of Economics*, 105(1), 1–28.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Lundberg, S. M. y Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems*, 30.
- Shapley, L. S. (1953). A Value for n-Person Games. En *Contributions to the Theory of Games II*, 307–317. Princeton University Press.
- Wilder, J. W. (1978). *New Concepts in Technical Trading Systems*. Trend Research.
