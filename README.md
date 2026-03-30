# AlphaML — Evaluación comparativa de algoritmos de machine learning en la gestión de carteras bajo restricciones minoristas

**Autor:** Facundo Cuello  
**Institución:** BCR Capacita — Bolsa de Comercio de Rosario, Programa de Formación 4° Etapa (2026)  
**Tutor:** Carlos Ruben Domenje

---

## Descripción

Este repositorio contiene el pipeline empírico completo del trabajo final de posgrado. El estudio compara cuatro algoritmos de machine learning —Ridge, Lasso, Random Forest y MLP— aplicados a la construcción de carteras long-only sobre el universo del S&P 500, evaluando su desempeño neto de costos de transacción bajo condiciones realistas de un inversor minorista.

**Pregunta de investigación:** ¿puede un inversor minorista, con acceso a datos públicos y capacidad computacional convencional, implementar algoritmos de ML capaces de generar alpha ajustado por riesgo frente a estrategias pasivas?

**Hallazgo principal:** Ridge —el modelo más parsimonioso del grupo— exhibió el mayor Sharpe (1,17) y el mayor alpha estimado (33,8%), superando a modelos de mayor complejidad neto de costos de transacción.

---

## Resultados principales

| Estrategia     | CAGR (%) | Sharpe | Max DD (%) | Alpha (%) | Rotación (%) |
|----------------|----------|--------|------------|-----------|--------------|
| SPY B&H        | 13.9     | 0.99   | -23.9      | 0.0       | —            |
| EW Universo    | 17.2     | 1.14   | -23.2      | 2.9       | —            |
| **Ridge**      | **31.2** | **1.17** | -28.8   | **33.8**  | 68.0         |
| Lasso          | 16.0     | 0.99   | -21.2      | 17.9      | 5.0          |
| Random Forest  | 25.3     | 0.87   | -46.2      | 33.0      | 53.2         |
| MLP            | 22.1     | 0.90   | -32.8      | 27.3      | 85.5         |

Período out-of-sample: enero 2010 – febrero 2026 (194 meses). Costos: 20 bps round-trip.

---

## Estructura del repositorio

```
alphaML/
│
├── README.md
├── requirements.txt
│
├── data/                        # Generado al correr los scripts
│   └── .gitkeep
│
├── outputs/                     # Gráficos y tablas generados
│   └── .gitkeep
│
└── src/
    ├── 01_data_download.py      # Descarga precios S&P 500 desde Yahoo Finance
    ├── 02_data_cleaning.py      # Limpieza y retornos mensuales
    ├── 03_features.py           # Ingeniería de features (momentum, volatilidad)
    ├── 04_target.py             # Definición del target (retorno forward t+1)
    ├── 05_walkforward.py        # Generación de splits walk-forward
    ├── 06_baselines.py          # Baselines SPY y equal-weight
    ├── 07_models.py             # Entrenamiento walk-forward (Ridge/Lasso/RF/MLP)
    ├── 08_portfolio.py          # Construcción de carteras top-10 + costos
    ├── 09_metrics.py            # Métricas de evaluación (Sharpe, alpha, IR, DD)
    ├── 10_feature_importance.py # Importancia de features por modelo
    ├── 11_plots.py              # Curvas de equity y gráficos para el paper
    └── 12_run_pipeline.py       # Script maestro — corre todo en orden
```

---

## Requisitos

- Python 3.9 o superior
- pip

```bash
pip install -r requirements.txt
```

---

## Instrucciones de ejecución

### Opción A — Pipeline completo (recomendado)

```bash
# Clonar el repositorio
git clone https://github.com/tu-usuario/alphaML.git
cd alphaML

# Instalar dependencias
pip install -r requirements.txt

# Correr todo el pipeline de una vez
python src/12_run_pipeline.py
```

Tiempo estimado: **45–60 minutos** (dominado por descarga de datos ~20 min y entrenamiento ~18 min).

### Opción B — Scripts individuales en orden

```bash
python src/01_data_download.py
python src/02_data_cleaning.py
python src/03_features.py
python src/04_target.py
python src/05_walkforward.py
python src/06_baselines.py
python src/07_models.py
python src/08_portfolio.py
python src/09_metrics.py
python src/10_feature_importance.py
python src/11_plots.py
```

### Retomar desde un paso específico

```bash
# Si ya tenés los datos descargados y querés retomar desde el paso 3:
python src/12_run_pipeline.py --from 3

# Si solo querés regenerar los gráficos:
python src/12_run_pipeline.py --only 11
```

---

## Archivos generados

| Archivo                        | Descripción                                    |
|-------------------------------|------------------------------------------------|
| `data/prices.parquet`          | Precios diarios ajustados (504 tickers × 5090 días) |
| `data/monthly_returns.parquet` | Retornos mensuales (425 tickers × 242 meses)  |
| `data/features.parquet`        | Features mensuales (121.968 observaciones)     |
| `data/dataset.parquet`         | Features + target (97.150 observaciones limpias) |
| `data/splits.json`             | 194 ventanas walk-forward                      |
| `data/predictions.parquet`     | Predicciones OOS (82.402 filas × 4 modelos)   |
| `outputs/equity_curves.png`    | Curvas de equity 2010–2026                    |
| `outputs/metrics_table.png`    | Tabla de métricas formateada                  |
| `outputs/feature_importance.png` | Importancia de features por modelo          |
| `outputs/metrics_summary.csv`  | Métricas completas en formato tabular         |

---

## Metodología resumida

- **Universo:** ~425 acciones del S&P 500 (composición marzo 2026) + SPY como benchmark
- **Período:** datos desde 2006; análisis out-of-sample 2010–2026
- **Features:** momentum 1m, 3m, 12m; volatilidad 1m, 3m; ratio retorno/volatilidad 3m
- **Validación:** walk-forward expandible, 36 meses mínimo de training, 194 ventanas
- **Cartera:** top-10 acciones por predicción, equal-weight, rebalanceo mensual
- **Costos:** 20 bps round-trip por operación (representativo de broker minorista)
- **Benchmarks:** SPY Buy & Hold y cartera igual-ponderada del universo completo

---

## Nota sobre reproducibilidad

Los datos se descargan en tiempo real desde Yahoo Finance vía `yfinance`. Los precios históricos ajustados pueden variar levemente entre descargas por ajustes retroactivos de dividendos y splits. Los resultados reportados en el paper corresponden a una descarga realizada en marzo 2026. Diferencias menores en los resultados son esperables si se ejecuta el pipeline en una fecha posterior.

---

## Limitaciones declaradas

- **Survivorship bias:** se usa la composición actual del S&P 500; empresas eliminadas durante el período no están incluidas
- **Hiperparámetros fijos:** sin grid search ni optimización
- **Período alcista:** 2010–2026 incluye un ciclo de mercado favorable; resultados pueden no generalizarse
- **Alpha sin ajuste multifactorial:** el alpha de Jensen no controla por factores Fama-French

---

## Cita

```
Cuello, F. (2026). Evaluación comparativa de algoritmos de machine learning
en la gestión de carteras bajo restricciones minoristas.
Trabajo final, Programa de Formación 4° Etapa, BCR Capacita,
Bolsa de Comercio de Rosario.
```

---

## Licencia

MIT License — libre uso con atribución.
