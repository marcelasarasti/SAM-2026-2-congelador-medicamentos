# SAM 2026-2 · Examen 3 — Kalman lineal vs. filtro de partículas (congelador de medicamentos)

Rama de entrega: [`examen-3`](https://github.com/marcelasarasti/SAM-2026-2-congelador-medicamentos/tree/examen-3) · **Simulador elegido: Simulador de referencia para el examen 3** (`reference/simulador_referencia_examen_3.py`, material suministrado por el docente, copiado SIN modificar). No se usó el gemelo del examen 2.

Grupo: Marcela Sarasti y Julian García · Commit entregado: [HASH] · Video (no listado): [URL]

## Estructura
- `reference/` simulador suministrado y su LEEME (procedencia).
- `src/sam_e3/` — `model.py` (A,B, discretización exacta por Van Loan, observabilidad), `kf.py` (Kalman con forma de Joseph), `pf.py` (bootstrap, log-pesos, remuestreo sistemático si Nef<N/2), `metrics.py` (RMSE, cobertura, estabilidad, alarma), `io.py`, `experiment.py`.
- **Separación:** los filtros solo reciben `load_measurements` (t, q, Te, z, puerta si es nominal). `load_truth` (Tp y puerta real) se llama solo en `experiment.score`/métricas.
- `configs/config.json` — x0, P0, Q (conocida / cerrada), R. `configs/R_derivado.json` sale de `scripts/derive_R.py`.
- `scripts/` — `derive_R.py`, `tune.py` (solo semillas 101-105), `run_experiments.py {dev|test}`, `summarize.py`, `make_table.py`, `make_figures.py`.
- `tests/test_model.py` — pruebas físicas mínimas (equilibrio, calentamiento, más extracción enfría más, puerta, retardo, convergencia RK4 vs exacta, observabilidad).
- `tests/test_filtros.py` — pruebas de los filtros (un paso de Kalman contra las fórmulas, Joseph simétrica y semidefinida positiva, canales ausentes, sin datos, pesos estables del PF, remuestreo sistemático y consistencia PF–KF en el caso lineal gaussiano).
- `results/` — `per_run_{dev,test}.csv`, `tuning_dev.csv`, `diagnosticos.json`, `tabla_test.tex`, figuras.
- `report/` — fuente LaTeX del informe.

## Ejecución
```bash
pip install -r requirements.txt
./run_all.sh            # genera datos (semillas 101-105 y 201-205, 4 escenarios), ajusta, evalúa, figuras, pruebas
python scripts/summarize.py test
```
Semillas: desarrollo 101–105 (Q y R se fijan aquí), prueba 201–205 (parámetros congelados antes). El PF usa `numpy.random.default_rng(seed)` con semilla determinista.

## Declaración de uso de IA
Se usó Claude (Anthropic) como apoyo para escribir el código base, los scripts y el borrador del informe. Los resultados se verificaron con las 16 pruebas automáticas (incluido un paso de Kalman contra las fórmulas y la consistencia PF–KF en el caso lineal gaussiano), con una integración RK4 independiente de la discretización exacta y con la revisión del código. Ambos integrantes revisaron el código y pueden explicarlo.

## Contribuciones
| Integrante | Aportes | Commits principales |
|---|---|---|
| Marcela Sarasti | Modelo y discretización (`model.py`), Kalman lineal con forma de Joseph (`kf.py`), lectura de datos (`io.py`), pruebas físicas del modelo, derivación de R, configuración y simulador de referencia | Commits de modelo, Kalman, configuración y referencia |
| Julian García | Filtro de partículas bootstrap (`pf.py`), métricas y alarma (`metrics.py`), ejecución de experimentos (`experiment.py`), pruebas de los filtros, scripts de ajuste de Q, experimentos, resumen, tabla y figuras, resultados, informe y script de reproducción | Filtro de partículas; Métricas; Scripts; Resultados; Informe |
