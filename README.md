# SAM 2026-2 · Examen 2 — Gemelo digital e incertidumbre (congelador de medicamentos)

Rama de entrega: [`examen-2`](https://github.com/marcelasarasti/SAM-2026-2-congelador-medicamentos/tree/examen-2) · Grupo: Marcela Sarasti y Julian García · Commit entregado: [HASH] · Video (no listado): [URL]

## Estructura
- `src/sam_e2/twin.py` — gemelo vectorizado: balances de energía, discretización exacta por modo de puerta (Van Loan), RK4/Euler para comprobar, termostato, falla, aperturas manual y aleatorias, realizaciones aleatorias (`sample_realizations`).
- `src/sam_e2/chain.py` — RTD, NTC, pared, divisor, ADC 16 bit, reconstrucción de V, inversión, calibración (−40…−10 °C) y resolución.
- `scripts/step1_twin.py … step5_experiments.py` — un script por paso del enunciado; `make_figs.py`, `build_report.py`.
- `tests/test_twin.py` — 9 pruebas: 6 del gemelo (equilibrio, calentamiento con retardo del producto, mayor extracción enfría más, la puerta aporta calor, convergencia del paso, histéresis del termostato) y 3 de la cadena (inversión exacta, saturación con sensor abierto, la calibración elimina el sesgo).
- `results/` — JSON con todas las cifras del informe, `v1_gemelo_comprobado.npz` (primera versión comprobada), figuras.
- `report/` — fuente LaTeX: `plantilla_e2.tex` tiene marcadores `@@…@@` y `build_report.py` los llena con `results/*.json` para generar `informe_e2.tex`. El texto se edita en la plantilla.

## Ejecución
```bash
pip install -r requirements.txt
./run_all.sh
```
Todo es simulación en proceso (no hay datos externos). Semillas de desarrollo 101–105 (fijan σ de cada canal y los pesos de la fusión) y de prueba 201–205 (todas las métricas finales). Un diseño A/B usa exactamente las mismas realizaciones.

## Decisiones declaradas
- Umbral de alerta de Tp (−23 °C) y de recuperación (≤ −24 °C): criterios del grupo, no normativos; con [−50,−15] °C no hay excursiones.
- Calibración: 60 muestras por baño; referencia con error común por baño σ=0,05 °C; la pared se calibra por desplazamiento.
- Intervalo por canal: ±1,96 σ del canal estimada solo en desarrollo.

## Uso de IA
Se usó Claude (Anthropic) como apoyo para escribir el código base y borradores del informe. Los resultados se verificaron con las 9 pruebas automáticas, con una integración RK4 independiente de la discretización exacta y con la comparación entre la propagación analítica (J Σ Jᵀ) y Monte Carlo. Ambos integrantes revisaron el código y pueden explicarlo.

## Contribuciones
| Integrante | Aportes | Commits principales |
|---|---|---|
| Marcela Sarasti | Gemelo digital (balances, discretización exacta, termostato, puerta), cadena de medición y calibración, pruebas automáticas | Gemelo digital y cadena de medición con pruebas |
| Julian García | Propagación de incertidumbre (J Σ Jᵀ frente a Monte Carlo, régimen de validez), experimentos A/B/C, falla de 2 h, convergencia y validación por canal, figuras, script de reproducción y generación del informe | Paso 4; Pasos 5-6; Figuras; Script de reproducción; Plantilla del informe |
