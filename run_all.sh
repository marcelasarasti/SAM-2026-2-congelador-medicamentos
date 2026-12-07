#!/usr/bin/env bash
# Reproduce todo el examen 2 (≈2 min). Semillas: desarrollo 101-105, prueba 201-205 (fijas en scripts/step5_experiments.py).
set -e
pytest -q tests
python scripts/step1_twin.py          # pasos 1-2: gemelo, pruebas físicas, paso 1 s vs 0,5 s, puerta manual y aleatoria
python scripts/step3_chain.py         # paso 3: cadena de medición, resolución, saturación, calibración/validación
python scripts/step4_propagation.py   # paso 4: J Σ J^T vs Monte Carlo, régimen de validez
python scripts/step5_experiments.py   # pasos 5-6: sello nominal / fuga x2 / mejora de medición, falla, convergencia
python scripts/make_figs.py
python scripts/build_report.py        # genera report/informe_e2.tex desde results/*.json
