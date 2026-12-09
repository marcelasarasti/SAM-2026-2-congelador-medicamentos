#!/usr/bin/env bash
# Reproduce todo el examen 3 (≈3 min). Requiere Python 3.10+ y requirements.txt.
set -e
for s in 101 102 103 104 105 201 202 203 204 205; do
  for sc in nominal puerta_oculta perdida falla; do
    python reference/simulador_referencia_examen_3.py --seed $s --scenario $sc --out data > /dev/null
  done
done
python scripts/derive_R.py          # R por propagación -> configs/R_derivado.json
python scripts/tune.py              # Q con semillas 101-105 (lento); ya congelado en configs/config.json
python scripts/run_experiments.py dev
python scripts/run_experiments.py test
python scripts/summarize.py test
python scripts/make_table.py && python scripts/make_figures.py
pytest -q tests
