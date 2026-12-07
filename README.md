# SAM 2026-2 · Examen 2 — Gemelo digital e incertidumbre (congelador de medicamentos)

Rama de entrega: `examen-2` · Grupo: [NOMBRES] · Commit entregado: [HASH] · Video (no listado): [URL]

## Estructura
- `src/sam_e2/twin.py` — gemelo vectorizado: balances de energía, discretización exacta por modo de puerta (Van Loan), RK4/Euler para comprobar, termostato, falla, aperturas manual y aleatorias, realizaciones aleatorias (`sample_realizations`).
- `src/sam_e2/chain.py` — RTD, NTC, pared, divisor, ADC 16 bit, reconstrucción de V, inversión, calibración (−40…−10 °C) y resolución.
- `scripts/step1_twin.py … step5_experiments.py` — un script por paso del enunciado; `make_figs.py`, `build_report.py`.
- `tests/test_twin.py` — 9 pruebas (equilibrio, calentamiento, extracción, puerta, retardo, convergencia de paso, termostato, inversión, saturación, calibración).
- `results/` — JSON con todas las cifras del informe, `v1_gemelo_comprobado.npz` (primera versión comprobada), figuras.
- `report/` — fuente LaTeX (`plantilla_e2.tex` → `informe_e2.tex`).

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
Claude (Anthropic) generó el código base y borradores; el grupo debe verificar y poder explicar todo (ajustar este texto a lo que hizo cada integrante).

## Contribuciones (completar)
| Integrante | Aportes | Commits |
|---|---|---|
| | | |
