# Cone-RaBitQ Technical Report (`paper/`)

Standalone LaTeX technical report, deterministic figure/table pipeline, and bibliography for **Cone-RaBitQ** (Jordan D. Endres, December 2026).

## Reproducing Figures, Tables & PDF

```bash
# 1. Regenerate all 4 vector PDF figures & paper/tables/results_tables.tex from out/*.json
uv run --with matplotlib --no-sync python paper/generate_artifacts.py

# 2. Compile standalone Technical Report PDF -> out/Cone-RaBitQ-Technical-Report.pdf
(cd paper && tectonic -X compile main.tex --outdir ../out && mv ../out/main.pdf ../out/Cone-RaBitQ-Technical-Report.pdf)
```

All numeric entries in `paper/tables/results_tables.tex` and `paper/figures/*.pdf` are generated deterministically from the benchmark JSON reports (`out/ablation_*.json`, `out/rag_case_study.json`, `out/haar_vs_fast_768d.json`).
