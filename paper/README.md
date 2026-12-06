# Cone-RaBitQ Manuscript (`paper/`)

Double-blind camera-ready LaTeX manuscript, reproducible figure/table pipeline, and bibliography for **Cone-RaBitQ**.

## Reproducing Figures, Tables & PDF

```bash
# 1. Regenerate all 4 vector PDF figures & paper/tables/results_tables.tex from out/*.json
uv run --with matplotlib --no-sync python paper/generate_artifacts.py

# 2. Compile official PVLDB Vol. 20 submission PDF -> out/cone_rabitq_pvldb_v20.pdf
(cd paper/pvldb && tectonic -X compile main_pvldb.tex --outdir ../../out)

# 3. Compile standalone double-blind PDF -> out/main.pdf (or named arXiv via main_arxiv.local.tex)
tectonic -X compile paper/main.tex --outdir out
# tectonic -X compile paper/main_arxiv.local.tex --outdir out
```

All numeric entries in `paper/tables/results_tables.tex` and `paper/figures/*.pdf` are generated deterministically from the Phase 2 JSON reports (`out/ablation_*.json`, `out/rag_case_study.json`, `out/haar_vs_fast_768d.json`).
