# Cone-RaBitQ Manuscript (`paper/`)

Double-blind camera-ready LaTeX manuscript, reproducible figure/table pipeline, and bibliography for **Cone-RaBitQ**.

## Reproducing Figures, Tables & PDF

```bash
# 1. Regenerate all 4 vector PDF figures & paper/tables/results_tables.tex from out/*.json
uv run --with matplotlib --no-sync python paper/generate_artifacts.py

# 2. Compile double-blind submission PDF -> out/main.pdf (default anonymous mode)
tectonic -X compile paper/main.tex --outdir out
# Or compile named arXiv / camera-ready PDF using gitignored paper/author_info.local.tex:
# tectonic -X compile paper/main_arxiv.local.tex --outdir out
# Or using standard TeX Live / MiKTeX:
# (cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main)
```

All numeric entries in `paper/tables/results_tables.tex` and `paper/figures/*.pdf` are generated deterministically from the Phase 2 JSON reports (`out/ablation_*.json`, `out/rag_case_study.json`, `out/haar_vs_fast_768d.json`).
