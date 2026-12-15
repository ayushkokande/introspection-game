# Manuscript revision log

All commands use the `analysis/hypothesis_review/overleaf` directory. No model training, inference, additional sampling, remote jobs or new judge calls were launched. Total additional GPU hours were 0, recorded in [build_checks.json](build_checks.json).

| Command | Inputs and settings | Outcome |
| --- | --- | --- |
| `python -B group_counts.py` | Existing verification Vote and Gold samples, training seeds 0–4. Read the saved arguments for group and batch sizes. Reconstruct first-occurrence tie breaks, reward arrays and logged agreement. Count groups per eight-update window. No random draws. | [Pooled and per-seed counts](group_counts.json) agree with the logs. |
| `python -B check_results.py` | Saved study tables and reports. Verify the preamble and abstract against the previous local source, check figures, inspect seed coverage and match printed results against the [source map](README.md). | [Numerical checks](result_checks.json) passed. |
| `tectonic --keep-logs --keep-intermediates --outdir build main.tex` | Local TeX and BibTeX. Repeated after editorial and page-fit changes. | The final build passed without typesetting warnings. |
| `python -B build.py` | Repeats the above, packages the sources, tests a clean extraction and a replacement body with the existing figures and style, then renders pages with Poppler. No random draws. | [Rendered pages](build_checks.json) match across all builds. |

Rebuild from the original workspace with Python, PyMuPDF, Tectonic and Poppler. The portable archive needs only LaTeX and BibTeX. The earlier working copy and experiment data remain separate.
