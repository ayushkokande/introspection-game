# Paper build and run record

Run the commands from `analysis/hypothesis_review/paper/`. All steps used local CPU processing. No model inference, training, checkpoint edits or GPU jobs were performed. The GPU balance was not found.

| Command | Inputs and settings | Seeds | GPU hours |
|---|---|---|---:|
| `python -B make_figures.py` | Existing review tables, verification logs and two-choice answer groups in [SOURCES.md](SOURCES.md). Exclude the dev-shared stem for the new descriptive subset. | Stored training seeds 0–4 and decoding seed 0. No new draws. | 0 |
| `tectonic -C --keep-logs --keep-intermediates --outdir build paper.tex` | Local TeX cache after fetching missing packages. Copy the successful `build/paper.pdf` to `paper.pdf`. | None | 0 |
| `python -B audit_prose.py` | Manuscript text and editing checks in the script. [Saved output](prose_checks.json). | None | 0 |
| `python -B check_paper.py` | [Numerical checks](paper_checks.json), embedded fonts, letter pages, margins, references, build log and source archive. | None | 0 |
| `cd build/standalone && tectonic -C paper.tex` | Extracted `paper-source.zip`. PyMuPDF comparison found the same text and rendered pixels as the working PDF on every page. | None | 0 |

To rebuild from scratch in the project, create `build/` first, then run the first four commands in order, copying the compiled PDF to the paper directory before the last check. Omit `-C` on first use if Tectonic needs to fetch packages. The scripts require Python, NumPy, Matplotlib and PyMuPDF. To edit without the data, extract [paper-source.zip](paper-source.zip) and compile [paper.tex](paper.tex) with BibTeX. The figures are already included.

The final run used 0 GPU hours in total. Development runs included the same commands, TeX dependency checks, a corrected whitespace check on table rows and visual inspection of the rendered pages. They did not generate additional model predictions.
