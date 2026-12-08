# Manuscript assets

Every number, table and figure in `paper/` is generated from the benchmark outputs (the `results/` tree of
the HPC runs and the `logs/` of the analysis jobs); nothing is typed by hand.

```bash
# from the repository root, with the results archive unpacked into ./results and ./logs
python paper/analysis/lucj_variants.py results 1000      # LUCJ-variant sensitivity -> results/lucj_variants.json
python paper/analysis/make_assets.py results logs        # figures/, tables/, numbers.json
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

`paper/numbers.json` holds every quantity quoted in the text, for checking.
