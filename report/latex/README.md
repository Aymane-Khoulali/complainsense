# ComplainSense LaTeX report

Authors: Aymane Khoulali and Ghizlane Chahid.
Supervisor: **Pr. Youness ELMARHRAOUI**.

Build the comprehensive report from the repository root:

```sh
sh scripts/build_reports.sh
```

Install TeX Live with latexmk, pdflatex, TikZ, booktabs, tabularx, microtype
and Latin Modern. The script uses the figures in `report/figures/` and writes
the portfolio PDF to `report/`. Intermediate files stay in `.cache/latex-reports/`.
The professor edition is distributed separately.
