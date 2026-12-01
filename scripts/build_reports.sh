#!/usr/bin/env sh
set -eu
task_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
build_dir="$task_root/.cache/latex-reports"
for kind in portfolio professor; do
    source="$task_root/report/latex/ComplainSense-$kind-report.tex"
    if [ "$kind" = professor ] && [ ! -f "$source" ]; then
        continue
    fi
    latexmk -cd -pdf -interaction=nonstopmode -halt-on-error -outdir="$build_dir" "$source"
    case "$kind" in
        portfolio) destination="$task_root/report" ;;
        professor) destination="$task_root/report/submission" ;;
    esac
    mkdir -p "$destination"
    cp "$build_dir/ComplainSense-$kind-report.pdf" "$destination/"
done
