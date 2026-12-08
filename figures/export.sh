#!/bin/sh
# Assemble the shared preamble plus every parts/*.tex listed in parts-order.txt.
# Each part is one tightly cropped PDF page. A part whose first line is
# '%out chapter/name' is exported to notes/chapter/images/name.svg.
set -eu
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
{
    cat preamble.tex
    echo '\begin{document}'
    for part in $(cat parts-order.txt); do cat "parts/$part.tex"; done
    echo '\end{document}'
} > "$work/chapters.tex"
pdflatex -halt-on-error -interaction=nonstopmode -output-directory="$work" "$work/chapters.tex" >/dev/null
page=0
for part in $(cat parts-order.txt); do
    page=$((page + 1))
    out=$(sed -n 's/^%out //p' "parts/$part.tex" | head -1)
    [ -n "$out" ] || continue
    pdftocairo -svg -f "$page" -l "$page" "$work/chapters.pdf" "$work/image.svg"
    mkdir -p "../notes/${out%/*}/images"
    mv "$work/image.svg" "../notes/${out%/*}/images/${out#*/}.svg"
done
echo "exported"
