# The Cost of Discarding Model History in Few-Shot Image Classification

## Build the manuscripts

In Overleaf, import the source ZIP, select pdfLaTeX and set **main.tex** as the main document. Select **supplement.tex** instead to build the separate anonymous supplement. Both documents use the same unmodified IEEE SPS conference class. The project includes the reference database, numeric table rows, vector plots and both source photographs. It can be typeset without Python, a network connection or the training data.

For a local build, use a recent TeX Live installation with latexmk, pdfLaTeX, BibTeX and IEEEtran.bst. Run these commands from this directory.

    latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
    latexmk -pdf -interaction=nonstopmode -halt-on-error supplement.tex

The verified build uses TeX Live 2026. The review PDF is six US Letter pages including references. A reader copy can be produced in a separate directory by inserting the command \nolinenumbers on its own line immediately after \maketitle in main.tex. The review PDF retains line numbers.

## Template and assets

The [ICME 2027 author instructions](https://2027.ieeeicme.org/authors/initial-author-instructions) link to the [IEEE SPS template](https://www.overleaf.com/latex/templates/ieee-signal-processing-society-conference-and-workshop-template/xdqvgfmfghwj). The supplied ieeeconf.cls identifies itself as version 1.1 dated 2026/11/02, distributed under LPPL 1.3c. The class SHA-256 is 77950d4bb10945d218da497a94db5c880545ee5f0d9358f1cf0fbeac2d74ddc8. The document preambles change the displayed anonymous byline to the wording requested by ICME. They preserve the class layout, fonts, column widths, margins and anonymous affiliation line.

See [ASSET-CREDITS.md](ASSET-CREDITS.md) for the Caltech Camera Traps identifiers, attribution and data license. Keep the attribution with the photographs. The two acknowledgments identify the generated portions of the study. Human authors should independently review the work, confirm authorship and update that disclosure to reflect their final contributions.
