# Compiling the manuscripts

Use pdfLaTeX with BibTeX on main.tex for the six-page review manuscript. The two-page supplement.tex is independent. For a local build, run the following commands in this directory.

    latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
    latexmk -pdf -interaction=nonstopmode -halt-on-error supplement.tex

The self-contained source bundle includes numeric table rows and vector figures. Re-running the Python code is optional. Make main.tex the main document when importing the ZIP into Overleaf.

The [ICME 2027 author instructions](https://2027.ieeeicme.org/authors/initial-author-instructions) link to the [IEEE SPS template](https://www.overleaf.com/latex/templates/ieee-signal-processing-society-conference-and-workshop-template/xdqvgfmfghwj). The included ieeeconf.cls identifies itself as v1.1 dated 2026/11/02. The template is distributed under LPPL 1.3c. The class is unchanged. The two sources replace the default anonymous byline with the ICME wording. The acknowledgment is included explicitly to identify AI-generated content without author information. Check the final disclosure against the actual contributions and the current venue policy.
