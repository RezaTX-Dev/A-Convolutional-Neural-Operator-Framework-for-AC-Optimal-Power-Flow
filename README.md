# CNO / Operator Lab

A self-contained, static microsite documenting a CNO framework for AC optimal power flow. Built with semantic HTML, CSS, vanilla JavaScript and native SVG; no framework, backend or build system is required. Open `index.html` through a static web server for the interactive source viewer (which fetches `code.py`), or use the direct download link on `code.html`.

The bundled `code.py` is copied byte-for-byte from the supplied source. It is an all-in-one PGLib-OPF/PYPOWER program that can download PGLib cases and calls PYPOWER `runopf` for data labels. It has **not** been run. The pages disclose the 9-generated-feature / 10-helper-input discrepancy and table 20–22 limitations; no result tables or scores are supplied.

The two generated image URLs are preserved in `index.html`; if either image fails to load, JavaScript switches to the original local SVG in `assets/`. All page, asset and source links are relative to this directory. No author, affiliation, email or keyword metadata is asserted.
