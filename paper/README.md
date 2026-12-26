# Paper scaffold

Edit `main.tex` and add verified citations to `references.bib`.
The included ACL style file is from the official ACL style repository.
The draft uses anonymous review formatting. Set the ACL package option to
`final` when preparing a non-anonymous version.

The paper reports Welsh results. English experiments are maintained separately.
Verify metrics, decoding implementations, data provenance and all citations
before submission. See the TODO comments throughout the manuscript.

Compile with a TeX distribution and BibTeX:

```sh
cd paper
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

The ACL bibliography style file `acl_natbib.bst` must be available locally.
