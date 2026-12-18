# Long-run stage-cost reversals in stochastic MPC

A shared tail parameter can reverse the stage-cost ordering of stochastic and nominal MPC even with the true disturbance law. The supplement also analyzes a feasible baseline repair.

- [Paper PDF](manuscript/manuscript.pdf) and [TeX source](manuscript/manuscript.tex)
- [Supplement PDF](manuscript/proof-supplement.pdf) and [TeX source](manuscript/proof-supplement.tex)

## Reproduce the checks

Run from the repository root with Python 3.13 and assertions enabled. The checks use the standard library.

```sh
python reproduction/verify_extensions.py
python reproduction/verify_strong_reversal.py
python reproduction/verify_sector_reversal.py
python reproduction/verify_coupled_headroom.py
```

Run the extension checks first. The remaining scripts cover the stronger scalar reversal, the hard input sector in S13 and the coupled model in S14. The sector example certifies a conservative lower bound above 2.58% and above 2.00% after the specified relaxation.

## Build the PDFs

With pdfLaTeX and BibTeX on PATH, run `./manuscript/build-pdfs.ps1 -BuildDirectory ./build` in PowerShell from the repository root. The build resolves the references and copies both PDFs into `manuscript/`.

[Original papers and statements](SOURCES.md)

## Lean checks

From [formal](formal), use Lean 4.36.0 and the pinned Mathlib revision.

```sh
lake exe cache get
lake build
```

The module checks finite-support identities and bounds. The paper supplies the long-run arguments.
