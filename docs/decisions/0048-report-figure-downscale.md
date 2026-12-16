# 0048. Report PDF under 1 MB: JPEG figures and an untagged Chromium print

- Status: Accepted
- Date: 2026-12-16

## Context

`reports/report.pdf` was 2,149,796 bytes. The repository rule for committed binaries is under
1 MB (Linear VES-8). `scripts/build_report_pdf.sh` runs pandoc to a standalone HTML file with
the figures embedded, then prints it with headless Chromium.

Measured on this machine, with the original script (the committed PDF was built elsewhere and has
33 pages; this build has 41 pages, so the page count is an environment difference, not a content
change):

- The original script gives 2,339,669 bytes and 41 pages.
- The 18 PNG figures are embedded at native size, about 1.3 MB of image data. Chromium decodes
  each PNG and writes it as raw RGB with Flate, so palette reduction of the PNG files does not
  shrink the PDF.
- Chromium's default print is a tagged PDF. With tagging on, the structure tree is 4,287
  objects, about 380 KB, and the rest of the text and fonts about 0.2 MB.
- Chromium passes JPEG data through unchanged (`DCTDecode`).

Legibility at 100 % zoom (96 dpi) was checked by rendering report pages 8 (training curves),
13 (error against horizon), 15 (coverage against nominal) and 25 (harbour case) and reading them:
axis labels, tick labels and legends are readable. The skill-against-CV figure on page 14 was
not readable at first; its fix is in the Consequences section. The 1,000 px cap is the largest
setting tested that keeps the PDF under the limit with these figures; the figures are saved at
150 dpi, so 1,000 px is about 6.7 in of print width. The page body is 17 cm, about 643 CSS px
at 96 dpi.

## Options considered

1. **Downscale and palette-reduce the PNG figures, keep the CLI print.** Simple. ImageMagick
   `-resize` and `-colors` (<https://imagemagick.org/>). Does not work:
   Chromium writes the figures as RGB, so the PDF stays above 1.9 MB.
2. **Downscale the figures to JPEG, keep the tagged CLI print.** ImageMagick `-resize` and
   `-quality` (<https://imagemagick.org/>). Tested at 800 px and quality 70:
   1,510,719 bytes. The tag tree and the text overhead leave too little room for the images.
3. **JPEG figures, and print with the DevTools `Page.printToPDF` call with
   `generateTaggedPDF: false`.** Tested: 922,904 bytes at 800 px and quality 70, and 942,300 bytes
   at 1,000 px and quality 65 (the chosen setting), 41 pages, 18 images. Chromium reference:
   <https://chromedevtools.github.io/devtools-protocol/tot/Page/#method-printToPDF>.
4. **Post-process with Ghostscript** (`-dPDFSETTINGS=/ebook` downsamples and recompresses). Would
   work, but it is not installed on a fresh clone, and the brief requires the script to work
   without it. <https://www.ghostscript.com/>
5. **Post-process with pypdf.** Tested on the tagged output: compressing the content streams and
   removing duplicate objects gave no reduction (1.93 MB to 1.95 MB). pypdf does not write object
   streams, so the tag tree stays uncompressed. <https://pypdf.readthedocs.io/>

## Decision

Option 3. `scripts/build_report_pdf.sh`:

- copies the figures that `report.md` links into a temp directory and writes them as JPEG, at most
  `REPORT_FIG_MAX_PX` (default 1000) pixels on the long side, at quality `REPORT_FIG_JPEG_QUALITY`
  (default 65). The committed files in `reports/figures/` are not changed;
- prints through a small Node script that calls `Page.printToPDF` with `generateTaggedPDF: false`;
- exits non-zero, and does not copy the PDF into `reports/`, if the result is 1,000,000 bytes or
  more.

## Why

It is the only option tested that gets under the limit with the figures at a legible size, and it
needs nothing beyond what the repository already uses (Chromium, pandoc, ImageMagick, poppler, and
Node, which the slide build already needs through `npx`).

## Consequences

- The report PDF is untagged. Screen readers get less structure from it. This is a real loss; the
  alternative was a PDF over the limit. The HTML source in the repository is unaffected.
- Node 22 or later and ImageMagick are needed. The script checks for both and fails with a message.
- Figures are JPEG in the PDF. Plot edges show slight compression artefacts at quality 65; the
  committed PNG files are unchanged, and the HTML build still embeds the originals.
- The size depends on the figures and on the Chromium build. The script checks the limit on every
  run. If a figure grows, or the limit is still exceeded, lower `REPORT_FIG_MAX_PX` or
  `REPORT_FIG_JPEG_QUALITY` and record the new values here.
- `skill_vs_cv.png` had tick labels about 5 px tall at 100 % zoom: the figure was 9.6 in wide and
  printed at about 0.45 of its pixel width. It is now 7.0 in wide with 9 pt text (commit
  8684299, `src/aistraj/viz/skill.py`), regenerated with the same inputs as `make_figures.py`.
  In a 96 dpi render of the rebuilt page 14 the tick labels are readable, at about 8 px, which is
  still smaller than the text of the other report figures. A further fix would be a narrower
  figure or larger fonts; that is not done here.
