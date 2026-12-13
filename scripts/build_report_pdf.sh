#!/usr/bin/env bash
# Build reports/report.pdf from reports/report.md.
#
# pandoc writes a standalone HTML file with the figures embedded, then a headless
# Chromium prints that file to PDF. No LaTeX engine is needed.
#
# Chromium is looked up in this order: $CHROMIUM, /opt/pw-browsers/chromium,
# /opt/pw-browsers/chromium-1243/chrome-linux64/chrome, google-chrome, chromium.
# Needs pandoc (3.1 or later), pdfinfo (poppler-utils) and that Chromium binary.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/reports/report.pdf"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

find_chrome() {
    local c
    for c in "${CHROMIUM:-}" /opt/pw-browsers/chromium /opt/pw-browsers/chromium-1243/chrome-linux64/chrome google-chrome chromium; do
        [ -z "$c" ] && continue
        if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then
            echo "$c"
            return 0
        fi
    done
    return 1
}

CHROME="$(find_chrome)" || { echo "no Chromium binary found; set CHROMIUM" >&2; exit 1; }

cat > "$TMP/report.css" <<'CSS'
body { font-family: "DejaVu Serif", Georgia, serif; font-size: 10.5pt; line-height: 1.4; max-width: 17cm; margin: 0 auto; color: #111; }
h1 { font-size: 15pt; margin-top: 1.4em; border-bottom: 1px solid #999; }
h2 { font-size: 12pt; margin-top: 1.1em; }
table { border-collapse: collapse; width: 100%; font-size: 8.5pt; margin: 0.6em 0; page-break-inside: avoid; }
th, td { border: 1px solid #bbb; padding: 3px 5px; vertical-align: top; }
th { background: #eee; }
img { max-width: 100%; display: block; margin: 0.6em auto; page-break-inside: avoid; }
code { font-size: 8.5pt; }
pre { font-size: 8pt; background: #f6f6f6; padding: 6px; white-space: pre-wrap; }
header h1.title { font-size: 20pt; border: none; }
CSS

# Run from reports/ so the relative figure paths resolve.
(cd "$ROOT/reports" && pandoc report.md -s --embed-resources --css="$TMP/report.css" --metadata lang=en -o "$TMP/report.html")

# --no-sandbox is needed when running as root in a container.
"$CHROME" --headless --no-sandbox --disable-gpu --no-pdf-header-footer \
    --print-to-pdf="$OUT" "file://$TMP/report.html" >/dev/null 2>&1

[ -s "$OUT" ] || { echo "PDF was not written: $OUT" >&2; exit 1; }
echo "pages: $(pdfinfo "$OUT" | awk '/^Pages:/ {print $2}')"
echo "bytes: $(stat -c %s "$OUT")"
