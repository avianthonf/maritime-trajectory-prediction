#!/usr/bin/env bash
# Build reports/report.pdf from reports/report.md.
#
# pandoc writes a standalone HTML file with the figures embedded, then headless Chromium
# prints that file to PDF through the DevTools protocol. No LaTeX engine is needed.
#
# Size budget: the PDF must stay under 1,000,000 bytes (the repo rule for committed binaries,
# Linear VES-8). Three things keep it there, each measured on the build:
#   1. Figures are downscaled in a temp copy: at most REPORT_FIG_MAX_PX pixels on the long
#      side, saved as JPEG at REPORT_FIG_JPEG_QUALITY (default 50). Chromium passes JPEG
#      through unchanged, but re-encodes PNG as raw RGB, so the PNG originals made the PDF
#      2.1 MB. The committed files in reports/figures/ are never changed. Measured on the
#      44-page report after the VES-26 and VES-4 sections: quality 65 gave 1,079,379 bytes,
#      55 gave 1,000,928 and 50 gave 971,836.
#   2. Chromium's default print tags the PDF for accessibility. The tag tree is about 380 KB
#      on this report, so the PDF is printed with generateTaggedPDF off (see ADR 0048).
#   3. The result is checked against the limit; the script exits non-zero if it is not met,
#      and only then copies the PDF into reports/.
#
# Needs: pandoc (3.1 or later), pdfinfo (poppler-utils), ImageMagick (convert),
# node (22 or later, for the DevTools client) and a Chromium binary.
# Chromium is looked up in this order: $CHROMIUM, /opt/pw-browsers/chromium,
# /opt/pw-browsers/chromium-1243/chrome-linux64/chrome, google-chrome, chromium.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/reports/report.pdf"
MAX_BYTES=1000000
MAX_PX="${REPORT_FIG_MAX_PX:-1000}"
JPEG_Q="${REPORT_FIG_JPEG_QUALITY:-50}"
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
command -v convert >/dev/null 2>&1 || { echo "ImageMagick convert is required to downscale figures" >&2; exit 1; }
command -v node >/dev/null 2>&1 || { echo "node 22 or later is required for the PDF printer" >&2; exit 1; }
node -e 'process.exit(typeof WebSocket === "function" ? 0 : 1)' \
    || { echo "node 22 or later is required for the PDF printer (global WebSocket); found $(node -v)" >&2; exit 1; }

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

# Minimal DevTools client: starts Chromium, loads the HTML and prints it. generateTaggedPDF is
# off, which keeps the PDF about 0.4 MB smaller (see the header comment).
cat > "$TMP/print.mjs" <<'JS'
import { spawn } from 'node:child_process';
import { writeFileSync } from 'node:fs';
const [, , chrome, url, out, prof] = process.argv;
const port = 9300 + Math.floor(Math.random() * 500);
let spawnError = null;
const proc = spawn(chrome, ['--headless', '--no-sandbox', '--disable-gpu', `--remote-debugging-port=${port}`,
  `--user-data-dir=${prof}`, 'about:blank'], { stdio: 'ignore' });
proc.on('error', (err) => { spawnError = err; });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let page;
try {
  for (let i = 0; i < 200 && !page && !spawnError; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      page = list.find((t) => t.type === 'page');
    } catch { /* not up yet */ }
    if (!page) await sleep(100);
  }
  if (spawnError) throw new Error(`cannot start Chromium at ${chrome}: ${spawnError.message}`);
  if (!page) throw new Error('Chromium did not open a DevTools page');
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  let id = 0;
  const pending = new Map();
  const loaded = { done: false };
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
    if (m.method === 'Page.loadEventFired') loaded.done = true;
  };
  const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
  await send('Page.enable');
  await send('Page.navigate', { url });
  for (let i = 0; i < 600 && !loaded.done; i++) await sleep(50);
  await sleep(300);
  const r = await send('Page.printToPDF', {
    printBackground: true, displayHeaderFooter: false, preferCSSPageSize: false,
    paperWidth: 8.5, paperHeight: 11, marginTop: 0.4, marginBottom: 0.4, marginLeft: 0.4, marginRight: 0.4,
    generateTaggedPDF: false, generateDocumentOutline: false,
  });
  if (!r.result) throw new Error(`printToPDF failed: ${JSON.stringify(r.error || r)}`);
  writeFileSync(out, Buffer.from(r.result.data, 'base64'));
  ws.close();
} catch (err) {
  console.error(`PDF printer: ${err.message}`);
  process.exitCode = 1;
} finally {
  proc.kill();
}
JS

# Stage a copy of reports/ so the figures can be downscaled without touching the committed ones.
cp -r "$ROOT/reports" "$TMP/reports"
rm -f "$TMP/reports/report.pdf" "$TMP/reports/slides.pdf"

# Every figure that report.md links as ![...](figures/NAME.png) is converted in the copy, and
# the link is changed to the .jpg. The count check makes sure no image link was missed.
LINKS="$(grep -oE '\]\(figures/[^)]+\.png\)' "$TMP/reports/report.md" | sed -E 's/^\]\(//; s/\)$//' | sort -u || true)"
N_IMG="$(grep -c '!\[' "$TMP/reports/report.md" || true)"
N_LINK="$(printf '%s\n' "$LINKS" | grep -c . || true)"
[ "$N_LINK" -ge "$N_IMG" ] || { echo "found $N_LINK figure links for $N_IMG image tags" >&2; exit 1; }
while IFS= read -r rel; do
    [ -n "$rel" ] || continue
    convert "$TMP/reports/$rel" -background white -flatten -resize "${MAX_PX}x${MAX_PX}>" \
        -strip -quality "$JPEG_Q" "$TMP/reports/${rel%.png}.jpg"
done <<< "$LINKS"
sed -E 's#(figures/[^)]+)\.png\)#\1.jpg)#g' "$TMP/reports/report.md" > "$TMP/report.md.new" && mv "$TMP/report.md.new" "$TMP/reports/report.md"

# Run from the staged reports/ so the relative figure paths resolve.
(cd "$TMP/reports" && pandoc report.md -s --embed-resources --css="$TMP/report.css" --metadata lang=en -o "$TMP/report.html")

# The Chrome profile lives in $TMP, so the trap removes it with the rest of the temp files.
mkdir "$TMP/chrome-profile"
timeout 180 node "$TMP/print.mjs" "$CHROME" "file://$TMP/report.html" "$TMP/report.pdf" "$TMP/chrome-profile" \
    || { echo "PDF printing failed (Chromium: $CHROME)" >&2; exit 1; }

[ -s "$TMP/report.pdf" ] || { echo "PDF was not written" >&2; exit 1; }
BYTES="$(wc -c < "$TMP/report.pdf" | tr -d ' ')"
echo "pages: $(pdfinfo "$TMP/report.pdf" | awk '/^Pages:/ {print $2}')"
echo "bytes: $BYTES"
if [ "$BYTES" -ge "$MAX_BYTES" ]; then
    echo "report PDF is $BYTES bytes; the limit is under $MAX_BYTES. Lower REPORT_FIG_MAX_PX or REPORT_FIG_JPEG_QUALITY." >&2
    exit 1
fi
cp "$TMP/report.pdf" "$OUT"
echo "wrote $OUT"
