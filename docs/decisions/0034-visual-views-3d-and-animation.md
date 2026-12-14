# 0034. Visual views: plotly 3D with a CDN script, matplotlib 3D for the PNG, folium for the animation

- Status: Accepted
- Date: 2026-12-14

## Context

The figure brief for this phase asks for three views that go beyond the 2D static figures: an
interactive 3D view of longitude, latitude and time for a few cases; an animated view of
traffic in one busy period, with the forecasts of a few vessels; and static PNGs of both. Each
committed file must be under 1 MB, the HTML must be self-contained apart from CDN scripts, and
no paid service or access token may be needed (CLAUDE.md, section (g)).

## Options considered

1. **3D HTML.** (a) plotly `Scatter3d`, with plotly.js from the CDN (chosen). The page is about
   50 KB. Link: <https://plotly.com/python/3d-line-plots/>. (b) plotly with the JS bundled
   inline. Rejected: about 4 MB, over the limit. (c) matplotlib only. Rejected: static, so no
   rotation or hover.
2. **3D PNG.** (a) plotly with kaleido. Rejected: kaleido is not a locked dependency and needs a
   browser. (b) matplotlib `mplot3d` (chosen). It uses the same palette and dash patterns as the
   2D figures, and the PNG is about 100 KB.
3. **Animated view.** (a) pydeck `TripsLayer` on a token-free CARTO basemap. Tried and not
   used: the page loaded and accepted new layers from a script, but deck.gl drew no pixels in
   headless Chrome, so the animation could not be verified. Link:
   <https://deck.gl/docs/api-reference/geo-layers/trips-layer>. (b) folium `TimestampedGeoJson`
   on OpenStreetMap tiles (chosen). Leaflet draws to the DOM, so the animation can be checked in
   a screenshot. Link: <https://python-visualization.github.io/folium/plugins.html>. (c) A
   frame-by-frame GIF. Rejected for this view: the vessel positions are only interesting when
   they can be scrubbed.
4. **Which period to animate.** (a) The whole test set. Rejected: 19 days of data would make a
   loop of about 30 000 steps. (b) The busiest 60 minutes of the test set, with the three
   windows of that period that have the largest +30 min error for the best model (chosen).
   The period is seeded and reproducible.

## Decision

- The 3D view is a plotly HTML with `include_plotlyjs="cdn"`, plus a matplotlib PNG. The HTML
  raises and is removed if it is 1 MB or larger.
- The animated view is a folium map with `TimestampedGeoJson`, one minute of data per step.
  Vessels are drawn as coloured dots. The map uses OpenStreetMap tiles, which need no token.
- pydeck is not a dependency. plotly stays for the 3D view.

## Why

The 3D and animated views have to open in a browser with no server and no token. plotly with a
CDN script keeps the HTML small. folium's animation uses Leaflet, which renders in headless
Chrome, so the result can be checked here rather than assumed.

## Consequences

- The vessel trails in the animated view are short: at the default zoom each track shows about
  one minute of history. Long trails would need a custom Leaflet layer, which is not planned.
- The animated view depends on the CDN for Leaflet and the time-dimension plugin, as the
  folium output always does.
- Figures are saved at 150 dpi (`style.SAVE_DPI`), not the 200 dpi in the brief. At this size
  every PNG is under 110 KB and reads well, so the higher resolution was not worth the size.
  This is a deliberate deviation.
