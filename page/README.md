# GrassVIO project website

English research site for UW–Madison CS 566. The production base is `/GrassVIO/` with hash routes so GitHub Pages can open inner pages without a server rewrite.

Verified Node: **22.22.3** (engines: `>=22.12.0`). This machine’s default `node` may still be 20; use nvm before install and build.

```bash
cd page
nvm use        # reads .nvmrc → 22.22.3
node --version # expect v22.22.3
npm ci
npm run dev
```

Open [http://localhost:5173/GrassVIO/](http://localhost:5173/GrassVIO/). Hash examples:

- Overview: `/#/`
- Pipeline: `/#/pipeline`
- Features, PnP: `/#/results/features?section=pnp`

```bash
npm run typecheck
npm run build
npm run preview
```

Preview is [http://localhost:4173/GrassVIO/](http://localhost:4173/GrassVIO/).

Homepage stills are JPEG posters of native 640×480 RealSense RGB frames. Regenerated tables, figures, videos, and PDFs live in `public/data`, `public/media`, and `public/docs`. `public/data/sources.json` is the manifest: repo-relative sources, SHA-256, units, and the checks for BFM yaw/z, HOG 1/450, and SIFT pose success.

The site build does not read `out/` or `references/`. To refresh the public files from those local trees:

```bash
cd page
../.venv/bin/python scripts/export_site_data.py
```

That script refuses to finish if the locked descriptor, wind, and walk numbers do not match the source tables. The wind replay table is `public/data/wind-replay.json`, with the same frames in `public/data/wind-replay.csv`. Real-clip jump times are in `public/data/wind-handheld.json`. The `20261119_073137` samples are `public/data/trajectory-series-20261119.json` and `.csv`. The wind page’s match sketch is an illustrative canvas on `hero-still.jpg`; it does not read or change the replay tables.
