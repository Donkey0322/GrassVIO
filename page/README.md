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

Homepage stills are JPEG posters of native 640×480 RealSense RGB frames. Sources are listed in `public/data/media-sources.json`. The original pipeline figure is `public/media/GrassVIO_pipeline.pdf`.
