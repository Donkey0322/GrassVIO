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

Preview is [http://localhost:4173/GrassVIO/](http://localhost:4173/GrassVIO/). That local preview is the reviewable production candidate. It is not a GitHub Pages deployment.

GitHub Pages, when you choose to publish:

1. Settings → Pages → Build and deployment → Source: **GitHub Actions**. Do not select “Deploy from a branch”; this site is a Vite build, and the workflow uploads `page/dist`.
2. The workflow is `.github/workflows/pages.yml`. Pull requests and pushes to `main` run `npm ci`, typecheck, lint, and build, then upload `page/dist` (a review artifact on every run, and a Pages artifact except on pull requests).
3. Publishing runs only when someone starts that workflow by hand from the Actions tab (`workflow_dispatch`). The expected site is `https://donkey0322.github.io/GrassVIO/`. Hash routes keep inner pages on that path, for example `https://donkey0322.github.io/GrassVIO/#/results/wind?section=explore`.
4. After the first manual run, open the production URL, refresh an inner page, and load one image, one video, and one JSON file. The `github-pages` environment is created by the deploy job. A protection rule that limits it to `main` matches GitHub’s recommendation.

Vite’s base is already `/GrassVIO/`. See [Vite static deploy](https://vite.dev/guide/static-deploy#github-pages) and [GitHub Pages publishing source](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site).

Homepage stills are JPEG posters of native 640×480 RealSense RGB frames. Regenerated tables, figures, videos, and PDFs live in `public/data`, `public/media`, and `public/docs`. `public/data/sources.json` is the manifest: repo-relative sources, SHA-256, units, and the checks for BFM yaw/z, HOG 1/450, and SIFT pose success.

The site build does not read `out/` or `references/`. To refresh the public files from those local trees:

```bash
cd page
../.venv/bin/python scripts/export_site_data.py
```

That script refuses to finish if the locked descriptor, wind, and walk numbers do not match the source tables. The wind replay table is `public/data/wind-replay.json`, with the same frames in `public/data/wind-replay.csv`. Real-clip jump times are in `public/data/wind-handheld.json`. The `20261119_073137` samples are `public/data/trajectory-series-20261119.json` and `.csv`. The wind page’s match sketch is an illustrative canvas on `hero-still.jpg`; it does not read or change the replay tables. The trajectory page can open `structure_world.ply` in a lazy-loaded Three.js viewer. The registered map and the PLY download stay on the page when that viewer is closed or WebGL is unavailable.
