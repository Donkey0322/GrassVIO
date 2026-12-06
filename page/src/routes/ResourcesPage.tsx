import { Link } from 'react-router-dom'
import { PageShell, Section } from '../components/layout/PageShell.tsx'
import { AUTHORS, REPO_COMMIT, REPO_URL, ROUTES, publicUrl, sectionPath } from '../lib/paths.ts'

const DOCS = [
  ['docs/midterm.pdf', 'Midterm report (PDF)'],
  ['docs/reliability_model.pdf', 'Reliability model note'],
  ['media/GrassVIO_pipeline.pdf', 'Pipeline figure'],
  ['docs/overview.pdf', 'Overview note'],
  ['docs/GrassVIO_IMU.pdf', 'IMU note'],
  ['docs/frames_DoFs.pdf', 'Frames and degrees of freedom'],
  ['docs/frame_transform.pdf', 'Frame transform'],
  ['docs/transform.pdf', 'Transform note'],
] as const

export function ResourcesPage() {
  return (
    <PageShell
      route={ROUTES.resources}
      kicker="Resources"
      title="Code, reports, and the files this site publishes"
      lede="The production build reads only files under page/. Local out/ and references/ are the sources the export script copies from. Public files omit bag paths, device serial numbers, and absolute paths."
    >
      <Section id="github" title="Code">
        <p>
          Repository: <a href={REPO_URL}>{REPO_URL}</a>. Research baseline cited by the
          site plan is commit <code>{REPO_COMMIT}</code>. Authors:{' '}
          {AUTHORS.map((author) => `${author.name} (${author.netid}, ${author.unit})`).join('; ')}
          . Jinming Xu is in Electrical and Computer Engineering; the other three authors
          are in Computer Science.
        </p>
        <p>
          File names, function names, and run ids are collected under{' '}
          <Link to={sectionPath(ROUTES.resources, 'technical')}>Technical references</Link>.
        </p>
      </Section>
      <Section id="reports" title="Reports and technical PDFs">
        <ul>
          {DOCS.map(([file, label]) => (
            <li key={file}>
              <a href={publicUrl(file)}>{label}</a>
            </li>
          ))}
        </ul>
        <p>
          The export manifest records a checksum of each source file.{' '}
          <Link to={sectionPath(ROUTES.resources, 'technical')}>Technical references</Link>{' '}
          list the repository paths behind these copies.
        </p>
      </Section>
      <Section id="technical" title="Technical references">
        <p>
          Names a reader does not need in the result pages: code locations, the research
          commit, and the internal run ids behind the published numbers.
        </p>
        <ul>
          <li>
            Research baseline commit <code>{REPO_COMMIT}</code>. Repository{' '}
            <a href={REPO_URL}>{REPO_URL}</a>.
          </li>
          <li>
            Descriptors: <code>src/features/</code>, including <code>FeatureMethod</code> and{' '}
            <code>src/features/opencv_match.py</code>.
          </li>
          <li>
            Depth alignment: <code>align_depth_to_color</code> in{' '}
            <code>src/channels/rgbd/pose/depth_alignment.py</code>. Calibration constants:{' '}
            <code>src/channels/calibration.py</code>.
          </li>
          <li>
            Reliability score: <code>src/channels/rgbd/reliability/</code>.
          </li>
          <li>
            Primary synthetic wind case <code>joint-8b97b9a71985</code>, filtered policy{' '}
            <code>sobol-0218</code>, simulation frame{' '}
            <code>grassvio-simulation-world-frame-v1</code>. Walk frame{' '}
            <code>grassvio-world-frame-v1</code>. Assisted IMU series id{' '}
            <code>imu_fitted_to_sift_rgbd</code>.
          </li>
          <li>
            Copied reports come from <code>report/midterm.pdf</code>,{' '}
            <code>report/reliability_model.pdf</code>, and <code>references/docs/</code>.
            Descriptor CSVs come from <code>report/data/</code>.
          </li>
          <li>
            Follow-on outputs that are not the headline numbers:{' '}
            <code>out/presentation/world_frame/prior/</code>,{' '}
            <code>out/analysis/rgbd/reliability/balanced_wind/</code>,{' '}
            <code>out/analysis/rgbd/reliability/loop/full/confirmation/report.md</code>,{' '}
            <code>integrations/openvins/README.md</code>,{' '}
            <code>out/analysis/orbslam3/baseline_summary.csv</code>.
          </li>
        </ul>
      </Section>
      <Section id="media" title="Selected media and tables">
        <ul>
          <li>
            <a href={publicUrl('data/descriptor-axes.csv')}>One-axis descriptor table (CSV)</a>
            {' · '}
            <a href={publicUrl('data/descriptor/')}>per-axis source CSVs</a>
          </li>
          <li>
            <a href={publicUrl('data/wind-primary.json')}>Synthetic wind priors</a>
            {' · '}
            <a href={publicUrl('data/wind-replay.json')}>Wind replay frames</a>
            {' · '}
            <a href={publicUrl('data/wind-handheld.json')}>Handheld gyro table and L03</a>
          </li>
          <li>
            <a href={publicUrl('data/trajectory-20261119.json')}>Walk counts and ORB-SLAM3 coverage</a>
            {' · '}
            <a href={publicUrl('data/trajectory-series-20261119.json')}>Walk trajectory samples</a>
            {' · '}
            <a href={publicUrl('media/structure-world-20261119.ply')}>SfM point cloud (PLY)</a>
          </li>
          <li>
            <a href={publicUrl('data/sources.json')}>Source manifest</a>
          </li>
        </ul>
        <p>
          Videos on the wind page are the synthetic 121-frame demo and three full RealSense
          previews. They are H.264. The manifest records codec, size, frame count, and
          duration from <code>ffprobe</code>.
        </p>
      </Section>
      <Section id="reproduce" title="Reproduce">
        <p>
          Python experiments stay in the repository README (<code>poe</code> tasks for
          extract, RGB-D benchmark, reliability, and trajectory). This site’s commands:
        </p>
        <pre className="command">{`cd page
nvm use
npm ci
npm run typecheck
npm run lint
npm run build

# regenerate public data when out/ and references/ are present
../.venv/bin/python scripts/export_site_data.py`}</pre>
        <p>
          <code>npm run build</code> does not read <code>out/</code> or <code>references/</code>.
          Node 22.22.3 is the version in <code>.nvmrc</code>.
        </p>
      </Section>
      <Section id="extensions" title="Follow-on studies">
        <p>
          Not mixed into the 121-frame headline: guarded or fallback policies, the
          balanced-wind exploratory tuning, loop confirmation, and the OpenVINS adapter.
          Each keeps its own run id. The pages that hold the primary numbers are{' '}
          <Link to={ROUTES.features}>Features</Link>, <Link to={ROUTES.wind}>Wind</Link>, and{' '}
          <Link to={ROUTES.trajectories}>Trajectories</Link>. The{' '}
          <Link to={ROUTES.pipeline}>pipeline</Link> is the map back to those sections.
        </p>
        <p>
          Their run ids and local paths are in{' '}
          <Link to={sectionPath(ROUTES.resources, 'technical')}>Technical references</Link>.
        </p>
      </Section>
    </PageShell>
  )
}
