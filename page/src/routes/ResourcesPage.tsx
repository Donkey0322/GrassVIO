import { Link } from 'react-router-dom'
import { SourceNote } from '../components/content/SourceNote.tsx'
import { PageShell, Section } from '../components/layout/PageShell.tsx'
import { AUTHORS, REPO_COMMIT, REPO_URL, ROUTES, publicUrl } from '../lib/paths.ts'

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
          Where a result is computed: descriptors in <code>src/features/</code>, depth
          projection in <code>src/channels/rgbd/pose/depth_alignment.py</code>, reliability
          in <code>src/channels/rgbd/reliability/</code>, calibration constants in{' '}
          <code>src/channels/calibration.py</code>.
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
        <SourceNote>
          PDFs are copies of <code>report/midterm.pdf</code>,{' '}
          <code>report/reliability_model.pdf</code>, and <code>references/docs/</code>.
          The export manifest records a SHA-256 of each source file.
        </SourceNote>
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
        <SourceNote>
          Local paths, not copied in this stage:{' '}
          <code>out/presentation/world_frame/prior/</code>,{' '}
          <code>out/analysis/rgbd/reliability/balanced_wind/</code>,{' '}
          <code>out/analysis/rgbd/reliability/loop/full/confirmation/report.md</code>,{' '}
          <code>integrations/openvins/README.md</code>.
        </SourceNote>
      </Section>
    </PageShell>
  )
}
