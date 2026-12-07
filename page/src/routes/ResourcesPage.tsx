import { Link } from 'react-router-dom'
import { RetentionSweep } from '../components/discussion/DiscussionEvidence.tsx'
import { PageShell, Section } from '../components/layout/PageShell.tsx'
import { AUTHORS, PRESENTATION_URL, REPO_COMMIT, REPO_URL, ROUTES, publicUrl, sectionPath } from '../lib/paths.ts'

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
      <Section id="reports" title="Presentation and reports">
        <ul>
          <li>
            <a href={PRESENTATION_URL}>Project presentation (YouTube)</a>
          </li>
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
            <code>imu_fitted_to_sift_rgbd</code>. Zero-velocity IMU id{' '}
            <code>imu_initial_v0</code>.
          </li>
          <li>
            Frame-to-frame steps:{' '}
            <code>out/analysis/visual_inertial/dual_imu/20261119_073137/pairs_dual.csv</code>,
            plotted by <code>scripts/plot/dual_imu.py</code>. Public table{' '}
            <code>page/public/data/frame-pairs-20261119.json</code>. The fitted IMU is one
            offline fit to the SIFT RGB-D path.
          </li>
          <li>
            Combined-motion figures:{' '}
            <code>report/fig/motion_simulated_pairs.png</code> and{' '}
            <code>report/fig/motion_simulated_no_orb.png</code>. The plotted pairs are a
            rerun, <code>out/analysis/rgbd/combined_rerun/20260926_155419/pairs.json</code>,
            from the 155419 extract and the current pose solver. HOG is 0/30. Public file{' '}
            <code>page/public/data/combined-motion-20260926.json</code>.
          </li>
          <li>
            Verified walk world sidecar:{' '}
            <code>out/analysis/sfm/20261119_073137/world/world_frame.json</code>. Anchor
            frame 2, timestamp <code>1795091497419595703</code>, scale 0.28425320957439104
            m/unit, applied once, ground under that camera. 20261119_074041 is a new
            reconstruction, 34/34, scale 0.2368701009347704 m/unit. 20261119_074200 reuses
            the registered solution, 37/37, scale 0.12923010908130322 m/unit. Both GrassVIO
            world exports stay blocked. Their public paths use{' '}
            <code>recording-gravity-frame-v1</code>, origin at each anchor camera, from{' '}
            <code>gravity_world/gravity_frame.json</code>. Public file{' '}
            <code>page/public/data/sfm-recordings.json</code>.
          </li>
          <li>
            Three-recording offsets: <code>joint-8b97b9a71985</code>, earlier score id{' '}
            <code>existing-score-0.70</code>. Mixed corruption: <code>full-60cdbc9a9555</code>.
            Balanced wind: <code>balanced-wind-20261201-full-v1</code>, policies{' '}
            <code>sobol-0063</code> (A) and <code>sobol-0005</code> (B). Development cases:{' '}
            <code>main-7472b7199eb3</code>. Retention sweep: <code>retention-39dd42eac939</code>.
          </li>
          <li>
            Lighting evaluation: <code>scripts/analysis/rgbd/lighting_eval.py</code>, simulator{' '}
            <code>src/channels/rgbd/simulation/photometric.py</code>, outputs{' '}
            <code>out/analysis/rgbd/method/lighting/full/</code>. Segment labels:{' '}
            <code>data/recording_labels/segments.csv</code>. Per-recording precision:{' '}
            <code>report/data/precision_by_recording.csv</code>.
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
            <code>out/analysis/rgbd/reliability/prior_robustness/prior-91adebc541e5/full/</code>,{' '}
            <code>out/analysis/rgbd/reliability/diagnostics/development-957611e3c5c1/</code>,{' '}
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
            <a href={publicUrl('data/frame-pairs-20261119.json')}>Frame-to-frame pairs</a>
            {' · '}
            <a href={publicUrl('data/combined-motion-20260926.json')}>Combined-motion rerun</a>
            {' · '}
            <a href={publicUrl('data/sfm-recordings.json')}>Three SfM recordings</a>
            {' · '}
            <a href={publicUrl('media/structure-world-20261119.ply')}>SfM point cloud (PLY)</a>
          </li>
          <li>
            <a href={publicUrl('data/wind-conditions.json')}>Primary and scattered offsets, three recordings</a>
            {' · '}
            <a href={publicUrl('data/mixed-corruption.json')}>Mixed corruption</a>
            {' · '}
            <a href={publicUrl('data/discussion-evidence.json')}>Balanced wind, development cases, retention sweep</a>
          </li>
          <li>
            <a href={publicUrl('data/lighting-real.json')}>Moving-shadow frames</a>
            {' · '}
            <a href={publicUrl('data/lighting-eval.json')}>Lighting evaluation</a>
            {' · '}
            <a href={publicUrl('data/lighting-eval-pairs.csv')}>Lighting pairs (CSV)</a>
            {' · '}
            <a href={publicUrl('data/descriptor-by-recording.json')}>Descriptors by recording</a>
          </li>
          <li>
            <a href={publicUrl('data/dataset-index.json')}>Dataset index</a>
            {' · '}
            <a href={publicUrl('data/imu-zero-velocity-20261119.json')}>Zero-velocity IMU paths</a>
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
../.venv/bin/python scripts/export_site_data.py

# rerun the lighting evaluation, from the repository root
.venv/bin/python -m scripts.analysis.rgbd.lighting_eval --profile smoke
.venv/bin/python -m scripts.analysis.rgbd.lighting_eval --profile full`}</pre>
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
        <dl className="study-list">
          <div>
            <dt>Guard and fallback for a biased prior</dt>
            <dd>
              Whether a guarded policy finishes paths that the selected filter stops on.
            </dd>
            <dd>
              <strong>Status.</strong> Completion only. More paths finish, but the accuracy target under a biased prior
              is not met. A fallback that finishes a path is not a recovered trajectory.
            </dd>
          </div>
          <div>
            <dt>Balanced wind</dt>
            <dd>
              Two held-out recordings, four wind patterns, two priors, against a random baseline.
            </dd>
            <dd>
              <strong>Status.</strong> Exploratory. Random has the lowest mean error.{' '}
              <Link to={sectionPath(ROUTES.discussion, 'random-baseline')}>Discussion</Link>.
            </dd>
          </div>
          <div>
            <dt>Retention sweep</dt>
            <dd>
              The 180 development cases at five retention levels, 900 cases.
            </dd>
            <dd>
              <strong>Status.</strong> Development only. More cases degrade than improve at every level below 1.00.
            </dd>
          </div>
          <div>
            <dt>Loop confirmation</dt>
            <dd>
              3,240 cases. On 270 held-out cases the 0.70 score has position RMSE 9.948 mm
              against 9.920 mm unfiltered, with 116 against 120 accurate cases. All complete.
            </dd>
            <dd>
              <strong>Status.</strong> Confirmed as no overall improvement.
            </dd>
          </div>
          <div>
            <dt>Point diagnostics</dt>
            <dd>
              Share of moving, correctly matched points rejected when 90% of static points
              are kept: residual alone 0.348, fused 0.338, over 11,656,344 points.
            </dd>
            <dd>
              <strong>Status.</strong> A per-point measure. It is not a trajectory result.
            </dd>
          </div>
          <div>
            <dt>OpenVINS adapter</dt>
            <dd>
              Prepares and replays one recording through OpenVINS.
            </dd>
            <dd>
              <strong>Status.</strong> Runs. The reliability score is not fed into its update, and no OpenVINS
              trajectory is reported here.
            </dd>
          </div>
          <div>
            <dt>Lighting evaluation</dt>
            <dd>
              Four descriptors under dimming and two shadows, 30 simulated pairs.
            </dd>
            <dd>
              <strong>Status.</strong> Small simulated evaluation.{' '}
              <Link to={sectionPath(ROUTES.features, 'lighting')}>Features</Link>.
            </dd>
          </div>
        </dl>
        <h3>Retention sweep</h3>
        <RetentionSweep />
        <p>
          Their run ids and local paths are in{' '}
          <Link to={sectionPath(ROUTES.resources, 'technical')}>Technical references</Link>.
        </p>
      </Section>
    </PageShell>
  )
}
