import { Link } from 'react-router-dom'
import { SourceNote } from '../components/content/SourceNote.tsx'
import { PageShell, Section } from '../components/layout/PageShell.tsx'
import { StillFigure } from '../components/media/StillFigure.tsx'
import { FrameMotion } from '../components/trajectories/FrameMotion.tsx'
import { SfmRecordings } from '../components/trajectories/SfmRecordings.tsx'
import { PointCloudGate } from '../components/trajectories/PointCloudGate.tsx'
import { WalkTrajectories } from '../components/trajectories/WalkTrajectories.tsx'
import { ZeroVelocity } from '../components/trajectories/ZeroVelocity.tsx'
import { STILLS } from '../lib/media.ts'
import { publicUrl, REPO_COMMIT, REPO_URL, ROUTES, sectionPath } from '../lib/paths.ts'
import { usePublicJson } from '../lib/usePublicJson.ts'

type TrajectoryFile = {
  recording: string
  coordinateFrame: string
  anchorFrame: number
  anchorTimestampNs: string
  alignmentMode: string
  coverageNote: string
  counts: Record<string, number>
  scoredSharedSamples: number
  imuLabel: string
  seriesFile: string
  seriesCsv: string
  metricScale: {
    source: string
    coefficientMPerUnit: number
    appliedAgain: boolean
  }
  openvins: {
    readme: string
    upstream: string
    upstreamCommit: string
    exampleRecording: string
  }
  orbslam3: Array<{
    recording: string
    segment: string
    sourceRgb: number
    ok: number
    lost: number
    okOverSourceRgb: number
  }>
}

export function TrajectoriesPage() {
  const file = usePublicJson<TrajectoryFile>('data/trajectory-20261119.json')
  const counts = file.data?.counts
  const walkCoverage = file.data?.orbslam3.find((row) => row.recording === '20261119_073137' && row.segment === 'all')
  const handCoverage = file.data?.orbslam3.find((row) => row.recording === '20261106_085224' && row.segment === 'all')
  const openvinsCommit = file.data?.openvins.upstreamCommit

  return (
    <PageShell
      route={ROUTES.trajectories}
      kicker="Trajectories & 3D reconstruction"
      title="One handheld walk, three estimates"
      lede="Recording 20261119_073137 is one handheld walk in grassvio-world-frame-v1, in meters. SIFT RGB-D and RGB-D-assisted IMU each have 899 frames. Sparse SfM has 38 registered views. Frame 2 aligns the three estimates and is excluded from the 36 scored shared samples. The overlay compares those estimates."
    >
      <Section id="sfm" title="Structure from Motion">
        <p>
          The left pipeline branch matches RGB across views and builds a sparse
          reconstruction, then places it in the GrassVIO world frame with a rigid
          alignment. SfM keeps its own frames. Missing RGB frames stay empty rather than
          being interpolated. The span of registered views runs from frame 0 to frame 900,
          with 38 views actually registered. Frame 2 is the shared anchor. The RGB-D and
          assisted-IMU series are dense; SfM is only the registered views.
        </p>
        <figure className="support-sketch" aria-label="Frame support of the three estimates">
          <p><span>SfM</span> 38 registered views, frame 0 to 900</p>
          <p><span>RGB-D</span> 899 frames, continuous through the walk</p>
          <p><span>Assisted IMU</span> 899 frames, fit to the RGB-D trajectory</p>
          <p><span>Anchor</span> frame 2, shared, then left out of the scored differences</p>
        </figure>
        <p>
          Upstream reconstruction attribution stays in the repository README. This page
          reports the imported trajectory and the registered depth map, not a new bundle
          adjustment. The next section compares this walk with the other two lawn
          recordings. Each of those keeps its own origin and heading.
        </p>
        <SourceNote>
          {file.data?.coverageNote} Coordinate frame <code>{file.data?.coordinateFrame ?? 'grassvio-world-frame-v1'}</code>,
          alignment <code>{file.data?.alignmentMode ?? 'rigid'}</code>.
        </SourceNote>
      </Section>
      <Section id="sfm-recordings" title="Three SfM recordings" wide>
        <p>
          Can the three lawn walks be drawn in one world? Only 20261119_073137 has the
          verified GrassVIO world, with the ground under its frame-2 anchor. 20261119_074041
          and 20261119_074200 each have a metric reconstruction and a gravity direction from
          that recording’s own IMU. Their origins are the anchor cameras, and their headings
          are those cameras’ own. Ground height was not measured, so z = 0 is not drawn.
        </p>
        <SfmRecordings />
        <p>
          <a href={publicUrl('data/sfm-recordings.json')}>Download the three SfM paths (JSON)</a>
        </p>
      </Section>
      <Section id="imu-integration" title="IMU integration">
        <p>
          Gyro and accelerometer samples between RGB timestamps integrate to a relative
          rotation and translation, the pipeline’s Integration node. The assisted curve in
          the figures is RGB-D-assisted IMU, not a raw inertial trajectory and not an
          independent translation truth.
        </p>
        <details className="reader-details">
          <summary>What the IMU gives without RGB-D help</summary>
          <p>
            Integrating the same samples from the anchor with zero initial velocity and no
            visual correction drifts 28.08 m from the start over 30 s. The RGB-D-assisted
            curve ends 0.10 m from its start and the SIFT RGB-D path 0.14 m. This is why
            the site plots the assisted curve and names it as assisted.
          </p>
          <ZeroVelocity />
        </details>
        <p>
          OpenVINS is a separate adapter and replay. It runs on one existing extract without
          resampling camera frames. It does not yet use the reliability score. The
          documented example is {file.data?.openvins.exampleRecording ?? '20260926_102706d'}.
          It is not a fourth curve on this walk. The gains in the IMU note are a document
          example, not the settings of the assisted curve above.
        </p>
        <p>
          <a href={`${REPO_URL}/blob/${REPO_COMMIT}/${file.data?.openvins.readme ?? 'integrations/openvins/README.md'}`}>
            GrassVIO OpenVINS README
          </a>
          {' · '}
          <a href={`${file.data?.openvins.upstream ?? 'https://github.com/rpng/open_vins'}/commit/${openvinsCommit ?? '69488123ed9362dd44b6f28e7f4680abbff1442b'}`}>
            OpenVINS {openvinsCommit?.slice(0, 7) ?? '6948812'}
          </a>
        </p>
      </Section>
      <Section id="frame-to-frame-motion" title="Frame-to-frame motion" wide>
        <p>
          Which RGB-D method takes a large step on this walk, and how do the two IMU
          references differ? These charts are the 900 consecutive pairs on{' '}
          {file.data?.recording ?? '20261119_073137'}, from f0 → f1 through f899 → f900.
          Rotation is the step size in degrees. Displacement is the step size in millimeters.
          A failed or missing step is a gap. HOG has no pose at f574 → f575. Both IMU curves
          start at f2 → f3.
        </p>
        <p>
          The RGB-D-fitted IMU is one offline fit to the SIFT RGB-D path, drawn with every
          method so the methods share a reference. IMU (initial velocity = 0) starts from
          rest. Neither curve is an independent translation truth. ORB RGB-D here is the
          per-step RGB-D pose, not the ORB-SLAM3 tracking coverage later on this page.
        </p>
        <FrameMotion />
        <p>
          <Link to={sectionPath(ROUTES.trajectories, 'trajectory-comparison')}>
            Open the full-walk comparison
          </Link>
          {' · '}
          <a href={publicUrl('data/frame-pairs-20261119.json')}>Download the pair table (JSON)</a>
        </p>
        <SourceNote>
          900 pairs, four methods. IMU rotation samples: 898. The full vertical scale includes
          the ORB displacement peak. SIFT + IMU keeps that rotation scale and zooms only
          the displacement chart.
        </SourceNote>
      </Section>
      <Section id="world-frame" title="World frame and physical transform">
        <p>
          Each branch has a physical-motion transform into <code>grassvio-world-frame-v1</code>.
          The anchor is frame {file.data?.anchorFrame ?? 2}, timestamp{' '}
          <code>{file.data?.anchorTimestampNs ?? '1795091497419595703'}</code> kept as a
          string so the nanosecond value is not rounded. That frame is drawn and then
          excluded from the scored differences. Visual, IMU, and SfM keep their own support.
          Metric scale comes from the first registered depth,{' '}
          {file.data?.metricScale.coefficientMPerUnit.toFixed(4) ?? '0.2843'} m per reconstruction
          unit, and is not applied a second time.
        </p>
        <StillFigure still={STILLS.trajectory} />
      </Section>
      <Section id="assisted-estimates" title="Sensor fusion / assisted estimates">
        <p>
          Sensor Fusion on the pipeline is where the visual motion, the inertial motion,
          and the SfM motion meet. On this recording the assisted series is the RGB-D fit
          named above: {counts?.imu_fitted_to_sift_rgbd ?? 899} frames, same count as SIFT
          RGB-D. It is not a claim that inertial translation was observed on its own.
        </p>
      </Section>
      <Section id="trajectory-comparison" title="Camera trajectory comparison" wide>
        <p>
          Hover a curve, or drag Inspect frame, to read the frame, timestamp, and XYZ.
          The plane control switches among the top view and the two side views without
          moving the frame or the method toggles. Turning a method off removes that curve
          and leaves the shared scale in place. SfM is drawn only at registered views. A
          missing view stays blank. The static figures under the charts are the published
          top view and components; their footer is cropped in the PNG, so the coverage
          sentence is in the caption.
        </p>
        <WalkTrajectories />
        <p>
          <a href={publicUrl(file.data?.seriesFile ?? 'data/trajectory-series-20261119.json')}>
            Download the frame table (JSON)
          </a>
          {' · '}
          <a href={publicUrl(file.data?.seriesCsv ?? 'data/trajectory-series-20261119.csv')}>
            Download the frame table (CSV)
          </a>
        </p>
        <figure className="still is-plot">
          <img
            src={publicUrl('media/trajectory-xy-20261119.png')}
            alt="Top view of recording 20261119_073137 in the GrassVIO world frame. SIFT RGB-D, RGB-D-assisted IMU, and sparse SfM form a loop of a few meters. Frame 2 is marked as the anchor."
          />
          <figcaption>
            {file.data?.recording ?? '20261119_073137'} top view. SIFT RGB-D{' '}
            {counts?.sift_rgbd ?? 899} frames, RGB-D-assisted IMU{' '}
            {counts?.imu_fitted_to_sift_rgbd ?? 899} frames, sparse SfM {counts?.sfm ?? 38}{' '}
            views. Frame 2 is the anchor and is excluded from differences. Scored shared
            samples: {file.data?.scoredSharedSamples ?? 36}.
          </figcaption>
        </figure>
        <figure className="still is-plot">
          <img
            src={publicUrl('media/trajectory-xyz-20261119.png')}
            alt="X, Y, and Z components versus frame for the same three trajectories on recording 20261119_073137."
          />
          <figcaption>
            XYZ components for the same three series. Gaps in SfM are missing views, not
            zeros.
          </figcaption>
        </figure>
        <h3>ORB-SLAM3 tracking coverage</h3>
        <p>
          Coverage is a separate check: frames the tracker accepted on that recording, not
          an error against the SIFT trajectory. On {file.data?.recording ?? '20261119_073137'}{' '}
          the tracker accepted {walkCoverage?.ok ?? 901}/{walkCoverage?.sourceRgb ?? 901} source RGB
          frames. On 20261106_085224 it accepted {handCoverage?.ok ?? 524}/{handCoverage?.sourceRgb ?? 524}.
          The 899-frame SIFT and assisted-IMU series start at frame 2, so both counts stay.
        </p>
        {file.data ? (
          <div className="table-scroll">
            <table className="data-table">
              <caption>ORB-SLAM3 tracking coverage, GrassVIO recordings only</caption>
              <thead>
                <tr>
                  <th scope="col">Recording</th>
                  <th scope="col">Segment</th>
                  <th scope="col">OK / source RGB</th>
                  <th scope="col">Lost</th>
                </tr>
              </thead>
              <tbody>
                {file.data.orbslam3.map((row) => (
                  <tr key={`${row.recording}-${row.segment}`}>
                    <th scope="row">{row.recording}</th>
                    <td>{row.segment}</td>
                    <td>
                      {row.ok}/{row.sourceRgb}
                    </td>
                    <td>{row.lost}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : null}
        <SourceNote>
          <a href={publicUrl('data/trajectory-20261119.json')}>Walk comparison data</a>. A
          Freiburg sanity row from the tracker log is omitted here.
        </SourceNote>
      </Section>
      <Section id="depth-map" title="Registered depth map">
        <figure className="still is-plot">
          <img
            src={publicUrl('media/registered-map-20261119.png')}
            alt="Registered depth map for the sparse SfM reconstruction of recording 20261119_073137."
          />
          <figcaption>
            Registered map for the sparse SfM model. This image and the PLY download stay
            available when the viewer is closed or WebGL is unavailable. The cloud uses
            the walk world frame, with Z up.
          </figcaption>
        </figure>
        <PointCloudGate />
        <p>
          <a href={publicUrl('media/structure-world-20261119.ply')}>Download structure_world.ply</a>
          {' · '}
          <a href={publicUrl('data/trajectory-20261119.json')}>Download the count file</a>
        </p>
      </Section>
    </PageShell>
  )
}
