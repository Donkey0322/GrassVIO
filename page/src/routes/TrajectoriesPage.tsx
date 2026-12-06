import { SourceNote } from '../components/content/SourceNote.tsx'
import { PageShell, Section } from '../components/layout/PageShell.tsx'
import { StillFigure } from '../components/media/StillFigure.tsx'
import { STILLS } from '../lib/media.ts'
import { publicUrl, ROUTES } from '../lib/paths.ts'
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

  return (
    <PageShell
      route={ROUTES.trajectories}
      kicker="Trajectories & 3D reconstruction"
      title="One handheld walk, three estimates"
      lede="Recording 20261119_073137 is the shared walk. SIFT RGB-D and RGB-D-assisted IMU each contribute 899 frames. Image-only SfM contributes 38 views. Frame 2 is the world-frame anchor and is excluded from difference scores. 36 shared samples are scored. These figures are static; equal-aspect interaction is a later stage."
    >
      <Section id="sfm" title="Structure from Motion">
        <p>
          The left pipeline branch matches RGB across views and builds a sparse
          reconstruction, then places it in the GrassVIO world frame with a rigid
          alignment. SfM keeps its own frames. Missing RGB frames stay empty rather than
          being interpolated. The span of registered views runs from frame 0 to frame 900,
          with 38 views actually registered.
        </p>
        <p>
          Upstream reconstruction attribution stays in the repository README. This page
          reports the imported trajectory and the registered depth map, not a new bundle
          adjustment.
        </p>
        <SourceNote>
          {file.data?.coverageNote} Coordinate frame <code>{file.data?.coordinateFrame ?? 'grassvio-world-frame-v1'}</code>,
          alignment <code>{file.data?.alignmentMode ?? 'rigid'}</code>.
        </SourceNote>
      </Section>
      <Section id="imu-integration" title="IMU integration">
        <p>
          Gyro and accelerometer samples between RGB timestamps integrate to a relative
          rotation and translation, the pipeline’s Integration node. The blue curve in the
          figures is <code>imu_fitted_to_sift_rgbd</code>: RGB-D-assisted IMU, not a raw
          inertial trajectory and not an independent translation truth. OpenVINS is a
          separate adapter and replay path, documented in{' '}
          <code>integrations/openvins/README.md</code>. It is not one of the three curves
          below.
        </p>
      </Section>
      <Section id="world-frame" title="World frame and physical transform">
        <p>
          Each branch has a physical-motion transform into <code>grassvio-world-frame-v1</code>.
          The anchor is frame {file.data?.anchorFrame ?? 2}, timestamp{' '}
          <code>{file.data?.anchorTimestampNs ?? '1795091497419595703'}</code> kept as a
          string so the nanosecond value is not rounded. That frame is drawn and then
          excluded from the scored differences. Visual, IMU, and SfM keep their own support.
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
      <Section id="trajectory-comparison" title="Camera trajectory comparison">
        <p>
          The top view is the published XY figure. Axes are in meters in the shared world
          frame. The printed footer on the PNG is cropped in the file; the full coverage
          sentence is the caption. An interactive toggle, hover, and equal-aspect check
          come later. Do not read absolute trajectory error off this plot: the walk has no
          motion-capture translation truth.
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
            zeros. Source PNGs:{' '}
            <code>out/analysis/sfm/20261119_073137/world/</code>.
          </figcaption>
        </figure>
        <h3>ORB-SLAM3 tracking coverage</h3>
        <p>
          Coverage here means frames the tracker accepted on that recording. It is not an
          error against the SIFT trajectory. ORB-SLAM3’s source count on this walk is 901
          RGB frames (0 through 900). The 899-frame SIFT and assisted-IMU series are a
          different frame set; both numbers are kept.
        </p>
        {file.data ? (
          <div className="table-scroll">
            <table className="data-table">
              <caption>ORB-SLAM3 baseline_summary.csv, GrassVIO recordings only</caption>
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
          <code>out/analysis/orbslam3/baseline_summary.csv</code> and{' '}
          <code>integrations/orbslam3/README.md</code>. A Freiburg sanity row in that CSV
          is omitted here.
        </SourceNote>
      </Section>
      <Section id="depth-map" title="Registered depth map">
        <figure className="still is-plot">
          <img
            src={publicUrl('media/registered-map-20261119.png')}
            alt="Registered depth map for the sparse SfM reconstruction of recording 20261119_073137."
          />
          <figcaption>
            Registered map for the sparse SfM model. The point cloud is the PLY download,
            not a viewer. Source: <code>depth_map/registered_map.png</code> and{' '}
            <code>structure_world.ply</code>.
          </figcaption>
        </figure>
        <p>
          <a href={publicUrl('media/structure-world-20261119.ply')}>Download structure_world.ply</a>
          {' · '}
          <a href={publicUrl('data/trajectory-20261119.json')}>Download the count file</a>
        </p>
      </Section>
    </PageShell>
  )
}
