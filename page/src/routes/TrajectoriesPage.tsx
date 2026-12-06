import { PageShell, Section } from '../components/layout/PageShell.tsx'
import { StillFigure } from '../components/media/StillFigure.tsx'
import { STILLS } from '../lib/media.ts'
import { ROUTES } from '../lib/paths.ts'

export function TrajectoriesPage() {
  return (
    <PageShell
      route={ROUTES.trajectories}
      kicker="Trajectories & 3D reconstruction"
      title="One handheld walk, three estimates"
      lede="Recording 20261119_073137 is the shared walk. SIFT RGB-D and RGB-D-assisted IMU each have 899 frames. Image-only SfM has 38 views. Frame 2 is the world-frame anchor and is excluded from difference scores. 36 shared samples are scored."
    >
      <Section id="sfm" title="Structure from Motion">
        <p>
          The left pipeline branch: multi-view RGB matches, then sparse structure. This
          site will show the registered depth map, a PLY download of
          <code> structure_world.ply</code>, and the SfM trajectory in the same world
          frame as the RGB-D paths. Attribution for the upstream reconstruction stays
          with the repo README.
        </p>
      </Section>
      <Section id="imu-integration" title="IMU integration">
        <p>
          Gyro and accel between RGB timestamps integrate to{' '}
          <code>{'Rⁱ_{i→i−1}, tⁱ_{i→i−1}'}</code>. Plots distinguish raw IMU from
          RGB-D-assisted IMU. OpenVINS appears as an adapter and replay resource, named
          by the translation or assistance it actually provides.
        </p>
      </Section>
      <Section id="world-frame" title="World frame and physical transform">
        <p>
          Each branch has a Physical Motion Transform into a shared world convention.
          Visual, IMU, and SfM keep their own support; XY plots use equal aspect. Metric
          scale and the frame-2 anchor will be labeled on the comparison figure, not
          burned into a cropped PNG footer.
        </p>
        <StillFigure still={STILLS.trajectory} />
      </Section>
      <Section id="assisted-estimates" title="Sensor fusion / assisted estimates">
        <p>
          Sensor fusion on the original figure is the meeting point of visual
          <code> Rᵛ, ΔCᵛ</code>, inertial <code> Rⁱ, ΔCⁱ</code>, and SfM
          <code> Rˢ, ΔCˢ</code>. The assisted IMU curve on this recording is
          RGB-D-assisted, not a claim of independent inertial translation truth.
        </p>
      </Section>
      <Section id="trajectory-comparison" title="Camera trajectory comparison">
        <p>
          Equal-aspect XY, XYZ components, method toggles, and frame hover are the
          trajectory-stage deliverable. ORB-SLAM3 is coverage on the specified recording,
          not an absolute trajectory error. Loop-return and stationary tests are the
          checks that do not need motion-capture ground truth.
        </p>
      </Section>
      <Section id="depth-map" title="Registered depth map">
        <p>
          The SfM package includes <code>depth_map/registered_map.png</code> and
          <code>structure_world.ply</code>. A static map and download are required; a
          Three.js orbit viewer is optional later if WebGL is available.
        </p>
      </Section>
    </PageShell>
  )
}
