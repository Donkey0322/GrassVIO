import { StillFigure } from '../components/media/StillFigure.tsx'
import { PageShell, Section } from '../components/layout/PageShell.tsx'
import { STILLS } from '../lib/media.ts'
import { ROUTES } from '../lib/paths.ts'

export function DataPage() {
  return (
    <PageShell
      route={ROUTES.data}
      kicker="Data & calibration"
      title="RGB, stereo depth, and IMU from a D455f"
      lede="Capture stays on the Intel RealSense D455f. Depth is stereo disparity, not a separate ToF camera. Extraction keeps original timestamps; pairing happens later."
    >
      <Section id="capture" title="Capture setup">
        <p>
          Hardware is an Intel RealSense D455f (RGB, stereo IR, IMU) with an NVIDIA Jetson
          Orin Nano in the project plan. Typical RGB is 640×480 at 30&nbsp;Hz; gyro and
          accel run faster. Tripod clips come first, handheld later. No robot is required.
        </p>
        <StillFigure still={STILLS.hero} />
      </Section>
      <Section id="rgb" title="RGB">
        <p>
          Color frames are the appearance source for ORB, SIFT, HOG, and BFM, and the
          image plane for residual overlays. Public stills on this site are JPEG posters
          of native 640×480 extracts. Full sequences stay in local <code>out/extract/</code>.
        </p>
      </Section>
      <Section id="depth" title="Depth">
        <p>
          Depth is derived from stereo, then mapped onto RGB. Thin grass produces
          intermittent holes, so missing depth is a cue rather than an automatic reject.
          Later pages will show one frame as RGB, raw depth, and depth projected to RGB.
        </p>
      </Section>
      <Section id="imu" title="IMU">
        <p>
          Gyro and accelerometer streams keep their own timestamps. Between two RGB
          frames they supply the rotation used for a static-world image-motion prediction.
          On a tripod, large image motion with near-zero gyro is vegetation, a bad match,
          or noise.
        </p>
      </Section>
      <Section id="timestamps" title="Timestamps and sync">
        <p>
          Extraction writes <code>global_timestamp_ns</code> and does not resample, pair,
          or drop frames. JSON exports keep large nanosecond values as strings, or convert
          them to relative milliseconds at export time.
        </p>
      </Section>
      <Section id="calibration" title="Intrinsics and extrinsics">
        <p>
          Camera matrix <code>K</code>, depth-camera matrix <code>K_D</code>, and the
          RGB–depth extrinsics live with the recording calibration. Pipeline mapping is
          written <code>f(D̂′, K, K_D)</code>. Stored D455f matrices are in
          <code> src/channels/calibration.py</code>.
        </p>
      </Section>
      <Section id="condition-labels" title="Wind and illumination labels">
        <p>
          Recording metadata marks camera still or moving, vegetation still or moving, and
          illumination stable or changing. Reviewed wind segments for
          20261106_085224 and 20261106_085301, and the L03 leaf-base audit on
          20261106_084741, come from <code>data/recording_labels/</code>.
        </p>
        <StillFigure still={STILLS.windTripod} />
      </Section>
    </PageShell>
  )
}
