import { SourceNote } from '../components/content/SourceNote.tsx'
import { PageShell, Section } from '../components/layout/PageShell.tsx'
import { StillFigure } from '../components/media/StillFigure.tsx'
import { STILLS } from '../lib/media.ts'
import { publicUrl, ROUTES } from '../lib/paths.ts'

export function DataPage() {
  return (
    <PageShell
      route={ROUTES.data}
      kicker="Data & calibration"
      title="RGB, stereo depth, and IMU from a D455f"
      lede="Capture uses an Intel RealSense D455f. Depth is stereo disparity in the depth camera, then projected onto the color image. Extraction keeps original timestamps and does not resample, pair, or drop frames."
    >
      <Section id="capture" title="Capture setup">
        <p>
          The sensor is a RealSense D455f (RGB, stereo IR, IMU). The project plan also names
          an NVIDIA Jetson Orin Nano; the measurements on this site come from the recorded
          bags, not from a robot. Typical color is 640×480 at 30 Hz. Gyro is faster than
          accel, and both are faster than color. Tripod clips isolate vegetation motion;
          handheld clips mix it with camera motion.
        </p>
        <StillFigure still={STILLS.hero} />
        <SourceNote>
          Recording <code>20260926_102608b</code>, frame 20. This sunny lawn frame is the
          source image for the descriptor warps and for the 121-frame synthetic wind route.
        </SourceNote>
      </Section>
      <Section id="rgb" title="RGB">
        <p>
          Color frames are the appearance source for ORB, SIFT, HOG, and BFM, and the image
          plane for residual arrows. The color camera used by the pose code is 640×480 with{' '}
          <em>f<sub>x</sub></em> = 385.305 px, <em>f<sub>y</sub></em> = 384.566 px, principal
          point (323.055, 250.531). Those constants are <code>COLOR</code> in{' '}
          <code>src/channels/calibration.py</code>.
        </p>
      </Section>
      <Section id="depth" title="Depth">
        <p>
          Saved depth is mono16 from the depth camera: meters = count × 0.001, so one count
          is one millimeter. It is not yet a color-camera image. The middle panel is that
          raw image, colorized for display. The right panel is the same frame after{' '}
          <code>align_depth_to_color</code>: each valid depth is lifted with the depth
          intrinsics, moved by the stored depth-to-color extrinsic, and written as
          color-camera <em>Z</em>. Nearer depths are warm, farther depths are cool, and
          black is missing. The display scale is 0.2–2.5 m on both panels.
        </p>
        <div className="trio">
          <StillFigure still={STILLS.windTripod} />
          <figure className="still">
            <img
              src={publicUrl('media/depth/20261106_084741_f000126_depth.jpg')}
              alt="Colorized stereo depth for recording 20261106_084741 frame 126, still in the depth camera."
              width={640}
              height={480}
            />
            <figcaption>
              Raw stereo depth, same frame. 252,817 of 307,200 pixels are nonzero.
            </figcaption>
          </figure>
          <figure className="still">
            <img
              src={publicUrl('media/depth/20261106_084741_f000126_depth_on_rgb.jpg')}
              alt="Depth projected onto the RGB camera for recording 20261106_084741 frame 126."
              width={640}
              height={480}
            />
            <figcaption>
              Depth projected onto RGB. 239,156 pixels keep a depth. Holes in the grass
              stay empty.
            </figcaption>
          </figure>
        </div>
        <SourceNote>
          Recording <code>20261106_084741</code>, frame 126, tripod. Projection code:{' '}
          <code>src/channels/rgbd/pose/depth_alignment.py</code>. Depth intrinsics in the
          same calibration module: <em>f<sub>x</sub></em> = <em>f<sub>y</sub></em> = 386.010 px,
          principal point (320.772, 240.890).
        </SourceNote>
      </Section>
      <Section id="imu" title="IMU">
        <p>
          Gyro and accelerometer keep their own timestamps. Between two RGB frames they
          supply the rotation used to predict where a static point should move. On a
          tripod, large image motion with a near-zero gyro is vegetation, a bad match, or
          noise. The housing transform used by the code is <code>DEPTH_TO_IMU</code>, a
          translation of about (−30.2, 7.4, 16.0) mm with identity rotation.
        </p>
        <p>
          The published rates in the bag metadata are 200 Hz gyro and 100 Hz accel, units
          rad/s and m/s². This page does not reprint device serial numbers.
        </p>
      </Section>
      <Section id="timestamps" title="Timestamps and sync">
        <p>
          Extraction writes <code>global_timestamp_ns</code> from the RealSense timestamp
          field and does not resample. Filename index is not a sync key. On{' '}
          <code>20261106_084741</code> the nearest depth partner matches the RGB frame, but
          the bag clock and the RealSense clock disagree by milliseconds; alignment uses
          the RealSense clock. Gyro and accel show the same clock warning on every RGB
          frame of that clip. Samples were not dropped or interpolated.
        </p>
      </Section>
      <Section id="calibration" title="Intrinsics and extrinsics">
        <p>
          Pipeline mapping is <em>f(D̂′, K, K<sub>D</sub>)</em>. <em>K</em> is the color
          matrix above. <em>K<sub>D</sub></em> is the depth matrix. The depth-to-color
          rotation is nearly identity, with a translation whose dominant term is −59.0 mm
          along the depth camera’s <em>x</em> axis. The implementation keeps the stored
          color-to-IMU matrix rather than recomposing it; the comment in{' '}
          <code>calibration.py</code> bounds the translation difference of that choice at
          0.12 mm.
        </p>
      </Section>
      <Section id="condition-labels" title="Wind and illumination labels">
        <p>
          Reviewed segment labels record camera motion, visible wind, and lighting. They
          live in <code>data/recording_labels/segments.csv</code>. The clips used later are
          the tripod pair <code>20261106_084741</code> frames 126→127, and the handheld
          visible-wind / stable-light intervals <code>20261106_085224</code> frames 95–209
          and <code>20261106_085301</code> frames 185–229. A label is not itself a motion
          residual.
        </p>
      </Section>
    </PageShell>
  )
}
