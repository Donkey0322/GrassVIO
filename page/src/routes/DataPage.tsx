import { Link } from 'react-router-dom'
import { SourceNote } from '../components/content/SourceNote.tsx'
import { DatasetIndex } from '../components/data/DatasetIndex.tsx'
import { MovingShadow } from '../components/data/MovingShadow.tsx'
import { PageShell, Section } from '../components/layout/PageShell.tsx'
import { StillFigure } from '../components/media/StillFigure.tsx'
import { STILLS } from '../lib/media.ts'
import { publicUrl, ROUTES, sectionPath } from '../lib/paths.ts'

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
          Recording 20260926_102608b, frame 20. This sunny lawn frame is the source image
          for the descriptor warps and for the 121-frame synthetic wind route.
        </SourceNote>
      </Section>
      <Section id="rgb" title="RGB">
        <p>
          Color frames are the appearance source for ORB, SIFT, HOG, and BFM, and the image
          plane for residual arrows. The color camera is 640×480 with <em>f<sub>x</sub></em>{' '}
          = 385.305 px, <em>f<sub>y</sub></em> = 384.566 px, and principal point (323.055,
          250.531). The backprojection demo uses these same numbers.
        </p>
      </Section>
      <Section id="depth" title="Depth">
        <p>
          Saved depth is mono16 from the depth camera: meters = count × 0.001, so one count
          is one millimeter. It is not yet a color-camera image. The middle panel is that
          raw image, colorized for display. The right panel is the same frame after depth
          alignment: each valid depth is lifted, moved by the depth-to-color calibration,
          and written as color-camera <em>Z</em>. Nearer depths are warm, farther depths
          are cool, and black is missing. The display scale is 0.2–2.5 m on both panels.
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
        <p>
          <Link to={sectionPath(ROUTES.features, 'depth-mapping')}>Follow this frame through mapping, sampling, and backprojection</Link>
        </p>
        <SourceNote>
          Recording 20261106_084741, frame 126, tripod. Depth camera: <em>f<sub>x</sub></em> ={' '}
          <em>f<sub>y</sub></em> = 386.010 px, principal point (320.772, 240.890).{' '}
          <a href={publicUrl('docs/transform.pdf')}>Depth alignment method</a>.
        </SourceNote>
      </Section>
      <Section id="imu" title="IMU">
        <p>
          Gyro and accelerometer keep their own timestamps. Between two RGB frames they
          supply the rotation used to predict where a static point should move. On a
          tripod, large image motion with a near-zero gyro is vegetation, a bad match, or
          noise. The depth camera sits about (−30.2, 7.4, 16.0) mm from the IMU, with no
          extra rotation in the stored housing transform.
        </p>
        <figure className="timeline" aria-label="Two color frames with faster IMU samples between them">
          <div>
            <span>RGB frame</span>
            <span>RGB frame</span>
          </div>
          <p>Gyro and accelerometer samples, faster than the 30 Hz color frames. Sketch of the clock, not one clip’s sample count.</p>
        </figure>
        <p>
          The published rates in the bag metadata are 200 Hz gyro and 100 Hz accel, units
          rad/s and m/s². This page does not reprint device serial numbers.
        </p>
      </Section>
      <Section id="timestamps" title="Timestamps and sync">
        <p>
          Extraction keeps each sensor’s RealSense timestamp and does not resample. Filename
          index is not a sync key. On 20261106_084741 the nearest depth partner matches the
          RGB frame, but
          the bag clock and the RealSense clock disagree by milliseconds; alignment uses
          the RealSense clock. Gyro and accel show the same clock warning on every RGB
          frame of that clip. Samples were not dropped or interpolated.
        </p>
      </Section>
      <Section id="calibration" title="Intrinsics and extrinsics">
        <p>
          Pipeline mapping is <em>f(D̂′, K, K<sub>D</sub>)</em>. <em>K</em> is the color
          camera. <em>K<sub>D</sub></em> is the depth camera. The two cameras look in nearly
          the same direction; the stored translation’s dominant term is −59.0 mm along the
          depth camera’s <em>x</em> axis. The pose path keeps the stored color-to-IMU
          transform. Rebuilding it from the other two stored transforms would move the
          translation by at most 0.12 mm.
        </p>
        <figure className="ray-figure">
          <svg viewBox="0 0 420 150" role="img" aria-label="Color and depth cameras side by side, looking the same way, with a short baseline between them.">
            <rect x="70" y="48" width="36" height="28" />
            <rect x="150" y="48" width="36" height="28" />
            <text x="62" y="96">Color</text>
            <text x="146" y="96">Depth</text>
            <line x1="88" y1="48" x2="40" y2="18" />
            <line x1="168" y1="48" x2="220" y2="18" />
            <text x="240" y="70">Baseline about 59 mm</text>
          </svg>
          <figcaption>
            Sketch of the two cameras. Intrinsics set each camera’s pixel grid. The
            baseline is the stored depth-to-color translation, not a new measurement.
          </figcaption>
        </figure>
      </Section>
      <Section id="condition-labels" title="Wind and illumination labels">
        <p>
          Reviewed segment labels record camera motion, visible wind, and lighting. The
          clips used later are the tripod pair 20261106_084741 frames 126→127, and the
          handheld visible-wind, stable-light intervals 20261106_085224 frames 95–209 and
          20261106_085301 frames 185–229. A label is not itself a motion residual.
        </p>
      </Section>
      <Section id="moving-shadow" title="A moving shadow, recorded" wide>
        <p>
          What does a lighting change look like when the camera and the grass are both
          still? On the tripod recording 20261106_085611 a shadow sweeps the lower left of
          the lawn. Step between the three frames, or show what changed since the first.
        </p>
        <MovingShadow />
        <p>
          Between f75 and f88 the marked region darkens by 14.3 gray levels and the whole
          frame by 8.5. The lawn texture stays where it was. A descriptor now sees the same
          points under a different brightness, with no camera motion to explain it.
        </p>
        <p>
          <Link to={sectionPath(ROUTES.features, 'lighting')}>
            The same kind of change, applied under control to simulated pairs
          </Link>
          .
        </p>
      </Section>
      <Section id="dataset-index" title="Dataset index" wide>
        <p>
          Every recording behind this site, with the reviewed labels counted by segment.
          Uncertain labels stay uncertain; they are not folded into either side.
        </p>
        <DatasetIndex />
      </Section>
    </PageShell>
  )
}
