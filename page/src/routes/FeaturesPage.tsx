import { Link } from 'react-router-dom'
import { DescriptorCharts } from '../components/charts/DescriptorCharts.tsx'
import { SourceNote } from '../components/content/SourceNote.tsx'
import { CombinedMotion } from '../components/features/CombinedMotion.tsx'
import { LightingChanges } from '../components/features/LightingChanges.tsx'
import { RecordingPrecision } from '../components/features/RecordingPrecision.tsx'
import {
  BackprojectionDemo,
  DepthMappingDemo,
  DepthSamplingDemo,
  MotionStepDemo,
  PnpDemo,
} from '../components/features/RgbFlow.tsx'
import { PageShell, Section } from '../components/layout/PageShell.tsx'
import { publicUrl, ROUTES, sectionPath } from '../lib/paths.ts'

export function FeaturesPage() {
  return (
    <PageShell
      route={ROUTES.features}
      kicker="Features & RGB-D VO"
      title="ORB, SIFT, HOG, and BFM on the same geometric trials"
      lede="The implementation question is whether a descriptor can still match the same lawn point after a known camera motion. Ground truth is the simulated warp, not the descriptor under test. Pose success and rotation error are scored only after that shared geometric check."
    >
      <Section id="matching" title="Descriptor matching">
        <p>
          Two RGB frames go through detection, description, and Lowe’s ratio test. The original
          pipeline draws that box twice, once beside each frame; both web nodes open this
          section. ORB, SIFT, HOG, and BFM share that step. BFM is Bessel–Fourier moments:
          the magnitude is the rotation-sensitive descriptor used here, and the study fixes
          order 5. It is not brute-force matching.
        </p>
        <p>
          Fifteen D455f recordings contribute 30 evenly spaced color frames each. The second
          view is warped from the real frame by one known rotation or translation at a time.
          Roll and pitch tilt the camera, yaw spins the image in its plane, <em>x</em> and{' '}
          <em>y</em> slide across the lawn, and <em>z</em> changes height. Each cell is{' '}
          15 × 30 = 450 trials. Steps are 5/10/20° or 0.05/0.1/0.2 m.
        </p>
        <figure className="still">
          <img
            src={publicUrl('media/camera-motion.png')}
            alt="One real lawn frame and five simulated second views: yaw, roll, pitch, height, and a combined motion, each with a depth panel."
            width={1956}
            height={1768}
          />
          <figcaption>
            Real frame and simulated second views from the one-axis study. Yaw keeps a
            uniform 1.0 m depth; a +0.2 m height change shifts that plane to 1.2 m. Similar
            leaves can be different points. When two candidates are too alike, the ratio test
            rejects the match. The drawn pairs in this figure are the study’s own panels, not
            the teaching markers used later on frame 126.
          </figcaption>
        </figure>
        <SourceNote>
          <a href={publicUrl('docs/midterm.pdf')}>Midterm report</a>
          {' · '}
          <a href={publicUrl('data/descriptor-axes.json')}>Descriptor trial data</a>
        </SourceNote>
      </Section>
      <Section id="depth-mapping" title="Depth mapping">
        <p>
          The saved depth image is the stereo depth camera, not the color camera. Mapping
          lifts each valid depth, moves it by the depth-to-color calibration, and writes
          color-camera <em>Z</em>. The example is the fixed-camera frame also shown on Data:
          recording 20261106_084741, frame 126.
        </p>
        <DepthMappingDemo />
        <p>
          The pipeline writes this step as <em>f(D̂′, K, K<sub>D</sub>)</em>. <em>K</em> is
          the color camera, <em>K<sub>D</sub></em> is the depth camera.
        </p>
        <SourceNote>
          <Link to={sectionPath(ROUTES.data, 'depth')}>Same frame on Data</Link>
          {' · '}
          <a href={publicUrl('docs/transform.pdf')}>Depth alignment method</a>
        </SourceNote>
      </Section>
      <Section id="depth-sampling" title="Depth sampling">
        <p>
          Mapped depth is sampled at a pixel to get <em>Z</em>. Markers A and B are teaching
          marks on this frame, placed so one lands on colored depth and one on black. They
          are not exported feature matches. A missing sample stays missing.
        </p>
        <DepthSamplingDemo />
      </Section>
      <Section id="backprojection" title="Backprojection">
        <p>
          A pixel gives a direction. Depth places the point along that ray. Both
          backprojection nodes in the pipeline open this section. <em>Z</em> is depth along
          the color camera’s optical axis, not the slant range.
        </p>
        <BackprojectionDemo />
      </Section>
      <Section id="pnp" title="PnP + RANSAC">
        <p>
          3D–2D correspondences from the two frames enter PnP with RANSAC. A trial counts as
          a pose success only when that solver returns a pose. Failed trials are not entered
          as zero rotation error. Raw precision can stay moderate while the selected set is
          too thin to solve a pose. That is the HOG yaw case in the charts.
        </p>
        <PnpDemo />
      </Section>
      <Section id="pose-chaining" title="Physical motion transform">
        <p>
          The visual relative pose is written in the same physical-motion convention as the
          IMU and SfM branches before they meet. This study stops at the two-frame pose.
          Chaining those steps is what the trajectory page compares.
        </p>
        <MotionStepDemo />
      </Section>
      <Section id="six-axes" title="Six motion axes" wide>
        <p>
          Choose an axis. The three charts use one table: raw match precision, pose success,
          and rotation error on the trials that returned a pose. Lines are also distinguished
          by dash pattern. Static copies of the report figures sit under the charts.
        </p>
        <DescriptorCharts />
        <div className="still-row">
          <figure className="still">
            <img src={publicUrl('media/report-precision-by-axis.png')} alt="Report figure of raw match fraction by axis for ORB, SIFT, HOG, and BFM." />
            <figcaption>Published raw-precision figure for the same grid.</figcaption>
          </figure>
          <figure className="still">
            <img src={publicUrl('media/report-pose-success-by-axis.png')} alt="Report figure of pose-success fraction by axis." />
            <figcaption>Published pose-success figure. HOG at yaw 20° is one trial.</figcaption>
          </figure>
        </div>
        <figure className="still">
          <img src={publicUrl('media/report-rotation-by-axis.png')} alt="Report figure of median rotation error by axis, in degrees, for trials that returned a pose." />
          <figcaption>
            Published median rotation error on successful poses. The HOG yaw 20° marker is
            the single success, 1.38°.
          </figcaption>
        </figure>
      </Section>
      <Section id="combined-motion" title="Combined motion" wide>
        <p>
          On one simulated combined motion, can SIFT and BFM still follow the known step
          once ORB is no longer setting the scale? Recording 20260926_155419 has 30 source
          pairs. Rotation components are degrees in the source camera frame. Translation is
          meters in that same frame. The known motion is the dashed line. These figures are
          the historical camera-local diagnostic, separate from the one-axis charts above.
        </p>
        <p>
          The charts use a rerun of the same combined motion on the 155419 extract: 30 source
          frames, one planar warp, then the current ratio test and PnP. The two images under
          the charts are the original report figures. HOG still returns no pose. SIFT’s median
          absolute error stays near a few thousandths of a degree and a few tenths of a
          millimeter. BFM’s largest median component is about 0.085° and 0.0013 m.
        </p>
        <CombinedMotion />
        <p>
          <a href={publicUrl('docs/midterm.pdf')}>Midterm report</a>
          {' · '}
          <a href={publicUrl('data/combined-motion-20260926.json')}>Download the rerun pairs (JSON)</a>
        </p>
        <SourceNote>
          The two report figures use different vertical scales. The charts above are the
          rerun, not a digitization of those images.
        </SourceNote>
      </Section>
      <Section id="across-recordings" title="Across recordings" wide>
        <p>
          Does the ranking hold from one lawn recording to the next? Only in part. The
          same combined motion is applied to 15 recordings, 30 frames each. SIFT barely
          moves between recordings. ORB and HOG move a lot, and ORB passes SIFT on some
          lawns.
        </p>
        <RecordingPrecision />
      </Section>
      <Section id="lighting" title="Lighting changes" wide>
        <p>
          The camera motion is held fixed and only the brightness of the second frame
          changes. Switch between a clean target, a uniform dimming, and two local shadows.
          The real footage this imitates is on the{' '}
          <Link to={sectionPath(ROUTES.data, 'moving-shadow')}>data page</Link>.
        </p>
        <LightingChanges />
      </Section>
      <Section id="metrics" title="Precision, pose success, rotation error">
        <p>
          At the largest step, the weak axis is not shared. HOG’s raw precision at yaw 20°
          is still 60.6%, but the ratio test keeps almost no correct matches and the solver
          returns a pose on 1 of 450 trials. BFM at yaw 20° stays at 88.1% raw precision and
          450/450 poses, with median rotation error 0.038°. The same BFM model at{' '}
          <em>z</em> = 0.2 m drops to 30.6% raw precision and 359/450 poses (79.8%, reported
          as 80%). SIFT returns a pose on every one-axis cell, and its median rotation error
          stays near 0.01° or below.
        </p>
        <p>
          Yaw at 20° moves the image by about 85 pixels, similar to a 0.2 m sideways slide
          at about 77 pixels, but the descriptor ranking is different. Pixel displacement
          alone does not explain the result. ORB returns a pose on every trial in this grid
          even where its raw precision is the lowest of the four, and its rotation error is
          larger than SIFT’s: 0.397° median at roll 20°, against 0.012° for SIFT.
        </p>
        <p>
          Reliability of a match that did succeed is a separate question.{' '}
          <Link to={sectionPath(ROUTES.reliability, 'scoring')}>Landmark scoring</Link>
          {' '}starts from the residual after this pose, not from precision alone.
        </p>
        <SourceNote>
          <a href={publicUrl('data/descriptor-axes.json')}>Descriptor trial data</a>. BFM yaw
          20° precision rounds to 88.1% and pose success is 450/450. BFM <em>z</em> 0.2 m
          precision rounds to 30.6% and the success count is 359/450. HOG yaw 20° succeeds
          on 1/450, and that trial’s rotation error rounds to 1.38°. SIFT succeeds on
          450/450 in every cell.
        </SourceNote>
      </Section>
    </PageShell>
  )
}
