import { Link } from 'react-router-dom'
import { DescriptorCharts } from '../components/charts/DescriptorCharts.tsx'
import { Formula } from '../components/content/Formula.tsx'
import { SourceNote } from '../components/content/SourceNote.tsx'
import { PageShell, Section } from '../components/layout/PageShell.tsx'
import { StillFigure } from '../components/media/StillFigure.tsx'
import { STILLS } from '../lib/media.ts'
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
          section. ORB, SIFT, HOG, and BFM implement <code>FeatureMethod</code> and are
          registered in <code>src/features/registry.py</code>. Shared OpenCV matching lives in{' '}
          <code>src/features/opencv_match.py</code>. BFM is Bessel–Fourier moments: the
          magnitude is the rotation-sensitive descriptor used here, and the study fixes order 5.
          It is not brute-force matching.
        </p>
        <p>
          Fifteen D455f recordings contribute 30 evenly spaced color frames each. The second
          view is warped from the real frame by one known rotation or translation at a time.
          Roll and pitch tilt the camera, yaw spins the image in its plane, <em>x</em> and{' '}
          <em>y</em> slide across the lawn, and <em>z</em> changes height. Each cell is{' '}
          15 × 30 = 450 trials. Steps are 5/10/20° or 0.05/0.1/0.2 m.
        </p>
        <StillFigure still={STILLS.hero} />
        <figure className="still">
          <img
            src={publicUrl('media/camera-motion.png')}
            alt="One real lawn frame and five simulated second views: yaw, roll, pitch, height, and a combined motion, each with a depth panel."
            width={1956}
            height={1768}
          />
          <figcaption>
            Real frame and simulated second views used in the one-axis study. Yaw keeps a
            uniform 1.0 m depth; a +0.2 m height change shifts that plane to 1.2 m. Source:{' '}
            <code>report/fig/camera_motion.png</code>.
          </figcaption>
        </figure>
        <SourceNote>
          Report: <code>report/midterm.tex</code>, descriptor and two-frame VO sections.
          Tables: <code>report/data/precision_*.csv</code>.
        </SourceNote>
      </Section>
      <Section id="depth-mapping" title="Depth mapping">
        <p>
          The saved depth image is the stereo depth camera, not the color camera. Mapping
          lifts each valid depth with the depth intrinsics, applies the stored depth-to-color
          extrinsic, and writes color-camera <em>Z</em>. That is <em>f(D̂′, K, K<sub>D</sub>)</em>{' '}
          in the pipeline figure, implemented as <code>align_depth_to_color</code> in{' '}
          <code>src/channels/rgbd/pose/depth_alignment.py</code>.
        </p>
      </Section>
      <Section id="depth-sampling" title="Depth sampling">
        <p>
          Mapped depth is sampled at the matched pixels to get a per-feature <em>Z</em>. A
          missing sample stays missing. The pose solver later keeps ratio-test matches that
          have valid depth; it does not invent a depth for a hole in the grass.
        </p>
      </Section>
      <Section id="backprojection" title="Backprojection">
        <p>A pixel with valid depth becomes a point in the camera frame:</p>
        <Formula tex="P = Z K^{-1} \tilde{p}" label="Backprojection: P equals Z times K inverse times p tilde" />
        <p>
          The same expression is on both backprojection nodes of the original figure. Both
          links open this section.
        </p>
      </Section>
      <Section id="pnp" title="PnP + RANSAC">
        <p>
          3D–2D correspondences from the two frames enter PnP with RANSAC. A trial counts as
          a pose success only when that solver returns a pose. Failed trials are not entered
          as zero rotation error. Raw precision, measured before the ratio test and RANSAC,
          can stay moderate while the selected set is too thin to solve a pose. That is the
          HOG yaw case below.
        </p>
      </Section>
      <Section id="pose-chaining" title="Physical motion transform">
        <p>
          The visual relative pose is written in the same physical-motion convention as the
          IMU and SfM branches before they meet. On the pipeline this is the visual node
          labeled Visual motion transform. Chaining those relative steps is what the
          trajectory pages compare; this study itself stops at the two-frame pose.
        </p>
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
            <figcaption>Report figure, raw precision. <code>report/fig/precision_by_axis.png</code>.</figcaption>
          </figure>
          <figure className="still">
            <img src={publicUrl('media/report-pose-success-by-axis.png')} alt="Report figure of pose-success fraction by axis." />
            <figcaption>Report figure, pose success. HOG at yaw 20° is one trial. <code>report/fig/vo_success_by_axis.png</code>.</figcaption>
          </figure>
        </div>
        <figure className="still">
          <img src={publicUrl('media/report-rotation-by-axis.png')} alt="Report figure of median rotation error by axis, in degrees, for trials that returned a pose." />
          <figcaption>
            Report figure, median rotation error on successful poses. The HOG yaw 20° marker
            is the single success, 1.38°. <code>report/fig/vo_rotation_error_by_axis.png</code>.
          </figcaption>
        </figure>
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
          Locked checks against <code>report/data</code>: BFM yaw 20° precision rounds to
          88.1% and pose success is 450/450; BFM <em>z</em> 0.2 m precision rounds to 30.6%
          and the success count is 359/450; HOG yaw 20° success count is 1/450 and that
          trial’s rotation error rounds to 1.38°. SIFT success is 450/450 in every cell.
        </SourceNote>
      </Section>
    </PageShell>
  )
}
