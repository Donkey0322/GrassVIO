import { Link } from 'react-router-dom'
import { PageShell, Section } from '../components/layout/PageShell.tsx'
import { ROUTES, sectionPath } from '../lib/paths.ts'

export function DiscussionPage() {
  return (
    <PageShell
      route={ROUTES.discussion}
      kicker="Discussion"
      title="What the measurements support, and what they do not"
      lede="Each question below is tied to a sourced example. A negative or conditional BFM result is an acceptable outcome. Absolute trajectory error is not claimed where the recording has no independent translation truth."
    >
      <Section id="descriptor-failure" title="When descriptors fail">
        <p>
          BFM is built for in-plane rotation and some smooth deformation. It can lose to
          HOG under large 3D viewpoint change and is sensitive to illumination. The locked
          contrast is BFM order 5 at 20° yaw (88.1% precision, 100% pose success) versus
          the 0.2&nbsp;m height change (30.6%, 80%), with HOG yaw-20° pose success at
          1/450. Charts and per-axis tables belong with{' '}
          <Link to={sectionPath(ROUTES.features, 'metrics')}>Features metrics</Link>.
        </p>
      </Section>
      <Section id="prior-bias" title="Prior bias and filtering">
        <p>
          Screening is not free of the pose prior. On the 121-frame primary wind case, a
          0° prior lets the filter finish with ≈0.59&nbsp;mm RMSE, while 0.5° and 1°
          rotation error stop the filtered run before the first pose step. Unfiltered
          tracking still finishes all 121 frames. That example lives on{' '}
          <Link to={sectionPath(ROUTES.wind, 'priors')}>Wind priors</Link>.
        </p>
      </Section>
      <Section id="no-independent-truth" title="What real recordings can support">
        <p>
          Outdoor walks do not have motion-capture translation truth. Handheld wind
          segments report median step-rotation discrepancy versus gyro, tracking
          completion, and reviewed labels. The three-way walk reports overlap, the frame-2
          anchor, and 36 scored shared samples — not an absolute RMSE against a surveyed
          path. Stationary tests, known rotations, loop-return, and repeatable paths are
          the claims those references can support.
        </p>
      </Section>
    </PageShell>
  )
}
