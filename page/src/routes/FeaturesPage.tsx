import { Link } from 'react-router-dom'
import { PageShell, Section } from '../components/layout/PageShell.tsx'
import { StillFigure } from '../components/media/StillFigure.tsx'
import { STILLS } from '../lib/media.ts'
import { ROUTES, sectionPath } from '../lib/paths.ts'

export function FeaturesPage() {
  return (
    <PageShell
      route={ROUTES.features}
      kicker="Features & RGB-D VO"
      title="ORB, SIFT, HOG, and BFM on the same geometric trials"
      lede="The descriptor under test does not define ground truth. Reference points are propagated with geometry, depth, and pose, then ORB, SIFT, HOG, and BFM are scored on that shared candidate set."
    >
      <Section id="matching" title="Descriptor matching">
        <p>
          Two RGB frames feed descriptor matching and Lowe’s ratio test. The original
          pipeline draws this box twice, once per frame neighborhood; both web nodes land
          here. Methods implement <code>FeatureMethod</code> and register in
          <code> src/features/registry.py</code>. BFM is Bessel–Fourier moments, not
          brute-force matching.
        </p>
        <StillFigure still={STILLS.hero} />
      </Section>
      <Section id="depth-mapping" title="Depth mapping">
        <p>
          Stereo depth <code>D̂′</code> is mapped onto the RGB camera with
          <code> f(D̂′, K, K_D)</code>. This is the first depth box on the visual branch.
        </p>
      </Section>
      <Section id="depth-sampling" title="Depth sampling">
        <p>
          Mapped depth is sampled at matched pixel locations to obtain per-feature
          <code> Ẑ</code>. Sparse or missing samples stay visible in later reliability
          cues instead of being dropped silently.
        </p>
      </Section>
      <Section id="backprojection" title="Backprojection">
        <p>
          A pixel with valid depth becomes a camera-frame point
          <code> P = Z K⁻¹ p̃</code>. The same formula appears on both visual
          backprojection nodes in the original figure.
        </p>
      </Section>
      <Section id="pnp" title="PnP + RANSAC">
        <p>
          3D–2D correspondences yield a relative camera pose. Pose success and rotation
          error are reported only on trials that produce a pose; they are not averaged
          with failed trials as if they were zeros.
        </p>
      </Section>
      <Section id="pose-chaining" title="Physical motion transform">
        <p>
          Visual relative pose <code>Rᵛ, ΔCᵛ</code> is expressed in the same physical
          motion convention as the IMU and SfM branches before fusion. This is the visual
          “Physical Motion Transform” node.
        </p>
      </Section>
      <Section id="six-axes" title="Six motion axes">
        <p>
          Controlled warps use roll, pitch, yaw, and translations, including 20° yaw and
          0.2&nbsp;m height. Charts in the next stage will switch axes while holding the
          candidate set fixed.
        </p>
      </Section>
      <Section id="metrics" title="Precision, pose success, rotation error">
        <p>
          Headline numbers already locked for the site: BFM order 5 at 20° yaw has 88.1%
          raw precision and 100% pose success; the 0.2&nbsp;m z-axis trial falls to 30.6%
          and 80%. HOG at 20° yaw pose success is 1/450. Full six-axis plots come from
          <code> report/data/</code> in the content stage.
        </p>
        <p>
          Reliability after a match is a separate page:{' '}
          <Link to={sectionPath(ROUTES.reliability, 'scoring')}>landmark scoring</Link>.
        </p>
      </Section>
    </PageShell>
  )
}
