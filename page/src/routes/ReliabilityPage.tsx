import { Link } from 'react-router-dom'
import { PageShell, Section } from '../components/layout/PageShell.tsx'
import { StillFigure } from '../components/media/StillFigure.tsx'
import { STILLS } from '../lib/media.ts'
import { ROUTES, sectionPath } from '../lib/paths.ts'

export function ReliabilityPage() {
  return (
    <PageShell
      route={ROUTES.reliability}
      kicker="Landmark reliability"
      title="Which tracks look like static-world landmarks right now?"
      lede="A match can be correct as appearance and still be a bad landmark if the grass moved. Reliability fuses residual, neighborhood, persistence, depth quality, and (when wired) appearance change. It is the extra pipeline node between matching and pose."
    >
      <Section id="scoring" title="Reliability score">
        <p>
          The compact model is{' '}
          <code>{'Rᵢ(t) = f(‖rᵢ‖, Cᵢ^{sp}, Dᵢ^{loc}, Dᵢ^{temp}, Lᵢ, qᵢᴰ, dᵢ^{app})'}</code>
          {' '}with <code>{'Rᵢ ∈ [0, 1]'}</code>. Stage 2 will typeset the projection and score
          formulas with KaTeX. Active cues follow each experiment’s config, not a single
          global checklist.
        </p>
      </Section>
      <Section id="residual" title="Residual versus static prediction">
        <p>
          IMU rotation between frames predicts where a static point should appear. The
          residual is observed image motion minus that camera-only prediction. On a
          tripod, a large residual with near-zero gyro is vegetation motion, a mismatch,
          or noise — not ego-motion.
        </p>
        <StillFigure still={STILLS.windTripod} />
      </Section>
      <Section id="neighborhood" title="Neighborhood cues">
        <p>
          Vegetation can move with correlated neighbors while still deforming. Spatial
          consistency alone does not separate a rigid object from windblown grass, so the
          score also looks at local non-rigid structure.
        </p>
      </Section>
      <Section id="persistence" title="Temporal persistence">
        <p>
          A point that survives many frames with consistent geometry is more useful than
          one that flickers. Wind makes deformation intermittent, so lifetime is combined
          with appearance and motion rather than used alone.
        </p>
      </Section>
      <Section id="active-cues" title="Cues used in each experiment">
        <p>
          Two-frame spatial filtering and the multi-frame model are separate. Appearance
          is listed only where the implementation actually connected it. The wind replay
          uses the <code>sobol-0218</code> policy on the primary 121-frame case; guarded
          fallback policies are labeled on their own.
        </p>
        <p>
          See the synthetic offsets on{' '}
          <Link to={sectionPath(ROUTES.wind, 'replay')}>Wind replay</Link>
          {' '}and the two-frame matching that feeds this score on{' '}
          <Link to={sectionPath(ROUTES.features, 'matching')}>Features</Link>.
        </p>
      </Section>
    </PageShell>
  )
}
