import { PageShell, Section } from '../components/layout/PageShell.tsx'
import { StillFigure } from '../components/media/StillFigure.tsx'
import { STILLS } from '../lib/media.ts'
import { ROUTES } from '../lib/paths.ts'

export function WindPage() {
  return (
    <PageShell
      route={ROUTES.wind}
      kicker="Wind experiments"
      title="Synthetic offsets, then real grass in the wind"
      lede="The main interactive case is 20260926_102608b / primary / seed 11 / 121 frames, with the sobol-0218 policy. Real clips sit next to it so the same vocabulary — residual, prior, filtered trajectory — can be checked outdoors."
    >
      <Section id="explore" title="Explore the matches">
        <p>
          Stage 5 adds an illustrative sandbox: a real lawn still, a draggable disturbance
          region, and arrows from the static prediction to the shifted observation. Numbers
          in that mode describe the current sketch, not a published RMSE.
        </p>
        <StillFigure still={STILLS.hero} />
      </Section>
      <Section id="replay" title="Replay the experiment">
        <p>
          Replay uses one playback clock for play, pause, seek, and step. Switching prior
          pauses and keeps the shared frame index. Incomplete filtered runs mark
          “Stopped before the first pose step” instead of inventing a path. Charts and
          the 10&nbsp;fps / 121-frame mapping land in the replay stage.
        </p>
      </Section>
      <Section id="priors" title="Prior conditions">
        <p>
          Three locked cases, same recording and method:
        </p>
        <ul>
          <li>0° prior (true relative pose): unfiltered 121/121, RMSE ≈ 468.6&nbsp;mm; filtered 121/121, RMSE ≈ 0.59&nbsp;mm.</li>
          <li>0.5° rotation error: unfiltered 121/121; filtered 1/121, stopped at f0.</li>
          <li>1° rotation error: unfiltered 121/121; filtered 1/121, stopped at f0.</li>
        </ul>
        <p>65% of eligible matches receive a 3&nbsp;px coherent offset in the primary injection.</p>
      </Section>
      <Section id="real-recordings" title="Real recordings">
        <p>
          Tripod 20261106_084741, frames 126→127: one verified moving point (L03 leaf base)
          among ten static points with valid depth. Handheld 20261106_085224 f95–209 and
          20261106_085301 f185–229 use reviewed visible-wind / stable-light labels. Median
          step-rotation discrepancy versus gyro is reported for off / spatial / residual /
          random; both handheld segments complete tracking.
        </p>
        <div className="still-row">
          <StillFigure still={STILLS.windTripod} />
          <StillFigure still={STILLS.windHandheld} />
        </div>
      </Section>
    </PageShell>
  )
}
