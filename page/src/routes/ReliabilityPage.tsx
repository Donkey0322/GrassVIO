import { Link } from 'react-router-dom'
import { Formula } from '../components/content/Formula.tsx'
import { SourceNote } from '../components/content/SourceNote.tsx'
import { PageShell, Section } from '../components/layout/PageShell.tsx'
import { StillFigure } from '../components/media/StillFigure.tsx'
import { MixedCorruption } from '../components/reliability/MixedCorruption.tsx'
import { STILLS } from '../lib/media.ts'
import { publicUrl, ROUTES, sectionPath } from '../lib/paths.ts'

export function ReliabilityPage() {
  return (
    <PageShell
      route={ROUTES.reliability}
      kicker="Landmark reliability"
      title="Which tracks look like static-world landmarks right now?"
      lede="A match can be photometrically plausible and still be a bad landmark if the grass moved. The score compares a point’s residual with its neighbors and with its own history. It is the extra pipeline node between matching and pose."
    >
      <Section id="scoring" title="Reliability score">
        <p>
          For a point with depth <em>z<sub>i</sub></em>, the model predicts the next pixel
          as if the point were static under the camera motion <em>(R, t)</em>:
        </p>
        <Formula
          tex="\mathbf{X}_i = z_i K^{-1}\begin{bmatrix}\mathbf{p}_i\\1\end{bmatrix},\quad \mathbf{X}_i' = R\mathbf{X}_i+\mathbf{t},\quad \widehat{\mathbf{p}}_i=\pi(K\mathbf{X}_i'),\quad \mathbf{r}_i=\mathbf{p}_i^{\mathrm{obs}}-\widehat{\mathbf{p}}_i"
          label="Static prediction and residual. X is the back-projected point, p-hat is its predicted pixel, r is observed minus predicted."
        />
        <p>
          The prediction requires <em>z<sub>i</sub></em> &gt; 0.05 m, and the moved point
          must stay at least 0.05 m in front of the camera. A large residual is not used
          by itself. Pixel gaps become cues <em>c(x) = exp(−x / λ)</em> with λ = 4 px,
          and the cues combine in log-odds:
        </p>
        <Formula
          tex="\ell = \ell_0 - \sum_k w_k(1-c_k), \qquad R = \frac{1}{1+e^{-\ell}}"
          label="Log-odds score. R is the logistic of ell. ell-zero is 2.2, so a perfect point scores about 0.90."
        />
        <p>
          <em>ℓ<sub>0</sub></em> = 2.2, so a point whose every cue is 1 scores about 0.90.
          Weights in the written model are hand-set: spatial 2.5, deformation 2.0,
          temporal 1.5, persistence 2.5, depth 0.6, appearance 1.5. The wind replay uses a
          searched policy instead, and leaves appearance out. The four cards on the overview
          are the reason these cues exist: a large residual can be a bad match, a rigid
          group, or deforming leaves.
        </p>
        <SourceNote>
          <a href={publicUrl('docs/reliability_model.pdf')}>Reliability model report</a>
        </SourceNote>
      </Section>
      <Section id="residual" title="Residual versus static prediction">
        <p>
          <em>r<sub>i</sub></em> is observed image motion minus the camera-only prediction.
          On the tripod clip 20261106_084741, frames 126→127, the reviewed moving point is
          L03, the base of a pale leaf. Ten other points in that pair have valid depth and
          are static. Two more static points lack depth and are left out.
        </p>
        <figure className="residual-pair">
          <StillFigure still={STILLS.windTripod} />
          <div>
            <p>
              <strong>Observed</strong> is where the point went in the image.{' '}
              <strong>Predicted</strong> is where a static point would go from the camera
              motion alone.
            </p>
            <Formula
              tex="\mathbf{r}_i(t)=\mathbf{u}_i^{obs}(t)-\widehat{\mathbf{u}}_i^{cam}(t)"
              label="Residual equals observed image motion minus the predicted camera-only motion."
            />
            <p>
              On this pair the camera is still, so the prediction is nearly the same pixel.
              L03’s residual is 7.170 px. The median of the ten static points is 0.097 px.
              The arrows are not drawn on the photo, because these reviewed points are not
              a published overlay.
            </p>
          </div>
        </figure>
        <div className="table-scroll">
          <table className="data-table">
            <caption>L03 against the median of 10 static points with valid depth</caption>
            <thead>
              <tr>
                <th scope="col">Point</th>
                <th scope="col">Residual (px)</th>
                <th scope="col">residual_only</th>
                <th scope="col">Fused, temporal = 1</th>
                <th scope="col">Full R</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row">L03, moving leaf base</th>
                <td>7.170</td>
                <td>0.167</td>
                <td>0.476</td>
                <td>0.319</td>
              </tr>
              <tr>
                <th scope="row">Still median, n = 10</th>
                <td>0.097</td>
                <td>0.976</td>
                <td>0.898</td>
                <td>0.898</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p>
          Both the raw residual and the fused score rank L03 below all ten static points.
          That is one verified moving point, not a lawn-wide detector.
        </p>
        <StillFigure still={STILLS.windTripod} />
      </Section>
      <Section id="neighborhood" title="Neighborhood cues">
        <p>
          The neighborhood is every point within ρ = 80 px, including the point itself,
          and it needs at least four other points. Innovation is the distance from the
          component-wise median residual of that neighborhood. Spread is the median
          absolute deviation of the same residuals. Vegetation can move together and still
          deform, so a coherent residual field is not automatically a rigid object or an
          ego-motion error.
        </p>
        <figure className="still">
          <img
            src={publicUrl('media/coordinate-offsets.png')}
            alt="Synthetic match offsets: 65 percent of eligible matches shifted by 3 pixels in one direction, shown on a lawn frame and in a zoomed inset."
          />
          <figcaption>
            Published picture of the primary synthetic injection: 65% of eligible matches
            shifted 3 px in one direction, with a zoomed inset. It belongs to the wind
            replay, not to the L03 tripod pair, and it is not the interactive sandbox.
          </figcaption>
        </figure>
      </Section>
      <Section id="persistence" title="Temporal persistence">
        <p>
          Temporal spread is the standard deviation of innovation along the track so far,
          and it needs at least two values. Persistence is the fraction of processed frames
          in which the track was seen. Wind makes deformation intermittent, so lifetime is
          not used alone. In the two-frame spatial filter used on the handheld clips,
          temporal, persistence, depth, and appearance are held at 1. That filter is not
          the multi-frame model.
        </p>
        <figure className="track-sketch" aria-label="A short track that is seen, missed, then seen again">
          <ol>
            <li>Seen</li>
            <li>Seen</li>
            <li>Missed</li>
            <li>Seen</li>
            <li>Missed</li>
          </ol>
          <figcaption>
            Sketch of an intermittent track. Persistence is the fraction of processed
            frames in which the point was seen. It is not used by itself.
          </figcaption>
        </figure>
      </Section>
      <Section id="active-cues" title="Cues used in each experiment">
        <div className="table-scroll">
          <table className="data-table">
            <caption>Which cues the reported experiments actually turn on</caption>
            <thead>
              <tr>
                <th scope="col">Experiment</th>
                <th scope="col">Active</th>
                <th scope="col">Held neutral or absent</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row">Two-frame spatial filter, handheld wind</th>
                <td>Neighborhood innovation and spread</td>
                <td>Temporal, persistence, depth, appearance = 1</td>
              </tr>
              <tr>
                <th scope="row">residual_only</th>
                <td>Pixel residual, exp(−‖r‖ / 4)</td>
                <td>No neighborhood term</td>
              </tr>
              <tr>
                <th scope="row">sobol-0218, 121-frame primary</th>
                <td>Spatial, deformation, temporal, persistence, residual</td>
                <td>Appearance absent. Depth does not vary inside the scorable set, so it is not searched.</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p>
          Appearance consistency is still the descriptor study on the{' '}
          <Link to={sectionPath(ROUTES.features, 'metrics')}>features page</Link>. The
          trackers that feed the score supply position and depth, so the appearance cue
          is always 1 and its weight does not change any reported score. The selected
          wind policy and its three priors are on{' '}
          <Link to={sectionPath(ROUTES.wind, 'priors')}>Wind priors</Link>.
        </p>
        <SourceNote>
          <a href={publicUrl('docs/reliability_model.pdf')}>Reliability model report</a>
          {' · '}
          <Link to={sectionPath(ROUTES.resources, 'technical')}>Technical references</Link>
        </SourceNote>
      </Section>
      <Section id="mixed-corruption" title="Full score against the residual alone" wide>
        <p>
          Do the neighborhood and time cues add anything once the residual is in the score?
          Two recordings that were not used to choose the weights get a mix of three offset
          patterns at once. The full score and the residual cue alone keep the same share of
          matches.
        </p>
        <MixedCorruption />
        <p>
          With a true prior both filters recover the path: unfiltered ends at 47.96 and
          41.99 mm, the full score at 1.69 and 2.06 mm, and the residual alone at 1.49 and
          1.50 mm. The residual alone is no worse on either recording, so this test does
          not show a gain from the added cues. With a 1° prior both filters stop at the
          first pose step, on clean and on mixed input, while the unfiltered run finishes.
        </p>
        <p>
          <Link to={sectionPath(ROUTES.wind, 'filter-conditions')}>The same filter on primary and scattered offsets</Link>.
        </p>
      </Section>
    </PageShell>
  )
}
