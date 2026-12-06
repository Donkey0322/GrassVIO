import { Link } from 'react-router-dom'
import { StillFigure } from '../components/media/StillFigure.tsx'
import { PipelineDiagram } from '../components/pipeline/PipelineDiagram.tsx'
import { SandboxPreview } from '../components/wind/SandboxPreview.tsx'
import { STILLS } from '../lib/media.ts'
import { AUTHORS, COURSE, ROUTES, sectionPath } from '../lib/paths.ts'

export function OverviewPage() {
  return (
    <main id="main" className="overview" tabIndex={-1}>
      <section className="hero">
        <div className="hero-copy">
          <p className="kicker">
            {COURSE.school} · {COURSE.code} · {COURSE.term}
          </p>
          <h1>When can visual odometry trust a feature on moving vegetation?</h1>
          <p className="lede">
            GrassVIO is a vegetation-aware visual front end. It estimates which landmarks to
            trust. It does not replace a VIO estimator. The site starts from a real lawn
            frame, then answers three measurement questions.
          </p>
          <ul className="hero-actions">
            <li>
              <Link className="button primary" to={ROUTES.pipeline}>
                Open the pipeline
              </Link>
            </li>
            <li>
              <Link className="button" to={ROUTES.wind}>
                Wind experiments
              </Link>
            </li>
          </ul>
          <p className="authors">
            {AUTHORS.map((author) => author.name).join(' · ')}
          </p>
        </div>
        <StillFigure still={STILLS.hero} className="hero-still" />
      </section>

      <section className="sandbox-band" aria-labelledby="sandbox-preview-heading">
        <SandboxPreview />
        <div>
          <p className="kicker">Illustrative sandbox</p>
          <h2 id="sandbox-preview-heading">See a match pushed off its prediction</h2>
          <p>
            A real lawn frame, with teaching points and arrows. Dragging the region does not
            change the formal wind RMSE.
          </p>
          <Link className="button" to={sectionPath(ROUTES.wind, 'explore')}>
            Explore the matches
          </Link>
        </div>
      </section>

      <section className="questions" aria-labelledby="questions-heading">
        <div className="section-intro">
          <p className="kicker">Results</p>
          <h2 id="questions-heading">Three questions the recordings can answer</h2>
        </div>
        <div className="question-grid">
          <Link className="question-card" to={ROUTES.features}>
            <StillFigure still={STILLS.hero} />
            <p className="kicker">Features &amp; RGB-D VO</p>
            <h3>Which descriptors still match the same point?</h3>
            <p>
              ORB, SIFT, HOG, and BFM share 450 geometric trials per cell. BFM order 5 keeps
              88.1% raw precision and 450/450 pose success at 20° yaw, then drops to 30.6%
              and 359/450 at a 0.2&nbsp;m height change. HOG at that yaw returns a pose on
              1/450 trials.
            </p>
          </Link>
          <Link className="question-card" to={ROUTES.wind}>
            <StillFigure still={STILLS.windTripod} />
            <p className="kicker">Wind experiments</p>
            <h3>Can screening recover a trajectory after wind-like offsets?</h3>
            <p>
              On the 121-frame primary case, unfiltered position RMSE is about 468.6&nbsp;mm.
              With a 0° prior, filtered RMSE falls to about 0.59&nbsp;mm. A 0.5° or 1°
              rotation error in the prior stops the filtered run at frame 0.
            </p>
          </Link>
          <Link className="question-card" to={ROUTES.trajectories}>
            <StillFigure still={STILLS.trajectory} />
            <p className="kicker">Trajectories &amp; 3D</p>
            <h3>How do RGB-D, IMU, and SfM compare on one walk?</h3>
            <p>
              Recording 20261119_073137 has 899 RGB-D and assisted-IMU frames, 38 SfM views,
              and 36 scored shared samples. Frame 2 is the world-frame anchor.
            </p>
          </Link>
        </div>
      </section>

      <section className="overview-pipeline" aria-labelledby="pipeline-heading">
        <div className="section-intro">
          <p className="kicker">Method</p>
          <h2 id="pipeline-heading">Three branches, one trajectory</h2>
          <p>
            Follow the three branches from recording to trajectory. Select a step to
            open the corresponding section.
          </p>
        </div>
        <PipelineDiagram compact />
        <p className="overview-pipeline-link">
          <Link to={ROUTES.pipeline}>Full interactive pipeline and original figure →</Link>
        </p>
      </section>
    </main>
  )
}
