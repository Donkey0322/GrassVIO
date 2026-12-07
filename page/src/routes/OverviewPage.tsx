import { lazy, Suspense, useState } from 'react'
import { Link } from 'react-router-dom'
import { PipelineDiagram } from '../components/pipeline/PipelineDiagram.tsx'

const Formula = lazy(() =>
  import('../components/content/Formula.tsx').then((module) => ({ default: module.Formula })),
)
import { StillFigure } from '../components/media/StillFigure.tsx'
import { STILLS } from '../lib/media.ts'
import { AUTHORS, COURSE, PRESENTATION_URL, ROUTES, sectionPath } from '../lib/paths.ts'

export function OverviewPage() {
  const [formulaReady, setFormulaReady] = useState(false)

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
              <a className="button" href={PRESENTATION_URL}>
                Watch the presentation
              </a>
            </li>
          </ul>
          <p className="authors">
            {AUTHORS.map((author) => author.name).join(' · ')}
          </p>
        </div>
        <StillFigure still={STILLS.hero} />
      </section>

      <section className="problem" aria-labelledby="problem-heading">
        <p className="kicker">The problem</p>
        <h2 id="problem-heading">Why is camera motion hard to estimate on grass?</h2>
        <p>
          Visual odometry estimates camera motion from the way pixels move between nearby
          frames. On a lawn that shift is not the camera alone. A leaf can be matched
          correctly in both frames and still move on its own, so the motion estimate picks
          up the grass. Viewpoint, illumination, and measurement noise change the picture
          as well.
        </p>
        <ul className="obstacle-list">
          <li>Repetitive local texture</li>
          <li>Viewpoint change</li>
          <li>Illumination change</li>
          <li>Non-rigid motion from wind</li>
        </ul>
        <div className="compare-pair">
          <figure className="still teach-frame">
            <div className="teach-photo">
            <img src={STILLS.windTripod.src} alt={STILLS.windTripod.alt} width={640} height={480} />
            <svg viewBox="0 0 640 480" aria-hidden="true">
              <path d="M250 210 C270 190 300 188 318 206" />
              <path d="M430 280 C448 262 470 260 488 278" />
            </svg>
            </div>
            <figcaption>
              Fixed camera, wind on the lawn. The arrows are a sketch of image motion, not
              measured tracks. With the camera still, that motion is the grass, a bad match,
              or noise.
            </figcaption>
          </figure>
          <figure className="still">
            <img src={STILLS.windHandheld.src} alt={STILLS.windHandheld.alt} width={640} height={480} />
            <figcaption>
              Moving camera. The walk and the grass change the same frames, so the two
              motions are no longer separate.
            </figcaption>
          </figure>
        </div>
        <p className="problem-close">
          A correct leaf match can still be a poor landmark. The fixed-camera clip is the
          clearest place to see that difference.
        </p>
        <details
          className="reader-details"
          onToggle={(event) => {
            if (event.currentTarget.open) setFormulaReady(true)
          }}
        >
          <summary>The three parts of an observed pixel shift</summary>
          {formulaReady ? (
            <Suspense fallback={<p>Loading the formula…</p>}>
              <Formula
                tex="\mathbf{u}_i^{obs}=\mathbf{u}_i^{cam}+\mathbf{u}_i^{env}+\mathbf{n}_i"
                label="Observed pixel motion equals camera motion plus environment motion plus noise."
              />
            </Suspense>
          ) : null}
          <p>
            Static-world odometry treats the environment term as zero. Wind is that term.
            The arrows on the fixed-camera frame are only a sketch of it.
          </p>
        </details>
        <p>
          The same question matters for a mower or any platform that has to move across
          grass: which points can be treated as still. That is a research motivation. These
          pages measure it on recorded lawn clips, not on a vehicle.
        </p>
        <div className="cue-grid" aria-label="Four kinds of image motion the reliability model is meant to separate">
          <article>
            <h3>Still point</h3>
            <p>The pixel follows the camera. This is the landmark visual odometry wants.</p>
          </article>
          <article>
            <h3>Wrong match</h3>
            <p>A similar leaf is a different point. The shift does not agree with its neighbors.</p>
          </article>
          <article>
            <h3>Rigid group</h3>
            <p>Nearby points move together and keep their shape, like one object.</p>
          </article>
          <article>
            <h3>Deforming leaves</h3>
            <p>Nearby blades move together and also change shape from frame to frame.</p>
          </article>
        </div>
        <p className="cue-note">
          These four cards are the model’s motivation, not a classification of the photo.
          The measurements are on{' '}
          <Link to={sectionPath(ROUTES.reliability, 'scoring')}>landmark reliability</Link>
          {' '}and in the wind replay.
        </p>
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
              BFM order 5 holds up under a 20° yaw and loses matches when the camera changes
              height. HOG at that yaw returns a pose on 1 of 450 trials. The axis charts
              carry the rest of the grid.
            </p>
          </Link>
          <Link className="question-card" to={ROUTES.wind}>
            <StillFigure still={STILLS.windTripod} />
            <p className="kicker">Wind experiments</p>
            <h3>Can screening recover a trajectory after wind-like offsets?</h3>
            <p>
              On the primary synthetic route, filtering recovers the path when the pose
              prior is exact. A half-degree error in that prior stops the filtered run
              before the first pose step.
            </p>
          </Link>
          <Link className="question-card" to={ROUTES.trajectories}>
            <StillFigure still={STILLS.trajectory} />
            <p className="kicker">Trajectories &amp; 3D</p>
            <h3>How do RGB-D, IMU, and SfM compare on one walk?</h3>
            <p>
              One handheld recording, three estimates in one world frame, aligned at frame
              2. The comparison is overlap, not an absolute trajectory error.
            </p>
          </Link>
        </div>
      </section>

      <section className="overview-pipeline" aria-labelledby="pipeline-heading">
        <div className="section-intro">
          <p className="kicker">Method</p>
          <h2 id="pipeline-heading">Three branches, one trajectory</h2>
          <p>
            Two neighboring RGB frames, their depth, and the IMU samples between them
            produce a relative rotation and translation. Those steps chain into a
            trajectory. Select a step to open it.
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
