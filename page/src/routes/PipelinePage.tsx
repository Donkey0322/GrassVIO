import { Link } from 'react-router-dom'
import { PipelineDiagram } from '../components/pipeline/PipelineDiagram.tsx'
import { PIPELINE_PDF } from '../lib/media.ts'
import { ROUTES, sectionPath } from '../lib/paths.ts'

export function PipelinePage() {
  return (
    <main id="main" className="page pipeline-page">
      <header className="page-hero">
        <p className="kicker">Interactive pipeline</p>
        <h1>From a RealSense recording to a camera trajectory</h1>
        <p className="lede">
          The diagram keeps the three branches and downward direction of Jinming Xu’s
          original figure. On a phone, read one lane at a time. Every node is a real
          in-page link: matching, depth, IMU, SfM, fusion, and the added reliability
          step between matching and PnP.
        </p>
      </header>

      <PipelineDiagram />

      <section className="section">
        <h2>How to read the branches</h2>
        <ul className="branch-legend">
          <li>
            <strong>Structure from Motion.</strong> Multi-view RGB matches build sparse
            structure, then a physical motion transform in the shared world frame.{' '}
            <Link to={sectionPath(ROUTES.trajectories, 'sfm')}>SfM section</Link>
          </li>
          <li>
            <strong>RGB-D visual odometry.</strong> Two-frame descriptor matching, depth
            mapping and sampling, backprojection, and PnP + RANSAC. Reliability scoring
            sits on this lane.{' '}
            <Link to={sectionPath(ROUTES.features, 'matching')}>Matching</Link>
            {' · '}
            <Link to={sectionPath(ROUTES.reliability, 'scoring')}>Reliability</Link>
          </li>
          <li>
            <strong>IMU.</strong> Gyro and accelerometer samples between RGB timestamps
            integrate to a relative rotation and translation.{' '}
            <Link to={sectionPath(ROUTES.trajectories, 'imu-integration')}>Integration</Link>
          </li>
        </ul>
        <p>
          Original figure:{' '}
          <a href={PIPELINE_PDF}>GrassVIO_pipeline.pdf</a>
          . Source in the repo: <code>references/docs/GrassVIO_pipeline.pdf</code>.
        </p>
      </section>
    </main>
  )
}
