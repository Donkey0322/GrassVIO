import { Link } from 'react-router-dom'
import { PipelineDiagram } from '../components/pipeline/PipelineDiagram.tsx'
import { PIPELINE_PDF } from '../lib/media.ts'
import { PIPELINE_NODES } from '../lib/pipeline.ts'
import { ROUTES, sectionPath } from '../lib/paths.ts'

export function PipelinePage() {
  return (
    <main id="main" className="page pipeline-page" tabIndex={-1}>
      <header className="page-hero">
        <p className="kicker">Interactive pipeline</p>
        <h1>From a RealSense recording to a camera trajectory</h1>
        <p className="lede">
          Follow the arrows from Recording through RGB, depth, and IMU to the camera
          trajectory. Select any node to jump to the corresponding method or result.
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
            mapping and sampling, backprojection, and PnP + RANSAC. The depth and
            backprojection nodes group the per-frame steps shown in the original figure.{' '}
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
      <section className="section">
        <h2>Where each node opens</h2>
        <ul className="node-index">
          {Object.values(PIPELINE_NODES).map((node) => (
            <li key={node.id}>
              <Link to={node.to}>{node.label}</Link>
              {node.formula ? <span> · {node.formula}</span> : null}
            </li>
          ))}
        </ul>
        <p>
          Backprojection, the residual, and the reliability score are typeset on{' '}
          <Link to={sectionPath(ROUTES.features, 'backprojection')}>Features</Link>
          {' and '}
          <Link to={sectionPath(ROUTES.reliability, 'scoring')}>Reliability</Link>.
          The six-axis numbers are on{' '}
          <Link to={sectionPath(ROUTES.features, 'six-axes')}>the descriptor charts</Link>.
        </p>
      </section>
    </main>
  )
}
