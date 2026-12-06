import { PIPELINE_NODES } from '../../lib/pipeline.ts'
import { PipelineNodeLink } from './PipelineNodeLink.tsx'

type PipelineDiagramProps = {
  compact?: boolean
}

export function PipelineDiagram({ compact }: PipelineDiagramProps) {
  return (
    <div className={compact ? 'pipeline is-compact' : 'pipeline'} role="navigation" aria-label="GrassVIO processing pipeline">
      <div className="pipeline-stage">
        <p className="pipeline-stage-label">Capture</p>
        <div className="pipeline-capture">
          <PipelineNodeLink node={PIPELINE_NODES.recording} />
          <div className="pipeline-sensors">
            <PipelineNodeLink node={PIPELINE_NODES.rgb} />
            <PipelineNodeLink node={PIPELINE_NODES.depth} />
            <PipelineNodeLink node={PIPELINE_NODES.imu} />
          </div>
        </div>
      </div>

      <div className="pipeline-lanes">
        <div className="pipeline-lane lane-sfm">
          <p className="pipeline-stage-label">Structure from Motion</p>
          <p className="pipeline-flow">RGB → matches across views → sparse structure</p>
          <PipelineNodeLink node={PIPELINE_NODES.matchingSfm} />
          <PipelineNodeLink node={PIPELINE_NODES.sfm} />
        </div>

        <div className="pipeline-lane lane-visual">
          <p className="pipeline-stage-label">RGB-D visual odometry</p>
          <p className="pipeline-flow">
            Two-frame matching → depth → 3D points → pose. Reliability sits between matching and PnP.
          </p>
          <div className="pipeline-pair">
            <PipelineNodeLink key="match-a" node={PIPELINE_NODES.matchingVisual} pair />
            <PipelineNodeLink key="match-b" node={PIPELINE_NODES.matchingVisual} pair />
          </div>
          <div className="pipeline-pair">
            <PipelineNodeLink key="map-a" node={PIPELINE_NODES.mapping} pair />
            <PipelineNodeLink key="map-b" node={PIPELINE_NODES.mapping} pair />
          </div>
          <div className="pipeline-pair">
            <PipelineNodeLink key="sample-a" node={PIPELINE_NODES.sampling} pair />
            <PipelineNodeLink key="sample-b" node={PIPELINE_NODES.sampling} pair />
          </div>
          <PipelineNodeLink node={PIPELINE_NODES.reliability} />
          <div className="pipeline-pair">
            <PipelineNodeLink key="back-a" node={PIPELINE_NODES.backprojection} pair />
            <PipelineNodeLink key="back-b" node={PIPELINE_NODES.backprojection} pair />
          </div>
          <PipelineNodeLink node={PIPELINE_NODES.pnp} />
          <PipelineNodeLink node={PIPELINE_NODES.poseChaining} />
        </div>

        <div className="pipeline-lane lane-imu">
          <p className="pipeline-stage-label">IMU</p>
          <p className="pipeline-flow">Gyro and accel between RGB frames → integrated motion</p>
          <PipelineNodeLink node={PIPELINE_NODES.imuIntegration} />
          <PipelineNodeLink node={PIPELINE_NODES.imuTransform} />
        </div>
      </div>

      <div className="pipeline-stage">
        <p className="pipeline-stage-label">Fuse and report</p>
        <div className="pipeline-merge">
          <PipelineNodeLink node={PIPELINE_NODES.fusion} />
          <PipelineNodeLink node={PIPELINE_NODES.trajectory} />
        </div>
      </div>
    </div>
  )
}
