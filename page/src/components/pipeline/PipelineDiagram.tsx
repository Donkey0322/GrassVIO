import { PIPELINE_NODES, type PipelineNode } from '../../lib/pipeline.ts'
import { PipelineNodeLink } from './PipelineNodeLink.tsx'

type PlacedNode = {
  node: PipelineNode
  row: number
  column: number
  span: number
}

function place(node: PipelineNode, row: number, column: number, span = 1): PlacedNode {
  return { node, row, column, span }
}

const nodes = PIPELINE_NODES
const detailedLayout = {
  recording: place(nodes.recording, 1, 2, 2),
  rgb: place(nodes.rgb, 2, 2),
  depth: place(nodes.depth, 2, 3),
  imu: place(nodes.imu, 2, 4),
  matchingSfm: place({ ...nodes.matchingSfm, label: 'Multi-view matching', formula: 'Lowe’s ratio test' }, 3, 1),
  matchingVisual: place({ ...nodes.matchingVisual, label: 'Two-frame matching', formula: 'Lowe’s ratio test' }, 3, 2),
  mapping: place({ ...nodes.mapping, label: 'Depth mapping' }, 3, 3),
  imuIntegration: place(nodes.imuIntegration, 3, 4),
  sfm: place(nodes.sfm, 4, 1),
  reliability: place(nodes.reliability, 4, 2),
  sampling: place({ ...nodes.sampling, label: 'Depth sampling' }, 4, 3),
  imuTransform: place({ ...nodes.imuTransform, label: 'IMU motion transform' }, 4, 4),
  backprojection: place(nodes.backprojection, 5, 2, 2),
  pnp: place(nodes.pnp, 6, 2, 2),
  poseChaining: place({ ...nodes.poseChaining, label: 'Visual motion transform' }, 7, 2, 2),
  fusion: place(nodes.fusion, 8, 2, 2),
  trajectory: place(nodes.trajectory, 9, 2, 2),
}

type Connection = readonly [PlacedNode, PlacedNode]

const detailedConnections: readonly Connection[] = [
  [detailedLayout.recording, detailedLayout.rgb],
  [detailedLayout.recording, detailedLayout.depth],
  [detailedLayout.recording, detailedLayout.imu],
  [detailedLayout.rgb, detailedLayout.matchingSfm],
  [detailedLayout.rgb, detailedLayout.matchingVisual],
  [detailedLayout.depth, detailedLayout.mapping],
  [detailedLayout.imu, detailedLayout.imuIntegration],
  [detailedLayout.matchingSfm, detailedLayout.sfm],
  [detailedLayout.matchingVisual, detailedLayout.reliability],
  [detailedLayout.matchingVisual, detailedLayout.sampling],
  [detailedLayout.mapping, detailedLayout.sampling],
  [detailedLayout.imuIntegration, detailedLayout.imuTransform],
  [detailedLayout.reliability, detailedLayout.backprojection],
  [detailedLayout.sampling, detailedLayout.backprojection],
  [detailedLayout.backprojection, detailedLayout.pnp],
  [detailedLayout.pnp, detailedLayout.poseChaining],
  [detailedLayout.sfm, detailedLayout.fusion],
  [detailedLayout.poseChaining, detailedLayout.fusion],
  [detailedLayout.imuTransform, detailedLayout.fusion],
  [detailedLayout.fusion, detailedLayout.trajectory],
]

const overviewLayout = {
  recording: detailedLayout.recording,
  sfm: place(nodes.sfm, 2, 1),
  poseChaining: place({ ...nodes.poseChaining, label: 'RGB-D visual odometry', formula: undefined }, 2, 2, 2),
  imuIntegration: place({ ...nodes.imuIntegration, label: 'IMU integration', formula: undefined }, 2, 4),
  fusion: place(nodes.fusion, 3, 2, 2),
  trajectory: place(nodes.trajectory, 4, 2, 2),
}

const overviewConnections: readonly Connection[] = [
  [overviewLayout.recording, overviewLayout.sfm],
  [overviewLayout.recording, overviewLayout.poseChaining],
  [overviewLayout.recording, overviewLayout.imuIntegration],
  [overviewLayout.sfm, overviewLayout.fusion],
  [overviewLayout.poseChaining, overviewLayout.fusion],
  [overviewLayout.imuIntegration, overviewLayout.fusion],
  [overviewLayout.fusion, overviewLayout.trajectory],
]

const cell = 100
const nodeInset = 16

function connectionPath(source: PlacedNode, destination: PlacedNode): string {
  const fromX = (source.column - 1 + source.span / 2) * cell
  const toX = (destination.column - 1 + destination.span / 2) * cell
  const fromY = source.row * cell - nodeInset
  const toY = (destination.row - 1) * cell + nodeInset
  const jointY = toY - nodeInset
  return `M ${fromX} ${fromY} V ${jointY} H ${toX} V ${toY}`
}

export function PipelineDiagram({ compact = false }: { compact?: boolean }) {
  const layout = compact ? overviewLayout : detailedLayout
  const connections = compact ? overviewConnections : detailedConnections
  const placements = Object.values(layout)
  const rows = layout.trajectory.row
  const inputs = new Set(connections.map(([, target]) => target))

  return (
    <nav className={compact ? 'pipeline is-compact' : 'pipeline'} aria-label="GrassVIO processing pipeline">
      <div className="pipeline-graph" style={{ gridTemplateRows: `repeat(${rows}, var(--pipeline-row))` }}>
        <svg
          className="pipeline-connections"
          viewBox={`0 0 ${4 * cell} ${rows * cell}`}
          preserveAspectRatio="none"
          aria-hidden="true"
          focusable="false"
        >
          {connections.map(([from, to]) => (
            <path
              key={`${from.node.id}-${to.node.id}`}
              className={`lane-${to.node.lane}`}
              d={connectionPath(from, to)}
              vectorEffect="non-scaling-stroke"
            />
          ))}
        </svg>

        {placements.map((placement) => (
          <PipelineNodeLink
            key={placement.node.id}
            node={placement.node}
            hasInput={inputs.has(placement)}
            style={{
              gridRow: placement.row,
              gridColumn: `${placement.column} / span ${placement.span}`,
              marginBlock: `calc(var(--pipeline-row) * ${nodeInset / cell})`,
            }}
          />
        ))}
      </div>
    </nav>
  )
}
