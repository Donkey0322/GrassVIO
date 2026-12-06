import { Link } from 'react-router-dom'
import type { PipelineNode } from '../../lib/pipeline.ts'

type PipelineNodeLinkProps = {
  node: PipelineNode
  pair?: boolean
}

export function PipelineNodeLink({ node, pair }: PipelineNodeLinkProps) {
  return (
    <Link
      className={pair ? `pipeline-node lane-${node.lane} is-pair` : `pipeline-node lane-${node.lane}`}
      to={node.to}
    >
      <span className="pipeline-node-label">{node.label}</span>
      {node.formula ? <span className="pipeline-node-formula">{node.formula}</span> : null}
    </Link>
  )
}
