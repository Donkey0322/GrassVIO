import { Link } from 'react-router-dom'
import type { CSSProperties } from 'react'
import type { PipelineNode } from '../../lib/pipeline.ts'

type PipelineNodeLinkProps = {
  node: PipelineNode
  style: CSSProperties
  hasInput: boolean
}

export function PipelineNodeLink({ node, style, hasInput }: PipelineNodeLinkProps) {
  return (
    <Link
      className={`pipeline-node lane-${node.lane}${hasInput ? ' has-input' : ''}`}
      data-node={node.id}
      style={style}
      to={node.to}
    >
      <span className="pipeline-node-label">{node.label}</span>
      {node.formula ? <span className="pipeline-node-formula">{node.formula}</span> : null}
    </Link>
  )
}
