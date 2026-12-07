import { useState } from 'react'
import { publicUrl } from '../../lib/paths.ts'
import { usePublicJson } from '../../lib/usePublicJson.ts'

type Row = {
  recording: string
  condition: string
  method: string
  complete: boolean
  reachedFrames: number
  viewCount: number
  positionRmseMm: number | null
  keptFraction: number
}

type ConditionsFile = {
  experimentId: string
  viewCount: number
  priorDeg: number
  priorNote: string
  metric: string
  keptFraction: string
  conditions: Array<{ id: string; label: string; pattern: string; fraction: number; offsetPx: number; seed: number }>
  methods: Array<{ id: string; label: string; note: string }>
  recordings: string[]
  rows: Row[]
}

const PATTERN: Record<string, string> = {
  clustered_coherent: 'the matches nearest one point in the frame, all shifted in the same direction',
  scattered_random: 'matches picked at random across the frame, each shifted in its own direction',
}

function Outcome({ row }: { row: Row | undefined }) {
  if (!row) return <td>—</td>
  if (row.complete && row.positionRmseMm != null) {
    return (
      <td data-status="complete">
        <strong>{row.positionRmseMm.toFixed(2)} mm</strong>
        <span>
          {row.reachedFrames}/{row.viewCount} frames
        </span>
      </td>
    )
  }
  return (
    <td data-status="stopped">
      <strong>Stopped early</strong>
      <span>
        {row.reachedFrames}/{row.viewCount} frames
        {row.reachedFrames === 1 ? ', before the first pose step' : ''}
      </span>
    </td>
  )
}

export function FilterConditions() {
  const file = usePublicJson<ConditionsFile>('data/wind-conditions.json')
  const [selector, setSelector] = useState('sobol-0218')

  if (file.error) return <p className="source-note">{file.error}</p>
  if (!file.data) return <p className="source-note">Loading the three-recording comparison…</p>

  const data = file.data
  const selectors = data.methods.filter((method) => method.id !== 'unfiltered')
  const chosen = selectors.find((method) => method.id === selector) ?? selectors[0]
  const label = (id: string) => data.methods.find((method) => method.id === id)?.label ?? id
  const find = (recording: string, condition: string, method: string) =>
    data.rows.find((row) => row.recording === recording && row.condition === condition && row.method === method)

  return (
    <div className="filter-conditions">
      <ul className="check-list">
        {data.conditions.map((condition) => (
          <li key={condition.id}>
            <strong>{condition.label}</strong>: {PATTERN[condition.pattern] ?? condition.pattern}.{' '}
            {(condition.fraction * 100).toFixed(0)}% of eligible matches, {condition.offsetPx} px, seed{' '}
            {condition.seed}.
          </li>
        ))}
      </ul>
      <div
        className="axis-switch"
        role="group"
        aria-label="Filter compared with unfiltered"
        onKeyDown={(event) => {
          if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return
          event.preventDefault()
          const index = selectors.findIndex((method) => method.id === chosen?.id)
          const next = selectors[Math.min(selectors.length - 1, Math.max(0, index + (event.key === 'ArrowRight' ? 1 : -1)))]
          if (next) setSelector(next.id)
        }}
      >
        {selectors.map((method) => (
          <button key={method.id} type="button" aria-pressed={chosen?.id === method.id} onClick={() => setSelector(method.id)}>
            {method.label}
          </button>
        ))}
      </div>
      {chosen ? <p className="source-note">{chosen.label}: {chosen.note}</p> : null}
      <div className="table-scroll">
        <table className="data-table outcome-table" aria-live="polite">
          <caption>
            Position RMSE, {data.viewCount} frames, {data.priorDeg}° prior
          </caption>
          <thead>
            <tr>
              <th scope="col" rowSpan={2}>
                Recording
              </th>
              {data.conditions.map((condition) => (
                <th key={condition.id} scope="colgroup" colSpan={2}>
                  {condition.label}
                </th>
              ))}
            </tr>
            <tr>
              {data.conditions.flatMap((condition) => [
                <th key={`${condition.id}-unfiltered`} scope="col">
                  {label('unfiltered')}
                </th>,
                <th key={`${condition.id}-selector`} scope="col">
                  {chosen?.label}
                </th>,
              ])}
            </tr>
          </thead>
          <tbody>
            {data.recordings.map((recording) => (
              <tr key={recording}>
                <th scope="row">{recording}</th>
                {data.conditions.flatMap((condition) => [
                  <Outcome key={`${condition.id}-unfiltered`} row={find(recording, condition.id, 'unfiltered')} />,
                  <Outcome key={`${condition.id}-selector`} row={find(recording, condition.id, chosen?.id ?? '')} />,
                ])}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="source-note">
        {data.metric} {data.priorNote}
      </p>
      <details className="reader-details">
        <summary>All three methods, with the share of matches each kept</summary>
        <div className="table-scroll">
          <table className="data-table">
            <caption>Every run in this comparison</caption>
            <thead>
              <tr>
                <th scope="col">Recording</th>
                <th scope="col">Condition</th>
                <th scope="col">Method</th>
                <th scope="col">Reached</th>
                <th scope="col">Kept</th>
                <th scope="col">Position RMSE (mm)</th>
              </tr>
            </thead>
            <tbody>
              {data.rows.map((row) => (
                <tr key={`${row.recording}-${row.condition}-${row.method}`}>
                  <th scope="row">{row.recording}</th>
                  <td>{data.conditions.find((condition) => condition.id === row.condition)?.label ?? row.condition}</td>
                  <td>{label(row.method)}</td>
                  <td>
                    {row.reachedFrames}/{row.viewCount}
                  </td>
                  <td>{(row.keptFraction * 100).toFixed(1)}%</td>
                  <td>{row.positionRmseMm == null ? 'Stopped early' : row.positionRmseMm.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="source-note">
          Kept: {data.keptFraction.charAt(0).toLowerCase() + data.keptFraction.slice(1)} A stopped run has no
          full-path RMSE. <a href={publicUrl('data/wind-conditions.json')}>Download this comparison (JSON)</a>.
        </p>
      </details>
    </div>
  )
}
