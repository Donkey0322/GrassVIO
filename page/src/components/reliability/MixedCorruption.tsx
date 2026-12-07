import { useState } from 'react'
import { publicUrl } from '../../lib/paths.ts'
import { usePublicJson } from '../../lib/usePublicJson.ts'

type Row = {
  recording: string
  condition: string
  priorDeg: number
  method: string
  complete: boolean
  reachedFrames: number
  scheduledFrames: number
  firstFailedTargetFrame: number | null
  positionRmseMm: number | null
}

type MixedFile = {
  runId: string
  recordings: string[]
  trainingRecordings: string[]
  frames: number
  methods: Array<{ id: string; label: string; note: string }>
  mixed: {
    coherentFraction: number
    localFraction: number
    scatteredFraction: number
    patchMaxPx: number
    scatteredPx: [number, number]
    seed: number
    activeCounts: Record<string, { eligible: number; active: Record<string, number> }>
  }
  metric: string
  priorNote: string
  rows: Row[]
}

const CONDITIONS = [
  ['clean', 'Clean'],
  ['mixed', 'Mixed corruption'],
] as const

function percent(value: number): string {
  return `${(value * 100).toFixed(0)}%`
}

export function MixedCorruption() {
  const file = usePublicJson<MixedFile>('data/mixed-corruption.json')
  const [prior, setPrior] = useState(0)

  if (file.error) return <p className="source-note">{file.error}</p>
  if (!file.data) return <p className="source-note">Loading the mixed-corruption runs…</p>

  const data = file.data
  const priors = [...new Set(data.rows.map((row) => row.priorDeg))].sort((a, b) => a - b)
  const find = (recording: string, condition: string, method: string) =>
    data.rows.find(
      (row) =>
        row.recording === recording && row.condition === condition && row.method === method && row.priorDeg === prior,
    )
  const mixed = data.mixed

  return (
    <div className="mixed-corruption">
      <ul className="check-list">
        <li>
          <strong>Mixed corruption</strong> moves three groups of matches in every frame pair: one patch of{' '}
          {percent(mixed.coherentFraction)} shifted as a block by up to {mixed.patchMaxPx} px, a second patch of{' '}
          {percent(mixed.localFraction)} sheared by up to {mixed.patchMaxPx} px, and {percent(mixed.scatteredFraction)}{' '}
          picked at random, each shifted {mixed.scatteredPx[0]}–{mixed.scatteredPx[1]} px in its own direction. Seed{' '}
          {mixed.seed}.
        </li>
        {data.methods.map((method) => (
          <li key={method.id}>
            <strong>{method.label}</strong>: {method.note}
          </li>
        ))}
      </ul>
      <div
        className="axis-switch"
        role="group"
        aria-label="Prior rotation error"
        onKeyDown={(event) => {
          if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return
          event.preventDefault()
          const index = priors.indexOf(prior)
          const next = priors[Math.min(priors.length - 1, Math.max(0, index + (event.key === 'ArrowRight' ? 1 : -1)))]
          if (next != null) setPrior(next)
        }}
      >
        {priors.map((value) => (
          <button key={value} type="button" aria-pressed={value === prior} onClick={() => setPrior(value)}>
            {value}° prior
          </button>
        ))}
      </div>
      <div className="table-scroll">
        <table className="data-table outcome-table" aria-live="polite">
          <caption>
            Position RMSE, {data.frames} frames, {prior}° prior
          </caption>
          <thead>
            <tr>
              <th scope="col">Recording</th>
              <th scope="col">Condition</th>
              {data.methods.map((method) => (
                <th key={method.id} scope="col">
                  {method.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.recordings.flatMap((recording) =>
              CONDITIONS.map(([condition, label]) => (
                <tr key={`${recording}-${condition}`}>
                  <th scope="row">{recording}</th>
                  <td>{label}</td>
                  {data.methods.map((method) => {
                    const row = find(recording, condition, method.id)
                    if (!row) return <td key={method.id}>—</td>
                    return row.complete && row.positionRmseMm != null ? (
                      <td key={method.id} data-status="complete">
                        <strong>{row.positionRmseMm.toFixed(2)} mm</strong>
                        <span>
                          {row.reachedFrames}/{row.scheduledFrames} frames
                        </span>
                      </td>
                    ) : (
                      <td key={method.id} data-status="stopped">
                        <strong>Stopped early</strong>
                        <span>
                          {row.reachedFrames}/{row.scheduledFrames} frames
                          {row.firstFailedTargetFrame == null ? '' : `, failed at frame ${row.firstFailedTargetFrame}`}
                        </span>
                      </td>
                    )
                  })}
                </tr>
              )),
            )}
          </tbody>
        </table>
      </div>
      <p className="source-note">
        {data.metric} {data.priorNote} The two recordings were not used to choose the score; that used{' '}
        {data.trainingRecordings.join(', ')}. Shifted matches per recording:{' '}
        {data.recordings
          .map((recording) => {
            const counts = data.mixed.activeCounts[recording]
            if (!counts) return recording
            const active = Object.values(counts.active).reduce((sum, value) => sum + value, 0)
            return `${recording} ${active.toLocaleString('en-US')} of ${counts.eligible.toLocaleString('en-US')}`
          })
          .join('; ')}
        . <a href={publicUrl('data/mixed-corruption.json')}>Download these runs (JSON)</a>.
      </p>
    </div>
  )
}
