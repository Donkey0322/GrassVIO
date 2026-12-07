import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  XAxis,
  YAxis,
} from 'recharts'
import { publicUrl } from '../../lib/paths.ts'
import { usePublicJson } from '../../lib/usePublicJson.ts'

type BalancedMethod = {
  id: string
  label: string
  note: string
  conditions: number
  paths: number
  completePaths: number
  meanPositionRmseMm: number
}

type EvidenceFile = {
  balancedWind: {
    runId: string
    recordings: string[]
    patterns: string[]
    priorsDeg: number[]
    conditions: number
    frames: number
    retain: number
    randomSeeds: number[]
    metric: string
    methods: BalancedMethod[]
    byPattern: Array<{ pattern: string; conditions: number; meanPositionRmseMm: Record<string, number> }>
    priorIndependent: string[]
    selection: Record<string, { policyId: string; trainedOn: string[]; qualification: string; reason: string }>
  }
  developmentCases: {
    runId: string
    cases: number
    sequences: number
    biasesDeg: number[]
    recordings: string[]
    motions: string[]
    winds: string[]
    framesPerPath: number
    retention: number
    outcomes: { improved: number; unchanged: number; degraded: number; incomplete: number }
    medianPositionDeltaMm: number
    metric: string
  }
  retentionSweep: {
    runId: string
    cases: number
    improved: number
    unchanged: number
    degraded: number
    levels: Array<{
      retention: number
      cases: number
      improved: number
      unchanged: number
      degraded: number
      medianPositionDeltaMm: number
    }>
  }
}

const METHOD_FILL: Record<string, string> = {
  A: '#4f7a46',
  B: '#5e7f93',
  unfiltered: '#b45c32',
  random: '#1f2c21',
}

const OUTCOME_FILL = { improved: '#4f7a46', unchanged: '#c4a05a', degraded: '#b45c32' } as const

function still(): boolean {
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches
}

function useEvidence() {
  return usePublicJson<EvidenceFile>('data/discussion-evidence.json')
}

function Pending({ error, what }: { error: string | null; what: string }) {
  return <p className="source-note">{error ?? `Loading ${what}…`}</p>
}

export function BalancedWind() {
  const file = useEvidence()
  if (!file.data) return <Pending error={file.error} what="the balanced-wind comparison" />
  const data = file.data.balancedWind
  const points = data.methods.map((method) => ({ ...method, value: method.meanPositionRmseMm }))
  const top = Math.ceil(Math.max(...points.map((point) => point.value)) / 10) * 10 + 10
  return (
    <div className="evidence">
      <figure className="chart-card">
        <figcaption>
          Mean full-path position RMSE over {data.conditions} conditions, in millimeters
        </figcaption>
        <div className="chart-frame">
          <ResponsiveContainer width="100%" height={280}>
            <ScatterChart margin={{ top: 24, right: 16, left: 0, bottom: 4 }}>
              <CartesianGrid stroke="#e4dccb" />
              <XAxis
                type="category"
                dataKey="label"
                allowDuplicatedCategory={false}
                tick={{ fill: '#4a453c', fontSize: 12 }}
                interval={0}
              />
              <YAxis
                type="number"
                dataKey="value"
                domain={[0, top]}
                width={44}
                tick={{ fill: '#4a453c', fontSize: 12 }}
                label={{ value: 'mm', angle: -90, position: 'insideLeft' }}
              />
              <Scatter data={points} isAnimationActive={!still()}>
                {points.map((point) => (
                  <Cell key={point.id} fill={METHOD_FILL[point.id] ?? '#1f2c21'} />
                ))}
                <LabelList
                  dataKey="value"
                  position="top"
                  formatter={(value) => Number(value).toFixed(2)}
                  style={{ fill: '#1b1814', fontSize: 12, fontWeight: 650 }}
                />
              </Scatter>
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      </figure>
      <div className="table-scroll">
        <table className="data-table">
          <caption>Mean position RMSE by method</caption>
          <thead>
            <tr>
              <th scope="col">Method</th>
              <th scope="col">Mean RMSE (mm)</th>
              <th scope="col">Conditions</th>
              <th scope="col">Paths</th>
              <th scope="col">Complete</th>
            </tr>
          </thead>
          <tbody>
            {data.methods.map((method) => (
              <tr key={method.id}>
                <th scope="row">{method.label}</th>
                <td>{method.meanPositionRmseMm.toFixed(2)}</td>
                <td>{method.conditions}</td>
                <td>{method.paths}</td>
                <td>
                  {method.completePaths}/{method.paths}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="source-note">
        {data.metric} The {data.conditions} conditions are {data.recordings.length} recordings ×{' '}
        {data.patterns.length} wind patterns × {data.priorsDeg.length} priors ({data.priorsDeg.join('° and ')}°),{' '}
        {data.frames} frames each.
      </p>
      <details className="reader-details">
        <summary>The same means, split by wind pattern</summary>
        <div className="table-scroll">
          <table className="data-table">
            <caption>Mean position RMSE by wind pattern, mm</caption>
            <thead>
              <tr>
                <th scope="col">Wind pattern</th>
                {data.methods.map((method) => (
                  <th key={method.id} scope="col">
                    {method.label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.byPattern.map((row) => (
                <tr key={row.pattern}>
                  <th scope="row">{row.pattern}</th>
                  {data.methods.map((method) => (
                    <td key={method.id}>{row.meanPositionRmseMm[method.id]?.toFixed(2) ?? '—'}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="source-note">Each row is {data.byPattern[0]?.conditions ?? 4} conditions.</p>
        <ul className="check-list">
          {data.methods.map((method) => (
            <li key={method.id}>
              <strong>{method.label}</strong>: {method.note}
            </li>
          ))}
        </ul>
      </details>
    </div>
  )
}

export function DevelopmentOutcomes() {
  const file = useEvidence()
  if (!file.data) return <Pending error={file.error} what="the development outcomes" />
  const data = file.data.developmentCases
  const bars = [
    { id: 'improved', label: 'Improved', count: data.outcomes.improved },
    { id: 'unchanged', label: 'Similar', count: data.outcomes.unchanged },
    { id: 'degraded', label: 'Degraded', count: data.outcomes.degraded },
  ] as const
  return (
    <div className="evidence">
      <figure className="chart-card">
        <figcaption>
          Outcome of filtering, cases out of {data.cases}
        </figcaption>
        <div className="chart-frame">
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={[...bars]} margin={{ top: 24, right: 16, left: 0, bottom: 4 }}>
              <CartesianGrid stroke="#e4dccb" vertical={false} />
              <XAxis dataKey="label" tick={{ fill: '#4a453c', fontSize: 12 }} interval={0} />
              <YAxis
                domain={[0, Math.ceil(data.cases / 2 / 10) * 10 + 10]}
                allowDecimals={false}
                width={44}
                tick={{ fill: '#4a453c', fontSize: 12 }}
                label={{ value: 'cases', angle: -90, position: 'insideLeft' }}
              />
              <Bar dataKey="count" isAnimationActive={!still()}>
                {bars.map((bar) => (
                  <Cell key={bar.id} fill={OUTCOME_FILL[bar.id]} />
                ))}
                <LabelList
                  dataKey="count"
                  position="top"
                  formatter={(value) => String(value)}
                  style={{ fill: '#1b1814', fontSize: 12, fontWeight: 650 }}
                />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </figure>
      <p className="source-note">
        {data.metric} The {data.cases} cases are {data.sequences} simulated paths ({data.recordings.length}{' '}
        recordings × {data.motions.length} motions × {data.winds.length} wind settings) × {data.biasesDeg.length}{' '}
        prior biases ({data.biasesDeg.join('°, ')}°), {data.framesPerPath} frames each. The unfiltered path does
        not use the prior, so each path’s unfiltered result is reused beside its four biases.{' '}
        <a href={publicUrl('data/discussion-evidence.json')}>Download the counts (JSON)</a>.
      </p>
    </div>
  )
}

export function RetentionSweep() {
  const file = useEvidence()
  if (!file.data) return <Pending error={file.error} what="the retention sweep" />
  const data = file.data.retentionSweep
  return (
    <>
      <div className="table-scroll">
        <table className="data-table">
          <caption>Outcomes at {data.levels.length} retention levels</caption>
          <thead>
            <tr>
              <th scope="col">Retention</th>
              <th scope="col">Improved</th>
              <th scope="col">Similar</th>
              <th scope="col">Degraded</th>
              <th scope="col">Median position change (mm)</th>
            </tr>
          </thead>
          <tbody>
            {data.levels.map((level) => (
              <tr key={level.retention}>
                <th scope="row">{level.retention.toFixed(2)}</th>
                <td>
                  {level.improved}/{level.cases}
                </td>
                <td>
                  {level.unchanged}/{level.cases}
                </td>
                <td>
                  {level.degraded}/{level.cases}
                </td>
                <td>{level.medianPositionDeltaMm.toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="source-note">
        {data.cases} cases: {data.levels.length} retention levels × {data.levels[0]?.cases ?? 180} development
        cases. Totals: {data.improved} improved, {data.unchanged} similar, {data.degraded} degraded. Retention 1.00
        keeps every match, so its {data.levels.at(-1)?.unchanged ?? 180} cases are similar by construction. Median
        position change is filtered minus unfiltered; positive is worse.
      </p>
    </>
  )
}
