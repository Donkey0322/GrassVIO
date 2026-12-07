import {
  CartesianGrid,
  ErrorBar,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { METHODS, METHOD_STYLE, type MethodName } from '../../lib/methods.ts'
import { publicUrl } from '../../lib/paths.ts'
import { usePublicJson } from '../../lib/usePublicJson.ts'

type RecordingRow = {
  recording: string
  gyroDegPerS: number
  precision: Record<MethodName, number>
  low: Record<MethodName, number>
  high: Record<MethodName, number>
}

type RecordingFile = {
  recordings: number
  framesPerRecording: number
  motion: string
  metric: string
  interval: string
  order: string
  rows: RecordingRow[]
}

export function RecordingPrecision() {
  const file = usePublicJson<RecordingFile>('data/descriptor-by-recording.json')
  if (file.error) return <p className="source-note">{file.error}</p>
  if (!file.data) return <p className="source-note">Loading the per-recording table…</p>
  const data = file.data
  const chart = data.rows.map((row) => {
    const point: Record<string, string | number | [number, number]> = { recording: row.recording }
    for (const method of METHODS) {
      point[method] = row.precision[method] * 100
      point[`${method}Interval`] = [
        (row.precision[method] - row.low[method]) * 100,
        (row.high[method] - row.precision[method]) * 100,
      ]
    }
    return point
  })
  const spread = (method: MethodName) => {
    const values = data.rows.map((row) => row.precision[method] * 100)
    return `${Math.min(...values).toFixed(1)}–${Math.max(...values).toFixed(1)}%`
  }

  const leads = (method: MethodName) =>
    data.rows.filter((row) => METHODS.every((other) => row.precision[method] >= row.precision[other])).length

  return (
    <div className="recording-precision">
      <figure className="chart-card">
        <figcaption>
          Raw match precision by recording, {data.recordings} recordings × {data.framesPerRecording} frames
        </figcaption>
        <div className="table-scroll">
          <div className="chart-frame is-long">
            <ResponsiveContainer width="100%" height={340}>
              <LineChart data={chart} margin={{ top: 8, right: 12, left: 0, bottom: 44 }}>
                <CartesianGrid stroke="#e4dccb" />
                <XAxis
                  dataKey="recording"
                  interval={0}
                  angle={-55}
                  textAnchor="end"
                  tick={{ fill: '#4a453c', fontSize: 11 }}
                />
                <YAxis unit="%" domain={[0, 100]} width={48} tick={{ fill: '#4a453c', fontSize: 12 }} />
                <Tooltip
                  formatter={(value, name) => [
                    `${Number(value).toFixed(1)}%`,
                    METHOD_STYLE[String(name) as MethodName]?.label ?? name,
                  ]}
                />
                <Legend verticalAlign="top" align="left" formatter={(value) => METHOD_STYLE[value as MethodName]?.label ?? value} />
                {METHODS.map((method) => (
                  <Line
                    key={method}
                    type="linear"
                    dataKey={method}
                    name={method}
                    stroke={METHOD_STYLE[method].stroke}
                    strokeDasharray={METHOD_STYLE[method].dash}
                    strokeWidth={1.75}
                    isAnimationActive={false}
                    dot={{ r: 3, strokeWidth: 1.5, fill: '#fff' }}
                  >
                    <ErrorBar dataKey={`${method}Interval`} width={3} strokeWidth={1} stroke={METHOD_STYLE[method].stroke} />
                  </Line>
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </figure>
      <p className="source-note">
        {data.metric} Every recording gets {data.motion}. {data.order} {data.interval} A line joins one method
        across recordings; the horizontal axis is an order, not a scale. Names are the time part of each
        recording id.
      </p>
      <ul className="check-list">
        {METHODS.map((method) => (
          <li key={method}>
            {METHOD_STYLE[method].label}: {spread(method)} across the {data.recordings} recordings, highest on{' '}
            {leads(method)} of {data.rows.length}.
          </li>
        ))}
      </ul>
      <details className="reader-details">
        <summary>Numbers behind the chart</summary>
        <div className="table-scroll">
          <table className="data-table">
            <caption>Raw match precision with the resampled interval, percent.</caption>
            <thead>
              <tr>
                <th scope="col">Recording</th>
                <th scope="col">Median gyro (°/s)</th>
                {METHODS.map((method) => (
                  <th key={method} scope="col">
                    {METHOD_STYLE[method].label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.rows.map((row) => (
                <tr key={row.recording}>
                  <th scope="row">{row.recording}</th>
                  <td>{row.gyroDegPerS.toFixed(2)}</td>
                  {METHODS.map((method) => (
                    <td key={method}>
                      {(row.precision[method] * 100).toFixed(1)} ({(row.low[method] * 100).toFixed(1)}–
                      {(row.high[method] * 100).toFixed(1)})
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>
          <a href={publicUrl('data/descriptor-by-recording.json')}>Download this table (JSON)</a>
        </p>
      </details>
    </div>
  )
}
