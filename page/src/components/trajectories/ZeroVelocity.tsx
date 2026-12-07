import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { publicUrl } from '../../lib/paths.ts'
import { usePublicJson } from '../../lib/usePublicJson.ts'

type Series = {
  id: string
  label: string
  count: number
  pathLengthM: number
  endpointDistanceM: number
  heightRangeM: [number, number]
  x: number[]
  y: number[]
  z: number[]
}

type ZeroFile = {
  recording: string
  anchorFrame: number
  frames: number[]
  durationS: number
  shared: string
  series: Series[]
}

const STYLE: Record<string, { stroke: string; dash: string }> = {
  imu_initial_v0: { stroke: '#b45c32', dash: '0' },
  imu_fitted_to_sift_rgbd: { stroke: '#4f7a46', dash: '7 4' },
  sift_rgbd: { stroke: '#1f2c21', dash: '2 3' },
}

const STEP = 6
const FLOOR_M = 0.01

export function ZeroVelocity() {
  const file = usePublicJson<ZeroFile>('data/imu-zero-velocity-20261119.json')
  if (file.error) return <p className="source-note">{file.error}</p>
  if (!file.data) return <p className="source-note">Loading the three paths…</p>
  const data = file.data

  const last = data.frames.length - 1
  const picks = data.frames.map((_, index) => index).filter((index) => index % STEP === 0 || index === last)
  const chart = picks.map((index) => {
    const point: Record<string, number> = { frame: data.frames[index] }
    for (const series of data.series) {
      const distance = Math.hypot(
        series.x[index] - series.x[0],
        series.y[index] - series.y[0],
        series.z[index] - series.z[0],
      )
      point[series.id] = Math.max(FLOOR_M, distance)
    }
    return point
  })

  return (
    <div className="zero-velocity">
      <figure className="chart-card">
        <figcaption>
          Distance from the frame-{data.anchorFrame} anchor, {data.recording}, meters on a log scale
        </figcaption>
        <div className="chart-frame">
          <ResponsiveContainer width="100%" height={280}>
            <LineChart data={chart} margin={{ top: 8, right: 12, left: 0, bottom: 16 }}>
              <CartesianGrid stroke="#e4dccb" />
              <XAxis
                type="number"
                dataKey="frame"
                domain={[data.frames[0], data.frames[last]]}
                ticks={[200, 400, 600, 800]}
                tick={{ fill: '#4a453c', fontSize: 12 }}
                label={{ value: 'RGB frame', position: 'insideBottom', offset: -8 }}
              />
              <YAxis
                scale="log"
                domain={[FLOOR_M, 100]}
                ticks={[0.01, 0.1, 1, 10, 100]}
                allowDataOverflow
                width={48}
                tick={{ fill: '#4a453c', fontSize: 12 }}
                tickFormatter={(value) => String(value)}
              />
              <Tooltip
                labelFormatter={(value) => `f${String(value)}`}
                formatter={(value, name) => [`${Number(value).toFixed(3)} m`, name]}
              />
              <Legend verticalAlign="top" />
              {data.series.map((series) => (
                <Line
                  key={series.id}
                  dataKey={series.id}
                  name={series.label}
                  legendType="plainline"
                  stroke={STYLE[series.id]?.stroke ?? '#1f2c21'}
                  strokeDasharray={STYLE[series.id]?.dash}
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </figure>
      <div className="table-scroll">
        <table className="data-table">
          <caption>Three paths over the same {data.frames.length} timestamps</caption>
          <thead>
            <tr>
              <th scope="col">Path</th>
              <th scope="col">Poses</th>
              <th scope="col">Path length (m)</th>
              <th scope="col">End to start (m)</th>
              <th scope="col">Height range (m)</th>
            </tr>
          </thead>
          <tbody>
            {data.series.map((series) => (
              <tr key={series.id}>
                <th scope="row">{series.label}</th>
                <td>{series.count}</td>
                <td>{series.pathLengthM.toFixed(2)}</td>
                <td>{series.endpointDistanceM.toFixed(2)}</td>
                <td>
                  {series.heightRangeM[0].toFixed(2).replace('-', '−')} to {series.heightRangeM[1].toFixed(2)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="source-note">
        {data.shared} The span is {data.durationS.toFixed(1)} s. The walk is a loop, so a correct path ends near
        its start. The chart draws every {STEP}th frame. Distances under {FLOOR_M} m are drawn at {FLOOR_M} m.{' '}
        <a href={publicUrl('data/imu-zero-velocity-20261119.json')}>Download the three paths (JSON)</a>.
      </p>
    </div>
  )
}
