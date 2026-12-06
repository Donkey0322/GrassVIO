import { useState } from 'react'
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { usePublicJson } from '../../lib/usePublicJson.ts'
import { publicUrl } from '../../lib/paths.ts'

const METHODS = ['orb', 'sift', 'hog', 'bfm'] as const
type MethodName = (typeof METHODS)[number]

const METHOD_STYLE: Record<MethodName, { label: string; stroke: string; dash: string }> = {
  orb: { label: 'ORB', stroke: '#1f2c21', dash: '0' },
  sift: { label: 'SIFT', stroke: '#5e7f93', dash: '7 4' },
  hog: { label: 'HOG', stroke: '#b45c32', dash: '2 3' },
  bfm: { label: 'BFM order 5', stroke: '#4f7a46', dash: '10 4 2 4' },
}

const AXES = [
  { id: 'roll', label: 'Roll' },
  { id: 'pitch', label: 'Pitch' },
  { id: 'yaw', label: 'Yaw' },
  { id: 'x', label: 'X' },
  { id: 'y', label: 'Y' },
  { id: 'z', label: 'Z' },
] as const

type AxisId = (typeof AXES)[number]['id']

type MethodMap = Record<MethodName, number | null>
type LevelRow = {
  level: number
  precision: MethodMap
  poseSuccess: MethodMap
  poseSuccessCount: Record<MethodName, number | null>
  rotationErrorDeg: MethodMap
}
type DescriptorFile = {
  trialsPerCell: number
  bfmOrder: number
  axes: Record<AxisId, { kind: 'rotation' | 'translation'; unit: 'deg' | 'm'; levels: LevelRow[] }>
}

type ChartPoint = { level: string } & Record<MethodName, number | null>

function prefersReducedMotion(): boolean {
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches
}

function formatLevel(level: number, unit: 'deg' | 'm'): string {
  return unit === 'deg' ? `${level}°` : `${level} m`
}

function percent(value: number | null): string {
  return value == null ? '—' : `${(value * 100).toFixed(1)}%`
}

function countLabel(count: number | null, trials: number): string {
  return count == null ? '—' : `${count}/${trials}`
}

function degrees(value: number | null): string {
  return value == null ? '—' : `${value.toFixed(3)}°`
}

function points(
  levels: LevelRow[],
  unit: 'deg' | 'm',
  pick: (row: LevelRow, method: MethodName) => number | null,
  scale = 1,
): ChartPoint[] {
  return levels.map((row) => {
    const point = { level: formatLevel(row.level, unit) } as ChartPoint
    for (const method of METHODS) {
      const value = pick(row, method)
      point[method] = value == null ? null : value * scale
    }
    return point
  })
}

export function DescriptorCharts() {
  const { data, error } = usePublicJson<DescriptorFile>('data/descriptor-axes.json')
  const [axis, setAxis] = useState<AxisId>('yaw')

  if (error) return <p className="source-note">{error}</p>
  if (!data) return <p className="source-note">Loading descriptor table…</p>

  const selected = data.axes[axis]
  const trials = data.trialsPerCell
  const yaw20 = data.axes.yaw.levels.find((row) => row.level === 20)
  const z02 = data.axes.z.levels.find((row) => row.level === 0.2)

  return (
    <div className="descriptor-study">
      <div className="axis-switch" role="group" aria-label="Motion axis">
        {AXES.map((item) => (
          <button key={item.id} type="button" aria-pressed={axis === item.id} onClick={() => setAxis(item.id)}>
            {item.label}
          </button>
        ))}
      </div>
      <p className="source-note">
        {selected.kind === 'rotation' ? 'Rotation' : 'Translation'} on {axis}. Each point pools {trials}{' '}
        frame trials (15 recordings × 30 frames). BFM is order {data.bfmOrder}. Raw precision is the
        correct-match fraction before the ratio test and RANSAC. Pose success counts trials that
        returned a pose. Rotation error is the median, in degrees, on those successful trials only;
        a step with no pose is left blank.
      </p>
      {yaw20 && z02 ? (
        <ul className="check-list">
          <li>
            BFM yaw 20°: {percent(yaw20.precision.bfm)} raw precision,{' '}
            {countLabel(yaw20.poseSuccessCount.bfm, trials)} pose success, median rotation{' '}
            {degrees(yaw20.rotationErrorDeg.bfm)}.
          </li>
          <li>
            BFM z 0.2 m: {percent(z02.precision.bfm)} raw precision,{' '}
            {countLabel(z02.poseSuccessCount.bfm, trials)} pose success (
            {percent(z02.poseSuccess.bfm)}; the report rounds this cell to 80%).
          </li>
          <li>
            HOG yaw 20° pose success is {countLabel(yaw20.poseSuccessCount.hog, trials)}. Its rotation
            error, {degrees(yaw20.rotationErrorDeg.hog)}, is that one successful trial.
          </li>
          <li>SIFT returned a pose on {trials}/{trials} trials at every axis and step in this file.</li>
        </ul>
      ) : null}
      <MetricChart
        title="Match precision"
        unit="%"
        domain={[0, 100]}
        data={points(selected.levels, selected.unit, (row, method) => row.precision[method], 100)}
        format={(value) => `${value.toFixed(1)}%`}
      />
      <MetricChart
        title="Pose success"
        unit="%"
        domain={[0, 100]}
        data={points(selected.levels, selected.unit, (row, method) => row.poseSuccess[method], 100)}
        format={(value) => `${value.toFixed(1)}%`}
      />
      <NumberTable
        caption={`Pose success counts for ${axis}, out of ${trials} trials`}
        levels={selected.levels}
        unit={selected.unit}
        render={(row, method) => countLabel(row.poseSuccessCount[method], trials)}
      />
      <MetricChart
        title="Rotation error on successful poses"
        unit="deg"
        data={points(selected.levels, selected.unit, (row, method) => row.rotationErrorDeg[method])}
        format={(value) => `${value.toFixed(3)}°`}
      />
      <p>
        <a href={publicUrl('data/descriptor-axes.csv')}>Download the long CSV</a>
        {' · '}
        <a href={publicUrl('data/descriptor-axes.json')}>JSON</a>
        {' · '}
        source tables in <code>report/data/</code>, copied under <code>data/descriptor/</code>.
      </p>
    </div>
  )
}

function MetricChart({
  title,
  unit,
  data,
  domain,
  format,
}: {
  title: string
  unit: string
  data: ChartPoint[]
  domain?: [number, number]
  format: (value: number) => string
}) {
  const still = prefersReducedMotion()
  return (
    <figure className="chart-card">
      <figcaption>{title}</figcaption>
      <div className="chart-frame">
        <ResponsiveContainer width="100%" height={280}>
          <LineChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
            <CartesianGrid stroke="#e4dccb" />
            <XAxis dataKey="level" tick={{ fill: '#4a453c', fontSize: 12 }} />
            <YAxis
              unit={unit === '%' ? '%' : undefined}
              domain={domain ?? [0, 'auto']}
              tick={{ fill: '#4a453c', fontSize: 12 }}
              width={48}
            />
            <Tooltip
              formatter={(value, name) => {
                const numeric = typeof value === 'number' ? value : Number(value)
                const method = String(name) as MethodName
                return [Number.isFinite(numeric) ? format(numeric) : '—', METHOD_STYLE[method]?.label ?? name]
              }}
            />
            <Legend formatter={(value) => METHOD_STYLE[value as MethodName]?.label ?? value} />
            {METHODS.map((method) => (
              <Line
                key={method}
                type="linear"
                dataKey={method}
                name={method}
                stroke={METHOD_STYLE[method].stroke}
                strokeDasharray={METHOD_STYLE[method].dash}
                strokeWidth={2.25}
                connectNulls={false}
                isAnimationActive={!still}
                dot={{ r: 3.5, strokeWidth: 1.5, fill: '#fff' }}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </figure>
  )
}

function NumberTable({
  caption,
  levels,
  unit,
  render,
}: {
  caption: string
  levels: LevelRow[]
  unit: 'deg' | 'm'
  render: (row: LevelRow, method: MethodName) => string
}) {
  return (
    <div className="table-scroll">
      <table className="data-table">
        <caption>{caption}</caption>
        <thead>
          <tr>
            <th scope="col">Step</th>
            {METHODS.map((method) => (
              <th key={method} scope="col">
                {METHOD_STYLE[method].label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {levels.map((row) => (
            <tr key={row.level}>
              <th scope="row">{formatLevel(row.level, unit)}</th>
              {METHODS.map((method) => (
                <td key={method}>{render(row, method)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
