import { useEffect, useId, useMemo, useRef, useState, type ReactNode } from 'react'
import {
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { usePublicJson } from '../../lib/usePublicJson.ts'

type Sample = { frame: number; timestampNs: string; x: number; y: number; z: number }
type AxisName = 'x' | 'y' | 'z'
type PlaneId = 'xy' | 'xz' | 'yz'

type Series = {
  id: string
  label: string
  color: string
  dash: string
  count: number
  samples: Sample[]
}

type SeriesFile = {
  recording: string
  coordinateFrame: string
  positionUnit: string
  positionMeaning: string
  worldAxes: string
  anchorFrame: number
  anchorTimestampNs: string
  scoredSharedSamples: number
  gapPolicy: string
  domain: { x: [number, number]; y: [number, number]; unit: string }
  components: Record<AxisName, [number, number]>
  frameDomain: [number, number]
  series: Series[]
  agreementM: Array<{ pair: string; count: number; rmseM: number }>
}

type TipPayload = { payload?: Sample }

const PLANES: Record<PlaneId, { h: AxisName; v: AxisName; hLabel: string; vLabel: string; title: string }> = {
  xy: { h: 'x', v: 'y', hLabel: 'X (m)', vLabel: 'Y (m)', title: 'Top view, XY' },
  xz: { h: 'x', v: 'z', hLabel: 'X (m)', vLabel: 'Z (m)', title: 'Side view, XZ' },
  yz: { h: 'y', v: 'z', hLabel: 'Y (m)', vLabel: 'Z (m)', title: 'Side view, YZ' },
}

function equalDomain(horizontal: [number, number], vertical: [number, number]) {
  const span = Math.max(horizontal[1] - horizontal[0], vertical[1] - vertical[0])
  const size = span * 1.04
  const center = (range: [number, number]): [number, number] => {
    const mid = (range[0] + range[1]) / 2
    return [mid - size / 2, mid + size / 2]
  }
  return { h: center(horizontal), v: center(vertical) }
}

function chunks(samples: Sample[]): Sample[][] {
  const runs: Sample[][] = []
  let run: Sample[] = []
  for (const sample of samples) {
    const previous = run.at(-1)
    if (previous && sample.frame !== previous.frame + 1) {
      runs.push(run)
      run = []
    }
    run.push(sample)
  }
  if (run.length > 0) runs.push(run)
  return runs
}

function QueryTip({
  active,
  payload,
  onFrame,
}: {
  active?: boolean
  payload?: readonly TipPayload[]
  onFrame: (frame: number) => void
}) {
  const frame = payload?.[0]?.payload?.frame
  useEffect(() => {
    if (active && frame != null) onFrame(frame)
  }, [active, frame, onFrame])
  if (!active || frame == null) return null
  return <p className="walk-tip">f{frame}</p>
}

function AnchorDot({ cx, cy }: { cx?: number; cy?: number }) {
  if (cx == null || cy == null) return null
  return (
    <g>
      <circle cx={cx} cy={cy} r={6.5} fill="#fff" stroke="#152940" strokeWidth={1.6} />
      <text x={cx + 9} y={cy - 8} fill="#152940" fontSize={12}>
        f2
      </text>
    </g>
  )
}

function useBoxWidth() {
  const ref = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(320)
  useEffect(() => {
    const node = ref.current
    if (!node) return
    const measure = () => setWidth(Math.max(240, node.clientWidth))
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(node)
    return () => observer.disconnect()
  }, [])
  return { ref, width }
}

export function WalkTrajectories() {
  const file = usePublicJson<SeriesFile>('data/trajectory-series-20261119.json')
  if (file.error) return <p>{file.error}</p>
  if (!file.data) return <p>Loading the walk trajectories.</p>
  return <WalkChart data={file.data} />
}

function WalkChart({ data }: { data: SeriesFile }) {
  const [frame, setFrame] = useState(data.anchorFrame)
  const [plane, setPlane] = useState<PlaneId>('xy')
  const [visible, setVisible] = useState<Record<string, boolean>>(() =>
    Object.fromEntries(data.series.map((series) => [series.id, true])),
  )
  const sliderId = useId()
  const indexed = useMemo(
    () => new Map(data.series.map((series) => [series.id, new Map(series.samples.map((sample) => [sample.frame, sample]))])),
    [data.series],
  )
  const anchor = indexed.get('sfm')?.get(data.anchorFrame)
  const shown = data.series.filter((series) => visible[series.id])
  const [minFrame, maxFrame] = data.frameDomain

  function seekFromPointer(event: { currentTarget: HTMLInputElement; clientX: number }) {
    const rect = event.currentTarget.getBoundingClientRect()
    if (rect.width <= 0) return
    const fraction = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width))
    setFrame(Math.round(minFrame + fraction * (maxFrame - minFrame)))
  }

  return (
    <div className="walk">
      <div className="walk-controls" role="group" aria-label="Methods">
        {data.series.map((series) => (
          <button
            key={series.id}
            type="button"
            aria-pressed={visible[series.id]}
            onClick={() => setVisible((current) => ({ ...current, [series.id]: !current[series.id] }))}
          >
            {series.label}
          </button>
        ))}
      </div>
      <div className="walk-controls" role="group" aria-label="Plane">
        {(Object.keys(PLANES) as PlaneId[]).map((id) => (
          <button key={id} type="button" aria-pressed={plane === id} onClick={() => setPlane(id)}>
            {PLANES[id].title}
          </button>
        ))}
      </div>
      <label className="walk-seek" htmlFor={sliderId}>
        Inspect frame
        <input
          id={sliderId}
          type="range"
          min={minFrame}
          max={maxFrame}
          step={1}
          value={frame}
          aria-valuetext={`f${frame}`}
          onChange={(event) => setFrame(Number(event.target.value))}
          onKeyDown={(event) => {
            if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return
            event.preventDefault()
            event.stopPropagation()
            const step = event.key === 'ArrowRight' ? 1 : -1
            setFrame((current) => Math.min(maxFrame, Math.max(minFrame, current + step)))
          }}
          onPointerDown={seekFromPointer}
          onPointerMove={(event) => {
            if (event.buttons !== 1) return
            seekFromPointer(event)
          }}
        />
      </label>
      <dl className="walk-readout">
        <div>
          <dt>Frame</dt>
          <dd>
            f{frame}
            {frame === data.anchorFrame ? ' · anchor' : ''}
          </dd>
        </div>
        {shown.map((series) => {
          const sample = indexed.get(series.id)?.get(frame)
          let detail: ReactNode = 'no sample'
          if (sample) {
            detail = (
              <>
                <code>{sample.timestampNs}</code>
                {' · '}
                {sample.x.toFixed(3)}, {sample.y.toFixed(3)}, {sample.z.toFixed(3)} m
              </>
            )
          } else if (series.id === 'sfm') {
            detail = 'no registered view'
          }
          return (
            <div key={series.id}>
              <dt>{series.label}</dt>
              <dd>{detail}</dd>
            </div>
          )
        })}
      </dl>
      {frame === data.anchorFrame ? (
        <p className="walk-anchor">
          Frame 2 is the alignment anchor for <code>{data.coordinateFrame}</code>. The{' '}
          {data.scoredSharedSamples} scored shared samples exclude it.
        </p>
      ) : null}
      <figure className="walk-chart">
        <figcaption>
          {PLANES[plane].title} of {data.recording}. {PLANES[plane].hLabel.replace(' (m)', '')} and{' '}
          {PLANES[plane].vLabel.replace(' (m)', '')} are meters in {data.coordinateFrame} ({data.worldAxes}).
          One meter has the same length on both axes. {data.positionMeaning}. {data.gapPolicy}
        </figcaption>
        <PlaneView
          data={data}
          plane={plane}
          shown={shown}
          anchor={anchor}
          frame={frame}
          onFrame={setFrame}
        />
        <ul className="walk-legend">
          {data.series.map((series) => (
            <li key={series.id}>
              <svg viewBox="0 0 36 8" aria-hidden="true">
                <line
                  x1="0"
                  y1="4"
                  x2="36"
                  y2="4"
                  stroke={series.color}
                  strokeWidth="2"
                  strokeDasharray={series.dash}
                />
              </svg>
              {series.label}
              {visible[series.id] ? '' : ' (hidden)'}
            </li>
          ))}
          <li>f2 anchor</li>
        </ul>
      </figure>
      <div className="walk-components">
        {(['x', 'y', 'z'] as const).map((axis) => (
          <ComponentView
            key={axis}
            axis={axis}
            data={data}
            shown={shown}
            frame={frame}
            onFrame={setFrame}
          />
        ))}
      </div>
      <p>
        The overlay compares the three estimates. On the {data.scoredSharedSamples} scored shared samples,
        excluding f{data.anchorFrame}, position RMSE is{' '}
        {data.agreementM.map((item) => `${item.rmseM.toFixed(3)} m for ${item.pair}`).join('; ')}. This walk has
        no motion-capture translation truth.
      </p>
    </div>
  )
}

function PlaneView({
  data,
  plane,
  shown,
  anchor,
  frame,
  onFrame,
}: {
  data: SeriesFile
  plane: PlaneId
  shown: Series[]
  anchor: Sample | undefined
  frame: number
  onFrame: (frame: number) => void
}) {
  const spec = PLANES[plane]
  const domain =
    plane === 'xy'
      ? { h: data.domain.x, v: data.domain.y }
      : equalDomain(data.components[spec.h], data.components[spec.v])
  const { ref, width } = useBoxWidth()
  const plot = Math.min(Math.max(180, width - 72), 460)
  const chartWidth = plot + 70
  const chartHeight = plot + 114

  return (
    <div className="walk-plot" ref={ref} data-plot={plane}>
      <ComposedChart width={chartWidth} height={chartHeight} margin={{ top: 12, right: 12, bottom: 72, left: 0 }}>
        <CartesianGrid stroke="#d2c8b6" />
        <XAxis
          type="number"
          dataKey={spec.h}
          domain={domain.h}
          allowDataOverflow
          tickFormatter={(value: number) => value.toFixed(1)}
          label={{ value: spec.hLabel, position: 'insideBottom', offset: -4 }}
        />
        <YAxis
          type="number"
          dataKey={spec.v}
          domain={domain.v}
          allowDataOverflow
          width={58}
          tickFormatter={(value: number) => value.toFixed(1)}
          label={{ value: spec.vLabel, angle: -90, position: 'insideLeft' }}
        />
        <Tooltip content={(props) => <QueryTip active={props.active} payload={props.payload} onFrame={onFrame} />} isAnimationActive={false} />
        {shown.flatMap((series) => {
          const runs = chunks(series.samples)
          const lines = runs.filter((run) => run.length >= 2)
          const singles = runs.filter((run) => run.length === 1).flat()
          return [
            ...lines.map((run) => (
              <Line
                key={`${series.id}-${run[0]?.frame ?? 'line'}`}
                data={run}
                dataKey={spec.v}
                stroke={series.color}
                strokeDasharray={series.dash}
                strokeWidth={2}
                dot={false}
                activeDot={{ r: 4 }}
                isAnimationActive={false}
                connectNulls={false}
                legendType="none"
              />
            )),
            singles.length > 0 ? (
              <Scatter
                key={`${series.id}-points`}
                data={singles}
                dataKey={spec.v}
                fill={series.color}
                isAnimationActive={false}
                legendType="none"
              />
            ) : null,
          ]
        })}
        {shown.map((series) => {
          const sample = series.samples.find((item) => item.frame === frame)
          if (!sample) return null
          return (
            <Scatter
              key={`${series.id}-head`}
              data={[sample]}
              dataKey={spec.v}
              fill={series.color}
              isAnimationActive={false}
              legendType="none"
            />
          )
        })}
        {anchor ? (
          <Scatter data={[anchor]} dataKey={spec.v} shape={AnchorDot} isAnimationActive={false} legendType="none" />
        ) : null}
      </ComposedChart>
    </div>
  )
}

function ComponentView({
  axis,
  data,
  shown,
  frame,
  onFrame,
}: {
  axis: AxisName
  data: SeriesFile
  shown: Series[]
  frame: number
  onFrame: (frame: number) => void
}) {
  const { ref, width } = useBoxWidth()
  const chartWidth = Math.max(240, width)
  return (
    <figure className="walk-component">
      <figcaption>{axis.toUpperCase()} versus RGB frame</figcaption>
      <div className="walk-plot" ref={ref}>
        <ComposedChart width={chartWidth} height={220} margin={{ top: 8, right: 12, bottom: 28, left: 0 }}>
          <CartesianGrid stroke="#d2c8b6" />
          <XAxis
            type="number"
            dataKey="frame"
            domain={data.frameDomain}
            allowDataOverflow
            tickFormatter={(value: number) => String(value)}
          />
          <YAxis
            type="number"
            dataKey="value"
            domain={data.components[axis]}
            allowDataOverflow
            width={48}
            tickFormatter={(value: number) => value.toFixed(1)}
            label={{ value: `${axis.toUpperCase()} (m)`, angle: -90, position: 'insideLeft' }}
          />
          <Tooltip
            content={(props) => <QueryTip active={props.active} payload={props.payload} onFrame={onFrame} />}
            isAnimationActive={false}
          />
          <ReferenceLine x={data.anchorFrame} stroke="#152940" strokeDasharray="4 3" />
          {shown.flatMap((series) => {
            const points = series.samples.map((sample) => ({ ...sample, value: sample[axis] }))
            const runs = chunks(points)
            const lines = runs.filter((run) => run.length >= 2)
            const singles = runs.filter((run) => run.length === 1).flat()
            return [
              ...lines.map((run) => (
                <Line
                  key={`${series.id}-${axis}-${run[0]?.frame ?? 'line'}`}
                  data={run}
                  dataKey="value"
                  stroke={series.color}
                  strokeDasharray={series.dash}
                  strokeWidth={1.8}
                  dot={false}
                  activeDot={{ r: 3 }}
                  isAnimationActive={false}
                  connectNulls={false}
                  legendType="none"
                />
              )),
              singles.length > 0 ? (
                <Scatter
                  key={`${series.id}-${axis}-points`}
                  data={singles}
                  dataKey="value"
                  fill={series.color}
                  isAnimationActive={false}
                  legendType="none"
                />
              ) : null,
            ]
          })}
        </ComposedChart>
      </div>
      <p className="walk-component-frame">
        f{frame}:{' '}
        {shown
          .map((series) => {
            const sample = series.samples.find((item) => item.frame === frame)
            return `${series.label} ${sample ? `${sample[axis].toFixed(3)} m` : series.id === 'sfm' ? 'no registered view' : 'no sample'}`
          })
          .join(' · ')}
      </p>
    </figure>
  )
}
