import { useEffect, useId, useMemo, useRef, useState } from 'react'
import { CartesianGrid, ComposedChart, Line, ReferenceLine, Scatter, Tooltip, XAxis, YAxis } from 'recharts'
import { usePublicJson } from '../../lib/usePublicJson.ts'

type PairFile = {
  recording: string
  pairCount: number
  sourceFrames: number[]
  targetFrames: number[]
  t0Ns: string[]
  t1Ns: string[]
  methods: Array<{
    id: string
    rotationDeg: Array<number | null>
    translationMm: Array<number | null>
    valid: number
  }>
  imuZero: {
    rotationDeg: Array<number | null>
    translationMm: Array<number | null>
    validRotation: number
  }
  imuFitted: {
    rotationDeg: Array<number | null>
    translationMm: Array<number | null>
    validRotation: number
  }
}

type Curve = {
  id: string
  label: string
  color: string
  dash?: string
  rotationDeg: Array<number | null>
  translationMm: Array<number | null>
}

type Point = { frame: number; value: number }
type Metric = 'rotationDeg' | 'translationMm'
type Scene = 'overview' | 'peak' | 'detail'

type Visual = {
  opacity: Record<string, number>
  rotationMax: number
  translationMax: number
}

const SCENES: Scene[] = ['overview', 'peak', 'detail']
const SCENE_LABEL: Record<Scene, string> = {
  overview: 'Overview',
  peak: 'ORB peak',
  detail: 'SIFT + IMU',
}
const PAD = 1.05
const DIM = 0.2
const METHOD_STYLE: Record<string, { label: string; color: string }> = {
  orb: { label: 'ORB RGB-D', color: '#b45c32' },
  sift: { label: 'SIFT RGB-D', color: '#ea580c' },
  hog: { label: 'HOG RGB-D', color: '#c4a05a' },
  bfm: { label: 'BFM RGB-D', color: '#2f6b4f' },
}
const LARGE = new Set(['orb', 'hog', 'bfm'])

function curvesOf(data: PairFile): Curve[] {
  return [
    ...data.methods.map((method) => ({
      id: method.id,
      label: METHOD_STYLE[method.id]?.label ?? method.id,
      color: METHOD_STYLE[method.id]?.color ?? '#1f2c21',
      rotationDeg: method.rotationDeg,
      translationMm: method.translationMm,
    })),
    {
      id: 'imuFitted',
      label: 'IMU (RGB-D fitted)',
      color: '#2563eb',
      rotationDeg: data.imuFitted.rotationDeg,
      translationMm: data.imuFitted.translationMm,
    },
    {
      id: 'imuZero',
      label: 'IMU (initial velocity = 0)',
      color: '#60a5fa',
      dash: '6 4',
      rotationDeg: data.imuZero.rotationDeg,
      translationMm: data.imuZero.translationMm,
    },
  ]
}

function peakIndex(values: Array<number | null>): number {
  let best = 0
  let max = Number.NEGATIVE_INFINITY
  values.forEach((value, index) => {
    if (value != null && value > max) {
      max = value
      best = index
    }
  })
  return best
}

function seriesMax(curves: Curve[], metric: Metric, ids: string[]): number {
  let max = 0
  for (const curve of curves) {
    if (!ids.includes(curve.id)) continue
    for (const value of curve[metric]) {
      if (value != null && value > max) max = value
    }
  }
  return max
}

function axisMax(dataMax: number, fullMax: number, focus: boolean): number {
  const full = Math.max(fullMax * PAD, 1e-6)
  if (!focus || dataMax >= fullMax - 1e-9) return full
  return Math.min(Math.max(dataMax * PAD, 1e-6), full)
}

function runs(frames: number[], values: Array<number | null>): Point[][] {
  const groups: Point[][] = []
  let run: Point[] = []
  frames.forEach((frame, index) => {
    const value = values[index]
    if (value == null) {
      if (run.length > 0) groups.push(run)
      run = []
      return
    }
    run.push({ frame, value })
  })
  if (run.length > 0) groups.push(run)
  return groups
}

function useReducedMotion(): boolean {
  const [reduced, setReduced] = useState(false)
  useEffect(() => {
    const query = window.matchMedia('(prefers-reduced-motion: reduce)')
    const apply = () => setReduced(query.matches)
    apply()
    query.addEventListener('change', apply)
    return () => query.removeEventListener('change', apply)
  }, [])
  return reduced
}

function useVisual(target: Visual, reduced: boolean): Visual {
  const [visual, setVisual] = useState(target)
  const current = useRef(target)
  const signature = JSON.stringify(target)
  useEffect(() => {
    const nextTarget = JSON.parse(signature) as Visual
    if (reduced) {
      current.current = nextTarget
      setVisual(nextTarget)
      return
    }
    const from = current.current
    const start = performance.now()
    let frame = 0
    const step = (now: number) => {
      const t = Math.min(1, (now - start) / 520)
      const eased = 1 - (1 - t) ** 3
      const opacity: Record<string, number> = {}
      for (const id of Object.keys(nextTarget.opacity)) {
        const begin = from.opacity[id] ?? 1
        opacity[id] = begin + (nextTarget.opacity[id] - begin) * eased
      }
      const next = {
        opacity,
        rotationMax: from.rotationMax + (nextTarget.rotationMax - from.rotationMax) * eased,
        translationMax: from.translationMax + (nextTarget.translationMax - from.translationMax) * eased,
      }
      current.current = next
      setVisual(next)
      if (t < 1) frame = requestAnimationFrame(step)
    }
    frame = requestAnimationFrame(step)
    return () => cancelAnimationFrame(frame)
  }, [signature, reduced])
  return visual
}

function useBoxWidth() {
  const ref = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(0)
  useEffect(() => {
    const node = ref.current
    if (!node) return
    const measure = () => setWidth(node.clientWidth)
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(node)
    return () => observer.disconnect()
  }, [])
  return { ref, width }
}

export function FrameMotion() {
  const file = usePublicJson<PairFile>('data/frame-pairs-20261119.json')
  if (file.error) return <p>{file.error}</p>
  if (!file.data) return <p>Loading the frame-to-frame steps.</p>
  return <FrameChart data={file.data} />
}

function FrameChart({ data }: { data: PairFile }) {
  const curves = useMemo(() => curvesOf(data), [data])
  const ids = curves.map((curve) => curve.id)
  const orb = curves.find((curve) => curve.id === 'orb')
  const peak = orb ? peakIndex(orb.translationMm) : 762
  const reduced = useReducedMotion()
  const [scene, setScene] = useState<Scene>('overview')
  const [phase, setPhase] = useState<'hold' | 'zoom'>('hold')
  const [frame, setFrame] = useState(0)
  const [visible, setVisible] = useState<Record<string, boolean>>(() =>
    Object.fromEntries(ids.map((id) => [id, true])),
  )
  const sliderId = useId()
  const last = data.sourceFrames.length - 1
  const shownIds = curves.filter((curve) => visible[curve.id]).map((curve) => curve.id)
  const fullRotation = seriesMax(curves, 'rotationDeg', ids)
  const fullTranslation = seriesMax(curves, 'translationMm', ids)
  const focusIds = shownIds.filter((id) => !LARGE.has(id))
  const zooming =
    scene === 'detail' && phase === 'zoom' && shownIds.length > 0 && shownIds.every((id) => !LARGE.has(id))
  const rotationTarget = axisMax(
    seriesMax(curves, 'rotationDeg', zooming ? focusIds : ids),
    fullRotation,
    zooming,
  )
  const translationTarget = axisMax(
    seriesMax(curves, 'translationMm', zooming ? focusIds : shownIds),
    fullTranslation,
    zooming,
  )
  const opacityTarget = Object.fromEntries(
    curves.map((curve) => {
      if (!visible[curve.id]) return [curve.id, 0]
      if (scene === 'peak' && curve.id !== 'orb') return [curve.id, DIM]
      return [curve.id, 1]
    }),
  )
  const visual = useVisual(
    { opacity: opacityTarget, rotationMax: rotationTarget, translationMax: translationTarget },
    reduced,
  )
  const rotationHeld = Math.abs(visual.rotationMax - axisMax(fullRotation, fullRotation, false)) < 0.02

  useEffect(() => {
    if (scene !== 'detail') {
      setPhase('hold')
      return
    }
    if (reduced) {
      setPhase('zoom')
      return
    }
    setPhase('hold')
    const timer = window.setTimeout(() => setPhase('zoom'), 540)
    return () => window.clearTimeout(timer)
  }, [scene, reduced])

  function show(next: Scene) {
    setScene(next)
    if (next === 'peak') setFrame(peak)
    const cast =
      next === 'detail'
        ? { orb: false, sift: true, hog: false, bfm: false, imuFitted: true, imuZero: true }
        : Object.fromEntries(ids.map((id) => [id, true]))
    setVisible(cast)
  }

  function seekFromPointer(event: { currentTarget: HTMLInputElement; clientX: number }) {
    const rect = event.currentTarget.getBoundingClientRect()
    if (rect.width <= 0) return
    const fraction = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width))
    setFrame(Math.round(fraction * last))
  }

  const story =
    scene === 'overview'
      ? 'All six curves share the full vertical scale. The cursor is the same pair on both charts.'
      : scene === 'peak'
        ? `The marked point is f${data.sourceFrames[peak]} → f${data.targetFrames[peak]}, where ORB displacement peaks at ${orb?.translationMm[peak]?.toFixed(2) ?? ''} mm. The label stays on that point. Inspect pair starts there and reads out whichever pair the cursor is on. The scale is still the full chart, which is why the other curves sit low.`
        : `ORB, HOG, and BFM have left the chart. Displacement now fits SIFT and the two IMU curves. ${rotationHeld ? 'Rotation keeps the full scale, because those three curves reach the same rotation peak.' : 'Rotation uses the smaller visible peak and does not exceed the full scale.'}`

  return (
    <div className="walk">
      <div
        className="walk-controls"
        role="group"
        aria-label="Chart story"
        onKeyDown={(event) => {
          if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return
          event.preventDefault()
          const index = SCENES.indexOf(scene)
          const step = event.key === 'ArrowRight' ? 1 : -1
          const next = SCENES[Math.min(SCENES.length - 1, Math.max(0, index + step))]
          if (next) show(next)
        }}
      >
        {SCENES.map((item) => (
          <button key={item} type="button" aria-pressed={scene === item} onClick={() => show(item)}>
            {SCENE_LABEL[item]}
          </button>
        ))}
      </div>
      <p className="pair-scale" data-scene={scene} data-scale={zooming ? 'fit' : 'full'} aria-live="polite">
        {story} Horizontal range stays f0–f{last}. Rotation 0 to {visual.rotationMax.toFixed(2)}°. Displacement 0
        to {visual.translationMax.toFixed(2)} mm.
      </p>
      <div className="walk-controls" role="group" aria-label="Frame-to-frame curves">
        {curves.map((curve) => (
          <button
            key={curve.id}
            type="button"
            aria-pressed={visible[curve.id]}
            onClick={() => setVisible((current) => ({ ...current, [curve.id]: !current[curve.id] }))}
          >
            {curve.label}
          </button>
        ))}
      </div>
      <label className="walk-seek" htmlFor={sliderId}>
        Inspect pair
        <input
          id={sliderId}
          type="range"
          min={0}
          max={last}
          step={1}
          value={frame}
          aria-valuetext={`f${data.sourceFrames[frame]} to f${data.targetFrames[frame]}`}
          onChange={(event) => setFrame(Number(event.target.value))}
          onKeyDown={(event) => {
            if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return
            event.preventDefault()
            event.stopPropagation()
            const step = event.key === 'ArrowRight' ? 1 : -1
            setFrame((current) => Math.min(last, Math.max(0, current + step)))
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
          <dt>Current pair</dt>
          <dd data-readout="pair">
            f{data.sourceFrames[frame]} → f{data.targetFrames[frame]}
            {scene === 'peak' && frame !== peak ? ` · the ORB peak is f${data.sourceFrames[peak]} → f${data.targetFrames[peak]}` : ''}
          </dd>
        </div>
        {curves
          .filter((curve) => visible[curve.id])
          .map((curve) => (
            <div key={curve.id}>
              <dt>{curve.label}</dt>
              <dd>
                {curve.rotationDeg[frame] == null || curve.translationMm[frame] == null
                  ? 'no step'
                  : `${curve.rotationDeg[frame].toFixed(3)}° · ${curve.translationMm[frame].toFixed(2)} mm`}
              </dd>
            </div>
          ))}
      </dl>
      <div className="pair-charts">
        <MotionPlot
          title="Relative rotation"
          unit="°"
          metric="rotationDeg"
          domainMax={visual.rotationMax}
          curves={curves}
          opacity={visual.opacity}
          frames={data.sourceFrames}
          frame={frame}
          marker={null}
          onFrame={setFrame}
        />
        <MotionPlot
          title="Relative displacement"
          unit="mm"
          metric="translationMm"
          domainMax={visual.translationMax}
          curves={curves}
          opacity={visual.opacity}
          frames={data.sourceFrames}
          frame={frame}
          marker={peakMarker(scene, data, orb, peak)}
          onFrame={setFrame}
        />
      </div>
    </div>
  )
}

function peakMarker(scene: Scene, data: PairFile, orb: Curve | undefined, peak: number) {
  const value = orb?.translationMm[peak]
  if (scene !== 'peak' || value == null) return null
  return { frame: data.sourceFrames[peak] ?? peak, value, label: `${value.toFixed(2)} mm` }
}

function MotionPlot({
  title,
  unit,
  metric,
  domainMax,
  curves,
  opacity,
  frames,
  frame,
  marker,
  onFrame,
}: {
  title: string
  unit: string
  metric: Metric
  domainMax: number
  curves: Curve[]
  opacity: Record<string, number>
  frames: number[]
  frame: number
  marker: { frame: number; value: number; label: string } | null
  onFrame: (frame: number) => void
}) {
  const { ref, width } = useBoxWidth()
  return (
    <figure className="pair-chart">
      <figcaption>
        {title} ({unit})
      </figcaption>
      <div className="walk-plot" ref={ref} data-plot={metric}>
        {width > 0 ? (
          <ComposedChart width={width} height={280} margin={{ top: 28, right: 8, bottom: 28, left: 0 }}>
            <CartesianGrid stroke="#d2c8b6" />
            <XAxis
              type="number"
              dataKey="frame"
              domain={[0, frames.length - 1]}
              allowDataOverflow
              tickFormatter={(value: number) => String(value)}
              label={{ value: 'Source frame', position: 'insideBottom', offset: -2 }}
            />
            <YAxis
              type="number"
              domain={[0, domainMax]}
              allowDataOverflow
              width={52}
              tickFormatter={(value: number) => (unit === 'mm' ? value.toFixed(0) : value.toFixed(1))}
              label={{ value: unit, angle: -90, position: 'insideLeft' }}
            />
            <Tooltip
              content={(props) => <PairTip active={props.active} payload={props.payload} onFrame={onFrame} />}
              isAnimationActive={false}
            />
            <ReferenceLine x={frames[frame]} stroke="#152940" strokeDasharray="4 3" />
            {curves.flatMap((curve) =>
              runs(frames, curve[metric])
                .filter((run) => run.length >= 2)
                .map((run) => (
                  <Line
                    key={`${curve.id}-${run[0]?.frame ?? 'line'}`}
                    data={run}
                    dataKey="value"
                    stroke={curve.color}
                    strokeOpacity={opacity[curve.id] ?? 1}
                    strokeDasharray={curve.dash}
                    strokeWidth={curve.id === 'orb' && (opacity.orb ?? 1) > 0.9 && (opacity.sift ?? 1) < 0.5 ? 2.8 : 1.6}
                    dot={false}
                    activeDot={{ r: 3 }}
                    isAnimationActive={false}
                    connectNulls={false}
                    legendType="none"
                  />
                )),
            )}
            {marker ? (
              <Scatter
                data={[marker]}
                dataKey="value"
                fill="#b45c32"
                shape={PeakDot}
                isAnimationActive={false}
                legendType="none"
              />
            ) : null}
          </ComposedChart>
        ) : null}
      </div>
    </figure>
  )
}

function PeakDot({ cx, cy, payload }: { cx?: number; cy?: number; payload?: { label?: string } }) {
  if (cx == null || cy == null) return null
  return (
    <g data-peak-marker="orb">
      <circle cx={cx} cy={cy} r={4.5} fill="#b45c32" stroke="#fff" strokeWidth={1.5} />
      <text x={cx - 9} y={cy + 4} textAnchor="end" fill="#b45c32" fontSize={12} fontWeight={700}>
        {payload?.label}
      </text>
    </g>
  )
}

function PairTip({
  active,
  payload,
  onFrame,
}: {
  active?: boolean
  payload?: ReadonlyArray<{ payload?: Point }>
  onFrame: (frame: number) => void
}) {
  const frame = payload?.[0]?.payload?.frame
  useEffect(() => {
    if (active && frame != null) onFrame(frame)
  }, [active, frame, onFrame])
  if (!active || frame == null) return null
  return <p className="walk-tip">f{frame}</p>
}
