import { useEffect, useId, useMemo, useRef, useState } from 'react'
import { CartesianGrid, ComposedChart, Line, ReferenceLine, Tooltip, XAxis, YAxis } from 'recharts'
import { publicUrl } from '../../lib/paths.ts'
import { usePublicJson } from '../../lib/usePublicJson.ts'

type Row = Array<number | null> | null
type Method = {
  id: string
  posed: number
  rotationDeg: Row[]
  translationM: Row[]
  medianAbsRotationDeg: number[] | null
  medianAbsTranslationM: number[] | null
}
type MotionFile = {
  recording: string
  pairCount: number
  sourceFrames: number[]
  motionXyzM: number[]
  motionRpyDeg: number[]
  truth: { rotationDeg: number[]; translationM: number[] }
  methods: Method[]
  rerun: boolean
}

type Axis = {
  id: string
  title: string
  unit: string
  field: 'rotationDeg' | 'translationM'
  index: number
}

const AXES: Axis[] = [
  { id: 'rx', title: 'Rotation x', unit: '°', field: 'rotationDeg', index: 0 },
  { id: 'ry', title: 'Rotation y', unit: '°', field: 'rotationDeg', index: 1 },
  { id: 'rz', title: 'Rotation z', unit: '°', field: 'rotationDeg', index: 2 },
  { id: 'tx', title: 'Translation x', unit: 'm', field: 'translationM', index: 0 },
  { id: 'ty', title: 'Translation y', unit: 'm', field: 'translationM', index: 1 },
  { id: 'tz', title: 'Translation z', unit: 'm', field: 'translationM', index: 2 },
]
const COLOR: Record<string, string> = {
  orb: '#b45c32',
  sift: '#ea580c',
  hog: '#c4a05a',
  bfm: '#2f6b4f',
}
const LABEL: Record<string, string> = {
  orb: 'ORB',
  sift: 'SIFT',
  hog: 'HOG',
  bfm: 'BFM',
}

const FIGURES = {
  all: {
    label: 'Report figure, all methods',
    file: 'media/motion-simulated-pairs.png',
    alt: 'Published combined-motion figure for 20260926_155419 with ORB included. ORB sets the wider vertical scale. The known motion is dashed.',
  },
  noOrb: {
    label: 'Report figure, without ORB',
    file: 'media/motion-simulated-no-orb.png',
    alt: 'Published combined-motion figure with ORB omitted, so SIFT and BFM can be compared with the known dashed motion.',
  },
} as const

type FigureId = keyof typeof FIGURES

export function CombinedMotion() {
  const file = usePublicJson<MotionFile>('data/combined-motion-20260926.json')
  const [figure, setFigure] = useState<FigureId>('all')
  if (file.error) return <p>{file.error}</p>
  if (!file.data) return <p>Loading the combined-motion pairs.</p>
  const current = FIGURES[figure]
  return (
    <div className="walk">
      <PairCharts data={file.data} />
      <div className="walk-controls" role="group" aria-label="Published figures">
        {(Object.keys(FIGURES) as FigureId[]).map((id) => (
          <button key={id} type="button" aria-pressed={figure === id} onClick={() => setFigure(id)}>
            {FIGURES[id].label}
          </button>
        ))}
      </div>
      <figure className="still is-plot">
        <img src={publicUrl(current.file)} alt={current.alt} />
        <figcaption>
          Original report figure. {figure === 'all' ? 'ORB sets the wider vertical scale.' : 'ORB is omitted, so the vertical scale is tighter.'}{' '}
          The plotted curves above are the rerun; these images are the published copies.
        </figcaption>
      </figure>
    </div>
  )
}

function PairCharts({ data }: { data: MotionFile }) {
  const [hideOrb, setHideOrb] = useState(false)
  const [zoom, setZoom] = useState(0)
  const zoomRef = useRef(0)
  const [pair, setPair] = useState(0)
  const reduced = useReducedMotion()
  const sliderId = useId()
  const targetZoom = hideOrb ? 1 : 0

  useEffect(() => {
    if (reduced) {
      zoomRef.current = targetZoom
      setZoom(targetZoom)
      return
    }
    const from = zoomRef.current
    if (Math.abs(from - targetZoom) < 0.01) return
    const start = performance.now()
    let frame = 0
    const step = (now: number) => {
      const t = Math.min(1, (now - start) / 480)
      const eased = 1 - (1 - t) ** 3
      const next = from + (targetZoom - from) * eased
      zoomRef.current = next
      setZoom(next)
      if (t < 1) frame = requestAnimationFrame(step)
    }
    frame = requestAnimationFrame(step)
    return () => cancelAnimationFrame(frame)
  }, [targetZoom, reduced])

  function show(next: boolean) {
    setHideOrb(next)
  }

  const sift = data.methods.find((method) => method.id === 'sift')
  const bfm = data.methods.find((method) => method.id === 'bfm')
  const hog = data.methods.find((method) => method.id === 'hog')

  return (
    <div className="walk">
      <div
        className="walk-controls"
        role="group"
        aria-label="Combined-motion scale"
        onKeyDown={(event) => {
          if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return
          event.preventDefault()
          show(event.key === 'ArrowRight')
        }}
      >
        <button type="button" aria-pressed={!hideOrb} onClick={() => show(false)}>
          All methods
        </button>
        <button type="button" aria-pressed={hideOrb} onClick={() => show(true)}>
          Without ORB
        </button>
      </div>
      <p className="pair-scale" data-scale={hideOrb ? 'noOrb' : 'all'} aria-live="polite">
        {hideOrb
          ? 'ORB has left the scale. SIFT stays near the known motion; BFM is larger and still on the same axes.'
          : 'All methods. ORB sets the wider vertical range on these rerun pairs.'}{' '}
        Known motion is the dashed line. Pair {pair + 1} of {data.pairCount}, source frame {data.sourceFrames[pair]}.
        {sift?.medianAbsRotationDeg && sift.medianAbsTranslationM
          ? ` SIFT median absolute error ${formatList(sift.medianAbsRotationDeg)}° and ${formatList(sift.medianAbsTranslationM)} m.`
          : ''}
        {bfm?.medianAbsRotationDeg && bfm.medianAbsTranslationM
          ? ` BFM ${formatList(bfm.medianAbsRotationDeg)}° and ${formatList(bfm.medianAbsTranslationM)} m.`
          : ''}
        {hog ? ` HOG poses ${hog.posed}/${data.pairCount}.` : ''}
      </p>
      <label className="walk-seek" htmlFor={sliderId}>
        Inspect pair
        <input
          id={sliderId}
          type="range"
          min={0}
          max={data.pairCount - 1}
          step={1}
          value={pair}
          aria-valuetext={`source frame ${data.sourceFrames[pair]}`}
          onChange={(event) => setPair(Number(event.target.value))}
          onKeyDown={(event) => {
            if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return
            event.preventDefault()
            event.stopPropagation()
            const step = event.key === 'ArrowRight' ? 1 : -1
            setPair((current) => Math.min(data.pairCount - 1, Math.max(0, current + step)))
          }}
        />
      </label>
      <div className="motion-grid">
        {AXES.map((axis) => (
          <ComponentChart
            key={axis.id}
            axis={axis}
            data={data}
            zoom={zoom}
            pair={pair}
            onPair={setPair}
          />
        ))}
      </div>
    </div>
  )
}

function ComponentChart({
  axis,
  data,
  zoom,
  pair,
  onPair,
}: {
  axis: Axis
  data: MotionFile
  zoom: number
  pair: number
  onPair: (pair: number) => void
}) {
  const { ref, width } = useBoxWidth()
  const truth = axis.field === 'rotationDeg' ? data.truth.rotationDeg[axis.index] : data.truth.translationM[axis.index]
  const domain = useMemo(() => {
    const full = extent(samples(data, axis, false), truth)
    const focus = extent(samples(data, axis, true), truth)
    const widthFull = full[1] - full[0]
    const widthFocus = focus[1] - focus[0]
    const tight = widthFocus < widthFull ? focus : full
    return [full[0] + (tight[0] - full[0]) * zoom, full[1] + (tight[1] - full[1]) * zoom] as [number, number]
  }, [axis, data, zoom, truth])
  const rows = data.sourceFrames.map((frame, index) => {
    const row: Record<string, number | null> = { frame }
    for (const method of data.methods) {
      const vector = method[axis.field][index]
      row[method.id] = vector == null ? null : vector[axis.index]
    }
    return row
  })
  return (
    <figure className="pair-chart">
      <figcaption>
        {axis.title} ({axis.unit})
      </figcaption>
      <div className="walk-plot" ref={ref}>
        {width > 0 ? (
          <ComposedChart width={width} height={210} margin={{ top: 8, right: 8, bottom: 24, left: 0 }}>
            <CartesianGrid stroke="#d2c8b6" />
            <XAxis type="number" dataKey="frame" domain={[data.sourceFrames[0], data.sourceFrames.at(-1) ?? 0]} allowDataOverflow tickFormatter={(value: number) => String(value)} />
            <YAxis type="number" domain={domain} allowDataOverflow width={52} tickFormatter={(value: number) => value.toFixed(axis.unit === '°' ? 2 : 3)} />
            <Tooltip content={(props) => <PairTip active={props.active} payload={props.payload} frames={data.sourceFrames} onPair={onPair} />} isAnimationActive={false} />
            <ReferenceLine y={truth} stroke="#152940" strokeDasharray="5 4" />
            <ReferenceLine x={data.sourceFrames[pair]} stroke="#152940" strokeDasharray="3 3" />
            {data.methods.map((method) => (
              <Line
                key={method.id}
                data={rows}
                dataKey={method.id}
                name={LABEL[method.id]}
                stroke={COLOR[method.id]}
                strokeOpacity={method.id === 'orb' ? 1 - zoom : 1}
                strokeWidth={1.6}
                dot={{ r: 2 }}
                connectNulls={false}
                isAnimationActive={false}
                legendType="none"
              />
            ))}
          </ComposedChart>
        ) : null}
      </div>
    </figure>
  )
}

function samples(data: MotionFile, axis: Axis, hideOrb: boolean): number[] {
  const values: number[] = []
  for (const method of data.methods) {
    if (hideOrb && method.id === 'orb') continue
    for (const vector of method[axis.field]) {
      const value = vector?.[axis.index]
      if (value != null) values.push(value)
    }
  }
  return values
}

function extent(values: number[], truth: number): [number, number] {
  const pool = values.length > 0 ? values : [truth]
  let low = Math.min(truth, ...pool)
  let high = Math.max(truth, ...pool)
  if (high - low < 1e-6) {
    low -= 0.01
    high += 0.01
  }
  const pad = (high - low) * 0.12
  return [low - pad, high + pad]
}

function formatList(values: number[]): string {
  return values.map((value) => value.toFixed(value < 0.01 ? 4 : 3)).join(', ')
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

function PairTip({
  active,
  payload,
  frames,
  onPair,
}: {
  active?: boolean
  payload?: ReadonlyArray<{ payload?: { frame?: number } }>
  frames: number[]
  onPair: (pair: number) => void
}) {
  const frame = payload?.[0]?.payload?.frame
  useEffect(() => {
    if (!active || frame == null) return
    const index = frames.indexOf(frame)
    if (index >= 0) onPair(index)
  }, [active, frame, frames, onPair])
  if (!active || frame == null) return null
  return <p className="walk-tip">f{frame}</p>
}
