import { useEffect, useId, useRef, useState, type KeyboardEvent } from 'react'
import { CartesianGrid, ComposedChart, Line, Scatter, Tooltip, XAxis, YAxis } from 'recharts'
import { usePublicJson } from '../../lib/usePublicJson.ts'

const LAST_FRAME = 120
const PRIORS = [0, 0.5, 1] as const
const PLAYBACK_MS = 100

type Prior = (typeof PRIORS)[number]

type Sample = { frame: number; x: number | null; y: number | null; z: number | null }
type PlotPoint = { frame: number; x: number; y: number }

type Card = {
  priorDeg: number
  method: string
  complete: boolean
  reachedFrames: number
  viewCount: number
  positionRmseMm: number | null
  stoppedBeforeFirstPoseStep: boolean
}

type ReplayFile = {
  recording: string
  condition: string
  viewCount: number
  policy: string
  seed: number
  injectedFraction: number
  offsetPx: number
  coordinateFrame: string
  positionUnit: string
  clocks: {
    experimentHz: number
    timestampStepNs: string
    videoFps: number
    videoFrames: number
    videoDurationS: number
    videoPriorDeg: number
    videoSyncedToReplay: boolean
  }
  domain: { x: [number, number]; y: [number, number]; unit: string }
  groundTruth: Sample[]
  unfiltered: Sample[]
  filtered: Record<string, Sample[]>
  cards: Card[]
  videoNote: string
}

const SERIES = {
  groundTruth: { name: 'Ground truth', stroke: '#1f2c21', dash: '6 4' },
  unfiltered: { name: 'Unfiltered', stroke: '#b45c32', dash: '0' },
  filtered: { name: 'Filtered', stroke: '#4f7a46', dash: '2 3' },
} as const

function priorKey(prior: Prior): string {
  return String(prior)
}

function runsUntil(points: Sample[], frame: number): PlotPoint[][] {
  const runs: PlotPoint[][] = []
  let run: PlotPoint[] = []
  for (const point of points) {
    if (point.frame > frame) break
    if (point.x == null || point.y == null) {
      if (run.length > 0) runs.push(run)
      run = []
      continue
    }
    run.push({ frame: point.frame, x: point.x, y: point.y })
  }
  if (run.length > 0) runs.push(run)
  return runs
}

function headAt(points: Sample[], frame: number): PlotPoint | null {
  const current = points.find((point) => point.frame === frame)
  if (current?.x != null && current.y != null) {
    return { frame: current.frame, x: current.x, y: current.y }
  }
  const reached = points.filter((point) => point.frame <= frame && point.x != null && point.y != null)
  const last = reached.at(-1)
  return last?.x == null || last.y == null ? null : { frame: last.frame, x: last.x, y: last.y }
}

function rmseLabel(value: number | null): string {
  return value == null ? 'not computed' : `${value.toFixed(2)} mm`
}

export function WindReplay() {
  const replay = usePublicJson<ReplayFile>('data/wind-replay.json')
  const [prior, setPrior] = useState<Prior>(0)
  const [frame, setFrame] = useState(LAST_FRAME)
  const [playing, setPlaying] = useState(false)
  const frameRef = useRef(frame)
  const sliderId = useId()

  useEffect(() => {
    frameRef.current = frame
  }, [frame])

  useEffect(() => {
    if (!playing) return
    const id = window.setInterval(() => {
      if (frameRef.current >= LAST_FRAME) {
        setPlaying(false)
        return
      }
      const next = frameRef.current + 1
      frameRef.current = next
      setFrame(next)
    }, PLAYBACK_MS)
    return () => window.clearInterval(id)
  }, [playing])

  function seek(next: number) {
    const clamped = Math.max(0, Math.min(LAST_FRAME, next))
    frameRef.current = clamped
    setFrame(clamped)
    setPlaying(false)
  }

  function choosePrior(next: Prior) {
    setPrior(next)
    setPlaying(false)
  }

  function togglePlay() {
    if (playing) {
      setPlaying(false)
      return
    }
    if (frameRef.current >= LAST_FRAME) {
      frameRef.current = 0
      setFrame(0)
    }
    setPlaying(true)
  }

  function seekFromPointer(event: { currentTarget: HTMLInputElement; clientX: number }) {
    const rect = event.currentTarget.getBoundingClientRect()
    if (rect.width <= 0) return
    const fraction = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width))
    seek(Math.round(fraction * LAST_FRAME))
  }

  function onKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    if (event.target instanceof HTMLInputElement) return
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return
    event.preventDefault()
    seek(frameRef.current + (event.key === 'ArrowRight' ? 1 : -1))
  }

  if (replay.error) return <p className="source-note">{replay.error}</p>
  if (!replay.data) return <p className="source-note">Loading the 121-frame replay…</p>

  const data = replay.data
  const filtered = data.filtered[priorKey(prior)] ?? []
  const cards = data.cards.filter((card) => card.priorDeg === prior)
  const unfilteredCard = cards.find((card) => card.method === 'unfiltered')
  const filteredCard = cards.find((card) => card.method === 'sobol-0218')
  const stopped = filteredCard?.stoppedBeforeFirstPoseStep === true && headAt(filtered, frame)?.frame === 0 && frame > 0
  const experimentTime = (frame / data.clocks.experimentHz).toFixed(3)

  return (
    <div className="replay" onKeyDown={onKeyDown}>
      <div className="replay-prior">
        <p className="kicker">Pose prior</p>
        <div className="axis-switch" role="group" aria-label="Pose prior">
          {PRIORS.map((value) => (
            <button key={value} type="button" aria-pressed={prior === value} onClick={() => choosePrior(value)}>
              {value}°
            </button>
          ))}
        </div>
      </div>
      <figure className="replay-chart">
        <ReplayChart
          domain={data.domain}
          frame={frame}
          groundTruth={data.groundTruth}
          unfiltered={data.unfiltered}
          filtered={filtered}
        />
        <figcaption>
          Top view, X and Y in meters. The scale stays fixed across the three priors. Ground
          truth, unfiltered, and filtered are drawn through the current frame. A missing pose
          is a gap, not a zero.
        </figcaption>
      </figure>
      <div className="replay-transport-block">
        <div className="replay-transport" role="group" aria-label="Playback" tabIndex={0}>
          <button type="button" onClick={togglePlay} aria-pressed={playing}>
            {playing ? 'Pause' : 'Play'}
          </button>
          <button type="button" aria-label="Previous frame" onClick={() => seek(frame - 1)}>
            Previous
          </button>
          <button type="button" aria-label="Next frame" onClick={() => seek(frame + 1)}>
            Next
          </button>
        </div>
        <label className="replay-seek" htmlFor={sliderId}>
          Frame
          <input
            id={sliderId}
            type="range"
            min={0}
            max={LAST_FRAME}
            step={1}
            value={frame}
            aria-valuetext={`frame ${frame} of ${LAST_FRAME}, experiment time ${experimentTime} seconds`}
            onChange={(event) => seek(Number(event.target.value))}
            onPointerDown={seekFromPointer}
            onPointerMove={(event) => {
              if (event.buttons !== 1) return
              seekFromPointer(event)
            }}
            onKeyDown={(event) => {
              if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return
              event.preventDefault()
              event.stopPropagation()
              seek(frameRef.current + (event.key === 'ArrowRight' ? 1 : -1))
            }}
          />
        </label>
        <p className="replay-readout">
          f{frame} / {LAST_FRAME} · experiment clock {experimentTime} s ({data.clocks.experimentHz} Hz) · playback{' '}
          {1000 / PLAYBACK_MS} fps
        </p>
      </div>
      <article className="replay-card" aria-live="polite">
        <h3>{prior}° prior</h3>
        <p>
          {data.recording}, primary case, seed {data.seed}, {data.viewCount} frames. Injection{' '}
          {(data.injectedFraction * 100).toFixed(0)}% at {data.offsetPx} px.
        </p>
        <dl>
          <div>
            <dt>Unfiltered RMSE</dt>
            <dd>
              <strong>{rmseLabel(unfilteredCard?.positionRmseMm ?? null)}</strong>
              {unfilteredCard ? <span>{unfilteredCard.reachedFrames}/{unfilteredCard.viewCount} frames</span> : null}
            </dd>
          </div>
          <div>
            <dt>Filtered RMSE</dt>
            <dd>
              <strong>{rmseLabel(filteredCard?.positionRmseMm ?? null)}</strong>
              {filteredCard ? <span>{filteredCard.reachedFrames}/{filteredCard.viewCount} frames</span> : null}
            </dd>
          </div>
        </dl>
        {filteredCard?.stoppedBeforeFirstPoseStep ? (
          <p className="replay-stop">
            Filtered: Stopped before the first pose step.{stopped ? ' The marker is frame 0.' : ''}
          </p>
        ) : null}
        <p className="replay-readout">Position RMSE over the full path.</p>
      </article>
    </div>
  )
}

const REPLAY_CHART_MARGIN = { top: 12, right: 12, bottom: 12, left: 0 }
const REPLAY_X_AXIS_HEIGHT = 44
const REPLAY_Y_AXIS_WIDTH = 58
const REPLAY_CHART_GUTTER = REPLAY_Y_AXIS_WIDTH + REPLAY_CHART_MARGIN.left + REPLAY_CHART_MARGIN.right

function ReplayChart({
  domain,
  frame,
  groundTruth,
  unfiltered,
  filtered,
}: {
  domain: ReplayFile['domain']
  frame: number
  groundTruth: Sample[]
  unfiltered: Sample[]
  filtered: Sample[]
}) {
  const wrap = useRef<HTMLDivElement>(null)
  const [plot, setPlot] = useState(280)

  useEffect(() => {
    const node = wrap.current
    if (!node) return
    const measure = () => {
      const available = Math.max(140, node.clientWidth - REPLAY_CHART_GUTTER)
      setPlot(Math.min(available, 512))
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(node)
    return () => observer.disconnect()
  }, [])

  const width = plot + REPLAY_CHART_GUTTER
  const height = plot + REPLAY_X_AXIS_HEIGHT + REPLAY_CHART_MARGIN.top + REPLAY_CHART_MARGIN.bottom
  const layers = [
    { key: 'groundTruth', points: groundTruth, ...SERIES.groundTruth },
    { key: 'unfiltered', points: unfiltered, ...SERIES.unfiltered },
    { key: 'filtered', points: filtered, ...SERIES.filtered },
  ]

  return (
    <div className="replay-plot" ref={wrap}>
      <ComposedChart width={width} height={height} margin={REPLAY_CHART_MARGIN}>
        <CartesianGrid stroke="#d2c8b6" />
        <XAxis
          type="number"
          dataKey="x"
          domain={domain.x}
          allowDataOverflow
          height={REPLAY_X_AXIS_HEIGHT}
          tickFormatter={(value: number) => value.toFixed(2)}
          label={{ value: 'X (m)', position: 'insideBottom', offset: 0 }}
        />
        <YAxis
          type="number"
          dataKey="y"
          domain={domain.y}
          allowDataOverflow
          width={REPLAY_Y_AXIS_WIDTH}
          tickFormatter={(value: number) => value.toFixed(2)}
          label={{ value: 'Y (m)', angle: -90, position: 'insideLeft' }}
        />
        <Tooltip formatter={(value) => [`${Number(value).toFixed(3)} m`, 'Y']} />
        {layers.flatMap((layer) =>
          runsUntil(layer.points, frame).map((run, index) => (
            <Line
              key={`${layer.key}-${run[0]?.frame ?? index}`}
              data={run}
              dataKey="y"
              name={layer.name}
              legendType={index === 0 ? 'line' : 'none'}
              stroke={layer.stroke}
              strokeDasharray={layer.dash}
              strokeWidth={2}
              dot={false}
              isAnimationActive={false}
              connectNulls={false}
            />
          )),
        )}
        {layers.map((layer) => {
          const head = headAt(layer.points, frame)
          if (!head) return null
          return (
            <Scatter
              key={`${layer.key}-head`}
              data={[head]}
              dataKey="y"
              fill={layer.stroke}
              legendType="none"
              isAnimationActive={false}
            />
          )
        })}
      </ComposedChart>
      <ul className="replay-legend">
        {layers.map((layer) => (
          <li key={layer.key}>
            <svg viewBox="0 0 36 8" aria-hidden="true">
              <line x1="0" y1="4" x2="36" y2="4" stroke={layer.stroke} strokeWidth="2" strokeDasharray={layer.dash} />
            </svg>
            {layer.name}
          </li>
        ))}
      </ul>
    </div>
  )
}
