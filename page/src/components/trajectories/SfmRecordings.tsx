import { useEffect, useRef, useState } from 'react'
import { CartesianGrid, ComposedChart, Line, ReferenceLine, Scatter, XAxis, YAxis } from 'recharts'
import { usePublicJson } from '../../lib/usePublicJson.ts'

type Sample = { frame: number; timestampNs: string; x: number; y: number; z: number }
type Recording = {
  id: string
  color: string
  coordinateFrame: string
  origin: string
  yaw: string
  groundDefined: boolean
  anchorFrame: number
  anchorTimestampNs: string
  registered: number
  firstFrame: number
  lastFrame: number
  scaleMPerUnit: number
  gravity: string
  samples: Sample[]
}
type RecordingFile = {
  note: string
  recordings: Recording[]
}

type Plane = 'xy' | 'xz'

const PLANES: Record<Plane, { h: 'x' | 'z'; v: 'y' | 'z'; hLabel: string; vLabel: string; title: string }> = {
  xy: { h: 'x', v: 'y', hLabel: 'X (m)', vLabel: 'Y (m)', title: 'Top view, XY' },
  xz: { h: 'x', v: 'z', hLabel: 'X (m)', vLabel: 'Z (m)', title: 'Side view, XZ' },
}

export function SfmRecordings() {
  const file = usePublicJson<RecordingFile>('data/sfm-recordings.json')
  if (file.error) return <p>{file.error}</p>
  if (!file.data) return <p>Loading the SfM recordings.</p>
  return <RecordingCharts data={file.data} />
}

function RecordingCharts({ data }: { data: RecordingFile }) {
  const [visible, setVisible] = useState<Record<string, boolean>>(() =>
    Object.fromEntries(data.recordings.map((recording) => [recording.id, true])),
  )
  const [mode, setMode] = useState<'own' | 'relative'>('own')
  const [plane, setPlane] = useState<Plane>('xy')
  const shown = data.recordings.filter((recording) => visible[recording.id])
  return (
    <div className="walk">
      <div className="walk-controls" role="group" aria-label="SfM recordings">
        {data.recordings.map((recording) => (
          <button
            key={recording.id}
            type="button"
            aria-pressed={visible[recording.id]}
            onClick={() => setVisible((current) => ({ ...current, [recording.id]: !current[recording.id] }))}
          >
            {recording.id}
          </button>
        ))}
      </div>
      <div className="walk-controls" role="group" aria-label="Frame comparison">
        <button type="button" aria-pressed={mode === 'own'} onClick={() => setMode('own')}>
          Each frame
        </button>
        <button type="button" aria-pressed={mode === 'relative'} onClick={() => setMode('relative')}>
          Anchor-relative
        </button>
        {(Object.keys(PLANES) as Plane[]).map((id) => (
          <button key={id} type="button" aria-pressed={plane === id} onClick={() => setPlane(id)}>
            {PLANES[id].title}
          </button>
        ))}
      </div>
      <p className="pair-scale" data-mode={mode} data-plane={plane}>
        {mode === 'own'
          ? 'Each panel keeps that recording’s own origin and heading.'
          : 'Each anchor is drawn at the origin. Heading stays that camera’s own horizontal heading. This is not one lawn.'}{' '}
        {PLANES[plane].title}. Registered views are joined in time. Missing frames are omitted, not stored as zero.
      </p>
      {mode === 'own' ? (
        <div className="sfm-own">
          {shown.map((recording) => (
            <RecordingPanel key={recording.id} recording={recording} plane={plane} relative={false} />
          ))}
        </div>
      ) : (
        <Overlay recordings={shown} plane={plane} />
      )}
      <ul className="walk-legend">
        {data.recordings.map((recording) => (
          <li key={recording.id}>
            <svg viewBox="0 0 36 8" aria-hidden="true">
              <line x1="0" y1="4" x2="36" y2="4" stroke={recording.color} strokeWidth="2" />
            </svg>
            {recording.id}
            {visible[recording.id] ? '' : ' (hidden)'}
          </li>
        ))}
      </ul>
      {shown.map((recording) => (
        <p key={recording.id}>
          <strong>{recording.id}.</strong> {recording.registered} registered views, f{recording.firstFrame} to f
          {recording.lastFrame}. Anchor f{recording.anchorFrame}, timestamp <code>{recording.anchorTimestampNs}</code>.
          Scale {recording.scaleMPerUnit.toFixed(4)} m/unit, applied once. {recording.origin} {recording.yaw}{' '}
          {recording.gravity}
        </p>
      ))}
      <p>{data.note}</p>
    </div>
  )
}

function placed(recording: Recording, relative: boolean): Sample[] {
  if (!relative) return recording.samples
  const anchor = recording.samples.find((sample) => sample.frame === recording.anchorFrame) ?? recording.samples[0]
  if (!anchor) return recording.samples
  return recording.samples.map((sample) => ({
    ...sample,
    x: sample.x - anchor.x,
    y: sample.y - anchor.y,
    z: sample.z - anchor.z,
  }))
}

function RecordingPanel({
  recording,
  plane,
  relative,
}: {
  recording: Recording
  plane: Plane
  relative: boolean
}) {
  const samples = placed(recording, relative)
  return (
    <figure className="pair-chart">
      <figcaption>
        {recording.id}. {recording.coordinateFrame}. {relative ? 'Anchor at the origin.' : recording.origin}
      </figcaption>
      <PlanePlot series={[{ recording, samples }]} plane={plane} ground={recording.groundDefined && !relative} />
    </figure>
  )
}

function Overlay({ recordings, plane }: { recordings: Recording[]; plane: Plane }) {
  return (
    <figure className="pair-chart">
      <figcaption>Anchor-relative {PLANES[plane].title}. One meter has the same length on both axes.</figcaption>
      <PlanePlot
        series={recordings.map((recording) => ({ recording, samples: placed(recording, true) }))}
        plane={plane}
        ground={false}
      />
    </figure>
  )
}

function PlanePlot({
  series,
  plane,
  ground,
}: {
  series: Array<{ recording: Recording; samples: Sample[] }>
  plane: Plane
  ground: boolean
}) {
  const spec = PLANES[plane]
  const { ref, width } = useBoxWidth()
  const vertical = series.flatMap((item) => item.samples.map((sample) => sample[spec.v]))
  const domain = equalDomain(
    extent(series.flatMap((item) => item.samples.map((sample) => sample[spec.h]))),
    extent(ground && plane === 'xz' ? [...vertical, 0] : vertical),
  )
  const plot = Math.max(80, width - 56)
  return (
    <div className="walk-plot" ref={ref} data-plane={plane}>
      {width > 0 ? (
        <ComposedChart width={width} height={plot + 48} margin={{ top: 12, right: 8, bottom: 36, left: 0 }}>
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
            width={48}
            tickFormatter={(value: number) => value.toFixed(1)}
            label={{ value: spec.vLabel, angle: -90, position: 'insideLeft' }}
          />
          {ground && plane === 'xz' ? <ReferenceLine y={0} stroke="#6b6256" strokeDasharray="4 4" /> : null}
          {series.map((item) => (
            <Line
              key={item.recording.id}
              data={item.samples}
              dataKey={spec.v}
              stroke={item.recording.color}
              strokeWidth={2}
              dot={false}
              isAnimationActive={false}
              connectNulls={false}
              legendType="none"
            />
          ))}
          {series.map((item) => {
            const anchor = item.samples.find((sample) => sample.frame === item.recording.anchorFrame)
            if (!anchor) return null
            return (
              <Scatter
                key={`${item.recording.id}-anchor`}
                data={[anchor]}
                dataKey={spec.v}
                fill={item.recording.color}
                isAnimationActive={false}
                legendType="none"
              />
            )
          })}
        </ComposedChart>
      ) : null}
    </div>
  )
}

function extent(values: number[]): [number, number] {
  if (values.length === 0) return [-1, 1]
  return [Math.min(...values), Math.max(...values)]
}

function equalDomain(horizontal: [number, number], vertical: [number, number]) {
  const span = Math.max(horizontal[1] - horizontal[0], vertical[1] - vertical[0], 0.2)
  const size = span * 1.08
  const center = (range: [number, number]): [number, number] => {
    const mid = (range[0] + range[1]) / 2
    return [mid - size / 2, mid + size / 2]
  }
  return { h: center(horizontal), v: center(vertical) }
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
