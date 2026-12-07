import { useState } from 'react'
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { signed } from '../../lib/format.ts'
import { publicUrl } from '../../lib/paths.ts'
import { usePublicJson } from '../../lib/usePublicJson.ts'

type ShadowFrame = {
  frame: number
  timeS: number
  image: string
  difference?: string
  meanGray: number
  regionMeanGray: number
}

type ShadowFile = {
  recording: string
  frameSize: [number, number]
  segment: {
    startFrame: number
    endFrame: number
    startS: number
    endS: number
    camera: string
    wind: string
    lighting: string
    cause: string
    reviewState: string
    evidence: string
  }
  labelBasis: string
  region: { x: number; y: number; width: number; height: number; definition: string }
  frames: ShadowFrame[]
  differenceNote: string
  brightness: {
    definition: string
    series: Array<{ frame: number; meanGray: number; regionMeanGray: number }>
  }
  exposureExample: { recording: string; startFrame: number; endFrame: number; cause: string; evidence: string }
}

export function MovingShadow() {
  const file = usePublicJson<ShadowFile>('data/lighting-real.json')
  const [index, setIndex] = useState(0)
  const [difference, setDifference] = useState(false)

  if (file.error) return <p className="source-note">{file.error}</p>
  if (!file.data) return <p className="source-note">Loading the moving-shadow frames…</p>

  const data = file.data
  const current = data.frames[index] ?? data.frames[0]
  const reference = data.frames[0]
  const showDifference = difference && current.difference != null
  const [width, height] = data.frameSize
  const region = data.region

  return (
    <div className="shadow-study">
      <div
        className="axis-switch"
        role="group"
        aria-label="Frame"
        onKeyDown={(event) => {
          if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return
          event.preventDefault()
          setIndex((value) => Math.min(data.frames.length - 1, Math.max(0, value + (event.key === 'ArrowRight' ? 1 : -1))))
        }}
      >
        {data.frames.map((frame, position) => (
          <button key={frame.frame} type="button" aria-pressed={position === index} onClick={() => setIndex(position)}>
            f{frame.frame}
          </button>
        ))}
        <button
          type="button"
          aria-pressed={showDifference}
          disabled={current.difference == null}
          onClick={() => setDifference((value) => !value)}
        >
          Difference from f{reference.frame}
        </button>
      </div>
      <div className="shadow-layout">
        <figure className="still shadow-figure">
          <div className="shadow-stage" style={{ aspectRatio: `${width} / ${height}` }}>
            <img
              src={publicUrl(showDifference && current.difference ? current.difference : current.image)}
              alt={
                showDifference
                  ? `Absolute gray difference between frame ${current.frame} and frame ${reference.frame} of ${data.recording}. The lower-left lawn is bright where the shadow changed it.`
                  : `Fixed-camera RGB frame ${current.frame} of ${data.recording}: a lawn with fallen leaves. The marked lower-left region is where the shadow passes.`
              }
              width={width}
              height={height}
            />
            <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
              <rect
                x={region.x * 100 + 0.6}
                y={region.y * 100}
                width={region.width * 100 - 0.6}
                height={region.height * 100 - 0.8}
              />
            </svg>
          </div>
          <figcaption>
            Moving shadow, real footage. {data.recording} f{current.frame}, {current.timeS.toFixed(3)} s.{' '}
            {showDifference ? `${data.differenceNote} ` : ''}
            The dashed box is the labeled region. {data.region.definition}
          </figcaption>
        </figure>
        <dl className="walk-readout shadow-readout" aria-live="polite">
          <div>
            <dt>Frame</dt>
            <dd>
              f{current.frame} of the f{data.segment.startFrame}–{data.segment.endFrame} segment
            </dd>
          </div>
          <div>
            <dt>Mean gray, marked region</dt>
            <dd>
              {current.regionMeanGray.toFixed(1)}
              {current.frame === reference.frame
                ? ''
                : ` (${signed(current.regionMeanGray - reference.regionMeanGray)} from f${reference.frame})`}
            </dd>
          </div>
          <div>
            <dt>Mean gray, whole frame</dt>
            <dd>
              {current.meanGray.toFixed(1)}
              {current.frame === reference.frame
                ? ''
                : ` (${signed(current.meanGray - reference.meanGray)} from f${reference.frame})`}
            </dd>
          </div>
          <div>
            <dt>Segment label</dt>
            <dd>
              Camera {data.segment.camera.replace('_', ' ')}, {data.segment.wind.replaceAll('_', ' ')}, lighting{' '}
              {data.segment.lighting} ({data.segment.cause.replace('_', ' ')}), {data.segment.reviewState}.
            </dd>
          </div>
        </dl>
      </div>
      <figure className="chart-card">
        <figcaption>Mean gray level by frame, {data.recording}</figcaption>
        <div className="chart-frame">
          <ResponsiveContainer width="100%" height={280}>
            <LineChart data={data.brightness.series} margin={{ top: 8, right: 12, left: 0, bottom: 16 }}>
              <CartesianGrid stroke="#e4dccb" />
              <XAxis
                type="number"
                dataKey="frame"
                domain={[0, data.brightness.series.length - 1]}
                tick={{ fill: '#4a453c', fontSize: 12 }}
                label={{ value: 'RGB frame', position: 'insideBottom', offset: -8 }}
              />
              <YAxis domain={['auto', 'auto']} width={44} tick={{ fill: '#4a453c', fontSize: 12 }} />
              <Tooltip
                labelFormatter={(value) => `f${String(value)}`}
                formatter={(value, name) => [Number(value).toFixed(1), name]}
              />
              <Legend verticalAlign="top" />
              <ReferenceArea
                x1={data.segment.startFrame}
                x2={data.segment.endFrame}
                fill="#c4a05a"
                fillOpacity={0.14}
                stroke="none"
              />
              {data.frames.map((frame) => (
                <ReferenceLine
                  key={frame.frame}
                  x={frame.frame}
                  stroke="#152940"
                  strokeDasharray="4 3"
                  strokeWidth={frame.frame === current.frame ? 2 : 1}
                />
              ))}
              <Line
                dataKey="regionMeanGray"
                name="Marked region"
                legendType="plainline"
                stroke="#b45c32"
                strokeWidth={2}
                dot={false}
                isAnimationActive={false}
              />
              <Line
                dataKey="meanGray"
                name="Whole frame"
                legendType="plainline"
                stroke="#1f2c21"
                strokeDasharray="6 4"
                strokeWidth={2}
                dot={false}
                isAnimationActive={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </figure>
      <p className="source-note">
        {data.brightness.definition} The shaded span is the labeled segment, f{data.segment.startFrame}–
        {data.segment.endFrame}. Dashed lines are f{data.frames.map((frame) => frame.frame).join(', f')}.{' '}
        {data.labelBasis} Reviewer’s note: “{data.segment.evidence}”
      </p>
      <p className="source-note">
        Not every brightness change is a shadow. {data.exposureExample.recording} f{data.exposureExample.startFrame}–
        {data.exposureExample.endFrame} is labeled {data.exposureExample.cause.replace('_', ' ')}: “
        {data.exposureExample.evidence}” Auto exposure is the likely cause there, not a confirmed one.{' '}
        <a href={publicUrl('data/lighting-real.json')}>Download the frame table (JSON)</a>.
      </p>
    </div>
  )
}
