import { useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  ErrorBar,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { signed } from '../../lib/format.ts'
import { METHODS, METHOD_STYLE, type MethodName } from '../../lib/methods.ts'
import { publicUrl } from '../../lib/paths.ts'
import { usePublicJson } from '../../lib/usePublicJson.ts'

type Photometric = {
  gain: number
  shadow_gain: number
  shadow_center: [number, number]
  shadow_radius: [number, number]
  shadow_softness: number
}

type DemoCondition = {
  id: string
  label: string
  image: string
  photometric: Photometric
  flags: string
  meanIntensityRatio: number
  changedFractionOfValidPixels: number
}

type SummaryRow = {
  scope: string
  condition: string
  method: MethodName
  pairs: number
  meanRepeatability: number
  meanPrecision: number
  meanSelectedPrecision: number
  precisionChange: number
  precisionChangeLow: number
  precisionChangeHigh: number
  poseAttempted: number
  poseReturned: number
  medianRotationErrorDeg: number | null
  medianTranslationErrorM: number | null
}

type ShareRow = {
  recording: string
  condition: string
  method: MethodName
  cleanShareInRegion: number
  conditionShareInRegion: number
}

type LightingFile = {
  kind: string
  motion: { xyz_m: number[]; rpy_deg: number[] }
  demo: { recording: string; sourceFrame: number; source: string; conditions: DemoCondition[]; note: string }
  evaluation: {
    recordings: string[]
    sourceFrames: Record<string, number[]>
    pairsPerRecording: number
    conditions: Array<{ id: string; label: string }>
    bootstrap: { draws: number; unit: string }
    verification: Record<string, { shared_files_per_condition: number }>
    summary: SummaryRow[]
    detectionShare: ShareRow[]
    command: string
  }
  limits: string[]
}

const POOLED = 'pooled'

const SHORT: Record<string, string> = {
  global_dimming: 'Global dimming',
  soft_shadow: 'Soft shadow',
  hard_shadow: 'Hard shadow',
}

const TICK: Record<string, string> = { ...SHORT, global_dimming: 'Dimming' }
const TICK_STEP = 20

function points(value: number): string {
  return signed(value * 100)
}

function settings(condition: DemoCondition): string {
  const p = condition.photometric
  if (p.shadow_gain !== 1) {
    return `Shadow gain ${p.shadow_gain.toFixed(2)} inside an ellipse centred at (${p.shadow_center.join(', ')}) of the frame, radii (${p.shadow_radius.join(', ')}), ${p.shadow_softness === 0 ? 'hard edge' : `edge softness ${p.shadow_softness.toFixed(2)}`}.`
  }
  if (p.gain !== 1) return `Gain ${p.gain.toFixed(2)} on every valid pixel.`
  return 'No photometric change. This is the geometric warp alone.'
}

export function LightingChanges() {
  const file = usePublicJson<LightingFile>('data/lighting-eval.json')
  const [index, setIndex] = useState(0)

  if (file.error) return <p className="source-note">{file.error}</p>
  if (!file.data) return <p className="source-note">Loading the lighting conditions…</p>

  const data = file.data
  const demo = data.demo
  const current = demo.conditions[index] ?? demo.conditions[0]
  const evaluation = data.evaluation
  const changed = evaluation.conditions.filter((condition) => condition.id !== 'clean')
  const row = (scope: string, condition: string, method: MethodName) =>
    evaluation.summary.find((item) => item.scope === scope && item.condition === condition && item.method === method)
  const lows = evaluation.summary.map((item) => item.precisionChangeLow * 100)
  const highs = evaluation.summary.map((item) => item.precisionChangeHigh * 100)
  const domain: [number, number] = [
    Math.floor(Math.min(...lows) / TICK_STEP) * TICK_STEP,
    Math.ceil(Math.max(...highs, 1) / 5) * 5,
  ]
  const total = evaluation.recordings.length * evaluation.pairsPerRecording
  const posed = METHODS.filter((method) =>
    evaluation.conditions.every((condition) => {
      const item = row(POOLED, condition.id, method)
      return item != null && item.poseReturned === item.poseAttempted
    }),
  )
  const unposed = METHODS.filter((method) =>
    evaluation.conditions.every((condition) => row(POOLED, condition.id, method)?.poseReturned === 0),
  )
  const names = (list: readonly MethodName[]) =>
    new Intl.ListFormat('en', { style: 'long', type: 'conjunction' }).format(
      list.map((method) => METHOD_STYLE[method].label),
    )
  const rotation = (condition: string, method: MethodName) => row(POOLED, condition, method)?.medianRotationErrorDeg
  const last = evaluation.conditions.at(-1)
  const shadowed = changed.filter((condition) =>
    evaluation.detectionShare.some((share) => share.condition === condition.id),
  )
  const orbShares = evaluation.detectionShare.filter((share) => share.method === 'orb')
  const steady = [...orbShares].sort((a, b) => b.conditionShareInRegion - a.conditionShareInRegion)[0]
  const dimming = evaluation.recordings
    .map((recording) => row(recording, 'global_dimming', 'orb')?.precisionChange ?? 0)
    .reduce((worst, value) => (Math.abs(value) > Math.abs(worst) ? value : worst), 0)

  return (
    <div className="lighting">
      <div
        className="axis-switch"
        role="group"
        aria-label="Lighting condition"
        onKeyDown={(event) => {
          if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return
          event.preventDefault()
          setIndex((value) =>
            Math.min(demo.conditions.length - 1, Math.max(0, value + (event.key === 'ArrowRight' ? 1 : -1))),
          )
        }}
      >
        {demo.conditions.map((condition, position) => (
          <button key={condition.id} type="button" aria-pressed={position === index} onClick={() => setIndex(position)}>
            {condition.label}
          </button>
        ))}
      </div>
      <div className="lighting-pair">
        <figure className="still">
          <img
            src={publicUrl(demo.source)}
            alt={`Source RGB frame ${demo.sourceFrame} of ${demo.recording}, a sunlit lawn. It is the same in every condition.`}
            width={640}
            height={480}
          />
          <figcaption>
            Source frame, {demo.recording} f{demo.sourceFrame}. Unchanged in every condition.
          </figcaption>
        </figure>
        <figure className="still">
          <img
            src={publicUrl(current.image)}
            alt={`Simulated target frame for ${current.label.toLowerCase()}: the source lawn warped to the second camera pose. ${settings(current)}`}
            width={640}
            height={480}
          />
          <figcaption aria-live="polite">
            Controlled photometric perturbation: {current.label}. {settings(current)}
          </figcaption>
        </figure>
      </div>
      <dl className="walk-readout" aria-live="polite">
        <div>
          <dt>Camera motion, same in every condition</dt>
          <dd>
            Translation ({data.motion.xyz_m.join(', ')}) m, rotation ({data.motion.rpy_deg.join(', ')})°.
          </dd>
        </div>
        <div>
          <dt>Simulator flags</dt>
          <dd>{current.flags === '' ? 'none' : <code>{current.flags}</code>}</dd>
        </div>
        <div>
          <dt>Mean intensity against clean, this recording’s {evaluation.pairsPerRecording} targets</dt>
          <dd>
            {(current.meanIntensityRatio * 100).toFixed(1)}%, with{' '}
            {(current.changedFractionOfValidPixels * 100).toFixed(1)}% of valid pixels changed.
          </dd>
        </div>
      </dl>
      <p className="source-note">
        {demo.note} Source image, depth, valid mask, camera pose, and homography are byte-identical across the
        four conditions; the export checks {Object.values(evaluation.verification)[0]?.shared_files_per_condition}{' '}
        shared files per condition on each recording. Black corners are outside the warp and are not recoloured.
      </p>

      <h3>Does the lighting change move the descriptors?</h3>
      <p>
        {data.kind} {evaluation.recordings.length} recordings × {evaluation.pairsPerRecording} evenly spaced
        source frames, {total} pairs per condition. Each bar is the mean change in raw match precision against
        the clean target of the same source frame, in percentage points. Whiskers are a 95% interval from
        resampling source frames inside each recording. In every group the bars run ORB, SIFT, HOG, BFM from
        left to right.
      </p>
      <ul className="method-key" aria-label="Bars in each group, left to right">
        {METHODS.map((method) => (
          <li key={method}>
            <span style={{ background: METHOD_STYLE[method].stroke }} aria-hidden="true" />
            {METHOD_STYLE[method].label}
          </li>
        ))}
      </ul>
      <div className="motion-grid">
        {evaluation.recordings.map((recording) => (
          <ChangeChart
            key={recording}
            title={`${recording}, ${evaluation.pairsPerRecording} pairs`}
            rows={changed.map((condition) => ({ condition, items: METHODS.map((method) => row(recording, condition.id, method)) }))}
            domain={domain}
          />
        ))}
      </div>
      <ChangeChart
        title={`Pooled, ${total} pairs`}
        rows={changed.map((condition) => ({ condition, items: METHODS.map((method) => row(POOLED, condition.id, method)) }))}
        domain={domain}
      />
      <div className="table-scroll">
        <table className="data-table">
          <caption>Pooled change in raw precision, points (95% interval)</caption>
          <thead>
            <tr>
              <th scope="col">Condition</th>
              {METHODS.map((method) => (
                <th key={method} scope="col">
                  {METHOD_STYLE[method].label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {changed.map((condition) => (
              <tr key={condition.id}>
                <th scope="row">{condition.label}</th>
                {METHODS.map((method) => {
                  const item = row(POOLED, condition.id, method)
                  return (
                    <td key={method}>
                      {item
                        ? `${points(item.precisionChange)} (${points(item.precisionChangeLow)} to ${points(item.precisionChangeHigh)})`
                        : '—'}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="source-note">
        Change against the clean target of the same source frame. n = {total} pairs per cell.
      </p>
      <p>
        The pooled ORB bar hides a split between recordings. The table below is the share of ORB’s target
        keypoints inside the shadowed region. Under a local shadow that share falls, and raw precision falls
        too. On {steady?.recording} the share stays high and the precision change stays small. Global dimming
        darkens every pixel alike and moves ORB by at most {points(dimming)} points on any recording. Keypoints
        are detected again on each target, and the 500-corner cap is left unchanged. A change in where the
        detections land is one possible explanation of the precision drop.
      </p>
      <div className="table-scroll">
        <table className="data-table">
          <caption>ORB detections inside the shadowed region</caption>
          <thead>
            <tr>
              <th scope="col">Recording</th>
              {shadowed.flatMap((condition) => [
                  <th key={`${condition.id}-share`} scope="col">
                    {SHORT[condition.id] ?? condition.label}: share inside
                  </th>,
                  <th key={`${condition.id}-change`} scope="col">
                    Precision change
                  </th>,
                ])}
            </tr>
          </thead>
          <tbody>
            {evaluation.recordings.map((recording) => (
              <tr key={recording}>
                <th scope="row">{recording}</th>
                {shadowed.flatMap((condition) => {
                    const share = orbShares.find(
                      (item) => item.recording === recording && item.condition === condition.id,
                    )
                    const item = row(recording, condition.id, 'orb')
                    return [
                      <td key={`${condition.id}-share`}>
                        {share
                          ? `${(share.cleanShareInRegion * 100).toFixed(1)}% → ${(share.conditionShareInRegion * 100).toFixed(1)}%`
                          : '—'}
                      </td>,
                      <td key={`${condition.id}-change`}>{item ? points(item.precisionChange) : '—'}</td>,
                    ]
                  })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="source-note">
        Share of target detections inside the region, clean → shadowed, beside the change in raw precision. The
        region is where the shadow removes more than half of its full depth.
      </p>
      <div className="table-scroll">
        <table className="data-table">
          <caption>Pose returned / attempted, pooled</caption>
          <thead>
            <tr>
              <th scope="col">Method</th>
              {evaluation.conditions.map((condition) => (
                <th key={condition.id} scope="col">
                  {condition.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {METHODS.map((method) => (
              <tr key={method}>
                <th scope="row">{METHOD_STYLE[method].label}</th>
                {evaluation.conditions.map((condition) => {
                  const item = row(POOLED, condition.id, method)
                  return (
                    <td key={condition.id}>
                      {item
                        ? `${item.poseReturned}/${item.poseAttempted}${item.medianRotationErrorDeg == null ? ' · no pose' : ` · ${item.medianRotationErrorDeg.toFixed(3)}°`}`
                        : '—'}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="source-note">
        The angle is the median rotation error on the returned poses. A pair with no pose is left out of it.
      </p>
      <p>
        For {names(posed)}, selected precision stays above 99% in every condition. Selected precision is the
        match diagnostic after the ratio test and homography RANSAC: among the pairs those two steps keep, the
        share that lands on the true point.
      </p>
      <p>
        PnP-RANSAC uses the matches that passed the ratio test. It reports pose success and rotation error from
        that set. {names(posed)} return a pose on every pair in all four conditions.{' '}
        {unposed.length > 0
          ? `${names(unposed)} returns a pose on 0 of ${total} pairs in every condition, clean included. On this combined motion the failure is already there before the lighting change is added. `
          : ''}
        Pose success is the same in all four conditions.
        {last && rotation('clean', 'orb') != null && rotation(last.id, 'orb') != null
          ? ` ORB’s median rotation error goes from ${rotation('clean', 'orb')?.toFixed(3)}° on the clean target to ${rotation(last.id, 'orb')?.toFixed(3)}° under the ${(SHORT[last.id] ?? last.label).toLowerCase()}, and SIFT stays at ${rotation('clean', 'sift')?.toFixed(3)}° and ${rotation(last.id, 'sift')?.toFixed(3)}°.`
          : ''}
      </p>
      <details className="reader-details">
        <summary>Per-recording numbers and limits</summary>
        <div className="table-scroll">
          <table className="data-table">
            <caption>Per-recording numbers, {evaluation.pairsPerRecording} pairs per row</caption>
            <thead>
              <tr>
                <th scope="col">Recording</th>
                <th scope="col">Condition</th>
                <th scope="col">Method</th>
                <th scope="col">Precision</th>
                <th scope="col">Change</th>
                <th scope="col">95% interval</th>
                <th scope="col">Repeatability</th>
                <th scope="col">Pose</th>
              </tr>
            </thead>
            <tbody>
              {evaluation.summary
                .filter((item) => item.scope !== POOLED)
                .map((item) => (
                  <tr key={`${item.scope}-${item.condition}-${item.method}`}>
                    <th scope="row">{item.scope}</th>
                    <td>{evaluation.conditions.find((condition) => condition.id === item.condition)?.label}</td>
                    <td>{METHOD_STYLE[item.method].label}</td>
                    <td>{(item.meanPrecision * 100).toFixed(1)}%</td>
                    <td>{item.condition === 'clean' ? '—' : points(item.precisionChange)}</td>
                    <td>
                      {item.condition === 'clean'
                        ? '—'
                        : `${points(item.precisionChangeLow)} to ${points(item.precisionChangeHigh)}`}
                    </td>
                    <td>{(item.meanRepeatability * 100).toFixed(1)}%</td>
                    <td>
                      {item.poseReturned}/{item.poseAttempted}
                    </td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
        <ul className="check-list">
          {data.limits.map((limit) => (
            <li key={limit}>{limit}</li>
          ))}
        </ul>
        <p>
          Source frames:{' '}
          {evaluation.recordings.map((recording) => `${recording} f${evaluation.sourceFrames[recording]?.join(', f')}`).join('; ')}
          . Rerun with <code>{evaluation.command}</code>.
        </p>
      </details>
      <p>
        <a href={publicUrl('data/lighting-eval-pairs.csv')}>Download the per-pair table (CSV)</a>
        {' · '}
        <a href={publicUrl('data/lighting-eval.json')}>settings, checks, and summary (JSON)</a>
      </p>
    </div>
  )
}

function ChangeChart({
  title,
  rows,
  domain,
}: {
  title: string
  rows: Array<{ condition: { id: string; label: string }; items: Array<SummaryRow | undefined> }>
  domain: [number, number]
}) {
  const ticks: number[] = []
  for (let tick = domain[0]; tick <= 0; tick += TICK_STEP) ticks.push(tick)
  const data = rows.map(({ condition, items }) => {
    const point: Record<string, string | number | [number, number]> = {
      condition: TICK[condition.id] ?? condition.label,
    }
    for (const item of items) {
      if (!item) continue
      point[item.method] = item.precisionChange * 100
      point[`${item.method}Interval`] = [
        (item.precisionChange - item.precisionChangeLow) * 100,
        (item.precisionChangeHigh - item.precisionChange) * 100,
      ]
    }
    return point
  })
  return (
    <figure className="chart-card">
      <figcaption>{title}</figcaption>
      <div className="chart-frame">
        <ResponsiveContainer width="100%" height={280}>
          <BarChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
            <CartesianGrid stroke="#e4dccb" vertical={false} />
            <XAxis dataKey="condition" tick={{ fill: '#4a453c', fontSize: 12 }} interval={0} />
            <YAxis
              domain={domain}
              ticks={ticks}
              width={48}
              tick={{ fill: '#4a453c', fontSize: 12 }}
              tickFormatter={(value) => signed(Number(value), 0)}
            />
            <Tooltip
              formatter={(value, name) => [
                `${signed(Number(value))} points`,
                METHOD_STYLE[String(name) as MethodName]?.label ?? name,
              ]}
            />
            <ReferenceLine y={0} stroke="#1b1814" />
            {METHODS.map((method) => (
              <Bar key={method} dataKey={method} name={method} fill={METHOD_STYLE[method].stroke} isAnimationActive={false}>
                <ErrorBar dataKey={`${method}Interval`} width={3} strokeWidth={1.2} stroke="#1b1814" />
              </Bar>
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
    </figure>
  )
}
