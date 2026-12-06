import { useRef } from 'react'
import { SourceNote } from '../components/content/SourceNote.tsx'
import { PageShell, Section } from '../components/layout/PageShell.tsx'
import { StillFigure } from '../components/media/StillFigure.tsx'
import { MatchSandbox } from '../components/wind/MatchSandbox.tsx'
import { WindReplay } from '../components/wind/WindReplay.tsx'
import { STILLS } from '../lib/media.ts'
import { publicUrl, ROUTES } from '../lib/paths.ts'
import { usePublicJson } from '../lib/usePublicJson.ts'
import handheldPublished from '../../public/data/wind-handheld.json'

type WindCard = {
  priorDeg: number
  method: string
  complete: boolean
  reachedFrames: number
  viewCount: number
  positionRmseMm: number | null
  stoppedBeforeFirstPoseStep: boolean
}

type WindFile = {
  experimentId: string
  recording: string
  condition: string
  viewCount: number
  policy: string
  seed: number
  injectedFraction: number
  offsetPx: number
  coordinateFrame: string
  cards: WindCard[]
}

type Jump = {
  id: string
  recording: string
  startFrame: number
  endFrame: number
  label: string
  videoFps: number
  videoTimeS: number
  recordingTimeS: number
  preview: string
}

type HandheldFile = {
  metricNote: string
  previewClock: string
  segments: Array<{
    recording: string
    frames: string
    labels: string
    medianStepRotationDeg: Record<string, number>
    tracking: string
  }>
  jumps: Jump[]
}

function rmse(value: number | null): string {
  return value == null ? 'undefined' : value.toFixed(2)
}

function Clip({
  jump,
  caption,
}: {
  jump: Jump
  caption: string
}) {
  const video = useRef<HTMLVideoElement>(null)

  function jumpToSegment() {
    const node = video.current
    if (!node) return
    node.pause()
    node.currentTime = jump.videoTimeS
  }

  return (
    <figure className="video-frame">
      <video ref={video} controls preload="metadata" width={640} height={480} src={publicUrl(jump.preview)}>
        {jump.recording}
      </video>
      <figcaption>
        {caption}
        <button type="button" onClick={jumpToSegment}>
          Jump to f{jump.startFrame}
          {jump.endFrame === jump.startFrame + 1 ? `→${jump.endFrame}` : `–${jump.endFrame}`} ({jump.videoTimeS.toFixed(3)} s)
        </button>
      </figcaption>
    </figure>
  )
}

export function WindPage() {
  const wind = usePublicJson<WindFile>('data/wind-primary.json')
  const handheld = usePublicJson<HandheldFile>('data/wind-handheld.json')

  return (
    <PageShell
      route={ROUTES.wind}
      kicker="Wind experiments"
      title="Synthetic offsets, then real grass in the wind"
      lede="The reported synthetic case is one recording, one injection, and one policy. Filtering recovers the trajectory when the pose prior is the true relative pose. A half-degree or one-degree error in that prior stops the filtered run before the first pose step. Real clips are shown beside that result; they do not have an independent translation truth."
    >
      <Section id="explore" title="Explore the matches" wide>
        <p>
          The published injection shifts 65% of eligible matches by 3 px, seed 11, on{' '}
          <code>20260926_102608b</code>. The sketch below uses that recording’s frame 20 as
          the lawn and a separate set of illustrative points, so the arrows are easy to see.
          Its controls stay on this sketch. Formal RMSE is in the replay.
        </p>
        <MatchSandbox />
      </Section>
      <Section id="replay" title="Replay the experiment" wide>
        <p>
          One route, one injection, and one policy. The chart compares ground truth,
          unfiltered RGB-D VO, and <code>sobol-0218</code> on a shared equal-aspect XY scale.
          Changing the prior pauses playback and keeps the frame index. The result card is the
          full-path case, not the partial curve on screen.
        </p>
        <WindReplay>
        <div className="still-row">
          <figure className="video-frame">
            <video
              controls
              preload="metadata"
              width={800}
              height={480}
              src={publicUrl('media/simulation-demo.mp4')}
            >
              Published 0° synthetic trajectory animation, 121 frames.
            </video>
            <figcaption>
              Published 0° clip, H.264, 800×480, 10 fps, 121 frames, 12.10 s. Video frame i is
              experiment frame i. The experiment clock is 30 Hz, so the same index is 4.0 s of
              simulation time and 12.10 s of playback. This clip does not show the 0.5° or 1°
              prior, and the replay does not seek it.
            </figcaption>
          </figure>
          <figure className="still">
            <img
              src={publicUrl('media/simulation-trajectory.png')}
              alt="Static published figure of the 0 degree prior: ground truth, unfiltered, and filtered paths in XY and XZ."
            />
            <figcaption>
              Static published 0° figure. It is a trajectory drawing, not a per-frame
              retained/rejected match overlay. Those arrows are not in the exported frames, so
              they are not drawn on the replay.
            </figcaption>
          </figure>
        </div>
        </WindReplay>
        <SourceNote>
          Experiment <code>joint-8b97b9a71985</code>, condition primary, view count 121,
          policy <code>sobol-0218</code>, coordinate frame{' '}
          <code>{wind.data?.coordinateFrame ?? 'grassvio-simulation-world-frame-v1'}</code>.
          Ground truth is <code>truth/poses.csv</code>, checked against the presentation rows
          with condition <code>reference</code> and method <code>ground-truth</code>. Rows with
          view count 31 in the same case table are a different summary and are not shown.
        </SourceNote>
      </Section>
      <Section id="priors" title="Prior conditions">
        {wind.error ? <p className="source-note">{wind.error}</p> : null}
        {!wind.data && !wind.error ? <p className="source-note">Loading prior table…</p> : null}
        {wind.data ? (
          <div className="table-scroll">
            <table className="data-table">
              <caption>
                {wind.data.recording} / {wind.data.condition} / seed {wind.data.seed} /{' '}
                {wind.data.viewCount} frames. Injection {(wind.data.injectedFraction * 100).toFixed(0)}% at{' '}
                {wind.data.offsetPx} px. Position RMSE is millimeters; a blank cell was not computed.
              </caption>
              <thead>
                <tr>
                  <th scope="col">Prior</th>
                  <th scope="col">Method</th>
                  <th scope="col">Reached</th>
                  <th scope="col">Position RMSE (mm)</th>
                  <th scope="col">Status</th>
                </tr>
              </thead>
              <tbody>
                {wind.data.cards.map((card) => (
                  <tr key={`${card.priorDeg}-${card.method}`}>
                    <th scope="row">{card.priorDeg}°</th>
                    <td>{card.method === 'sobol-0218' ? 'filtered, sobol-0218' : 'unfiltered'}</td>
                    <td>
                      {card.reachedFrames}/{card.viewCount}
                    </td>
                    <td>{rmse(card.positionRmseMm)}</td>
                    <td>{card.stoppedBeforeFirstPoseStep ? 'Stopped before the first pose step' : 'Completed'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : null}
        <p>
          At a 0° prior, the true relative pose, unfiltered position RMSE is 468.61 mm and
          the filtered run finishes at 0.59 mm, both 121/121. At 0.5° and at 1°, unfiltered
          still finishes 121/121 with the same 468.61 mm. Filtered reaches only frame 0, so
          the full-path RMSE is undefined. The prior, not the lawn texture, is what stops the
          pose step.
        </p>
        <p>
          <a href={publicUrl('data/wind-primary.json')}>Download this table (JSON)</a>.
        </p>
      </Section>
      <Section id="real-recordings" title="Real recordings">
        <p>
          These previews are the full extracted clips, H.264, 640×480, 30 fps. The formal
          wind interval is named in each caption; the file is not trimmed to that interval.
          Jump uses the preview clock, frame / 30. That instant falls inside the same preview
          frame as the bag-clock offset recorded for the label.
        </p>
        {handheld.error ? <p className="source-note">{handheld.error} The clips and table below are the published copy.</p> : null}
        <p>{handheld.data?.metricNote ?? handheldPublished.metricNote}</p>
        <div className="still-row">
          <Clip
            jump={(handheld.data?.jumps ?? handheldPublished.jumps)[0]}
            caption="Tripod 20261106_084741, 415 frames, 13.83 s. L03 leaf base is the reviewed pair f126→127: 1 moving point and 10 static points with valid depth."
          />
          <Clip
            jump={(handheld.data?.jumps ?? handheldPublished.jumps)[1]}
            caption="Handheld 20261106_085224, 524 frames, 17.47 s. Reviewed visible-wind / stable-light segment: frames 95–209."
          />
        </div>
        <Clip
          jump={(handheld.data?.jumps ?? handheldPublished.jumps)[2]}
          caption="Handheld 20261106_085301, 432 frames, 14.40 s. Reviewed visible-wind / stable-light segment: frames 185–229."
        />
        <div className="table-scroll">
            <table className="data-table">
              <caption>
                Median step-rotation discrepancy versus gyro, degrees. Both segments
                completed tracking. Spatial does not reduce the discrepancy.
              </caption>
              <thead>
                <tr>
                  <th scope="col">Segment</th>
                  <th scope="col">off</th>
                  <th scope="col">spatial</th>
                  <th scope="col">residual</th>
                  <th scope="col">random</th>
                </tr>
              </thead>
              <tbody>
                {(handheld.data?.segments ?? handheldPublished.segments).map((segment) => (
                  <tr key={segment.recording}>
                    <th scope="row">
                      {segment.recording} f{segment.frames}
                    </th>
                    {(['off', 'spatial', 'residual', 'random'] as const).map((method) => (
                      <td key={method}>{segment.medianStepRotationDeg[method].toFixed(3)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        <figure className="still">
          <img
            src={publicUrl('media/trajectory-wind-085224.png')}
            alt="World-frame trajectory figure for the handheld wind recording 20261106_085224."
          />
          <figcaption>
            Static trajectory figure for <code>20261106_085224</code>. The IMU curve in
            this family of figures is RGB-D-assisted, not raw integration. Source:{' '}
            <code>out/presentation/world_frame/20261106_085224/trajectory_wind.png</code>.
            The footer of the file is left as published; the wind interval is frames 95–209.
          </figcaption>
        </figure>
        <StillFigure still={STILLS.windHandheld} />
        <SourceNote>
          Gyro table and L03 scores: <code>report/reliability_model.tex</code>. Labels:{' '}
          <code>data/recording_labels/segments.csv</code>.
        </SourceNote>
      </Section>
    </PageShell>
  )
}
