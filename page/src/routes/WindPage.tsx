import { useRef } from 'react'
import { SourceNote } from '../components/content/SourceNote.tsx'
import { PageShell, Section } from '../components/layout/PageShell.tsx'
import { StillFigure } from '../components/media/StillFigure.tsx'
import { FilterConditions } from '../components/wind/FilterConditions.tsx'
import { MatchSandbox } from '../components/wind/MatchSandbox.tsx'
import { WindReplay } from '../components/wind/WindReplay.tsx'
import { STILLS } from '../lib/media.ts'
import { Link } from 'react-router-dom'
import { publicUrl, ROUTES, sectionPath } from '../lib/paths.ts'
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
  return value == null ? 'not computed' : value.toFixed(2)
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
    <figure className="video-frame wind-media-card">
      <video ref={video} controls preload="metadata" width={640} height={480} src={publicUrl(jump.preview)}>
        {jump.recording}
      </video>
      <figcaption>
        <p>{caption}</p>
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
      className="wind-page"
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
          One known route, with synthetic match offsets added on top. Coordinates are the
          simulation world frame, in meters. The chart compares
          ground truth, unfiltered RGB-D VO, and the filtered run. Changing the prior pauses
          playback and keeps the current frame.
        </p>
        <WindReplay />
        <div className="recorded-replay">
          <h3>Recorded 0° replay</h3>
          <p>
            These two files show only the 0° result. The video plays on its own and does not
            follow the prior buttons above.
          </p>
          <div className="wind-media-grid replay-media">
            <figure className="video-frame wind-media-card">
              <video
                controls
                preload="metadata"
                width={800}
                height={480}
                src={publicUrl('media/simulation-demo.mp4')}
              >
                Published 0° synthetic trajectory animation, 121 frames.
              </video>
              <figcaption>The published 0° animation of this route.</figcaption>
            </figure>
            <figure className="still wind-media-card">
              <img
                src={publicUrl('media/simulation-trajectory.png')}
                alt="Static published figure of the 0 degree prior: ground truth, unfiltered, and filtered paths in XY and XZ."
              />
              <figcaption>
                Static 0° drawing of the same three paths. It stays on the page if the
                interactive chart does not load.
              </figcaption>
            </figure>
          </div>
          <details className="reader-details">
            <summary>Clocks and data files</summary>
            <p>
              The animation is 121 frames at 10 fps, 12.10 s long. Video frame i is experiment
              frame i. The experiment clock is 30 Hz, so frame 120 is 4.0 s of simulation time.
              The 0.5° and 1° priors are not in this video.
            </p>
            <p>
              <a href={publicUrl('data/wind-replay.json')}>Frame table</a>
              {' · '}
              <a href={publicUrl('data/wind-primary.json')}>Prior table</a>
              {' · '}
              <a href={publicUrl('data/wind-replay.csv')}>Frame table (CSV)</a>
            </p>
          </details>
        </div>
      </Section>
      <Section id="filter-conditions" title="When does filtering help?" wide>
        <p>
          The replay is one recording and one kind of offset. The table repeats it on three
          recordings and adds a second kind. Every run is 121 frames with a 0° prior, which
          is the true relative pose from the simulated route. Switch the filter to compare
          each one against the unfiltered run.
        </p>
        <FilterConditions />
        <p>
          On the primary offsets the selected filter brings the unfiltered error from 468.61,
          148.02, and 446.14 mm down to 0.59, 0.55, and 0.34 mm. On the scattered offsets it
          keeps about 2% of the matches and stops at frame 0 on all three recordings, while
          the unfiltered run finishes at 40 to 47 mm. The earlier score does the reverse: it
          finishes the scattered runs under 1 mm and leaves the primary runs no better than
          unfiltered. Neither filter helps on both kinds of offset, even with a true prior.
        </p>
        <p>
          <Link to={sectionPath(ROUTES.wind, 'priors')}>What a wrong prior does to the selected filter</Link>
          {' · '}
          <Link to={sectionPath(ROUTES.discussion, 'random-baseline')}>The same filters against a random baseline</Link>
        </p>
      </Section>
      <Section id="priors" title="Prior conditions" wide>
        {wind.error ? <p className="source-note">{wind.error}</p> : null}
        {!wind.data && !wind.error ? <p className="source-note">Loading prior table…</p> : null}
        {wind.data ? (
          <div className="table-scroll">
            <table className="data-table wind-prior-table">
              <caption>
                {wind.data.recording} / {wind.data.condition} / seed {wind.data.seed} /{' '}
                {wind.data.viewCount} frames. Injection {(wind.data.injectedFraction * 100).toFixed(0)}% at{' '}
                {wind.data.offsetPx} px. Full-path position RMSE is in millimeters.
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
          the full-path RMSE was not computed. The prior, not the lawn texture, is what stops the
          pose step.
        </p>
        <p>
          <a href={publicUrl('data/wind-primary.json')}>Download this table (JSON)</a>.
        </p>
      </Section>
      <Section id="real-recordings" title="Real recordings" wide>
        <p>
          These previews are the full extracted clips, H.264, 640×480, 30 fps. The formal
          wind interval is named in each caption; the file is not trimmed to that interval.
          Jump uses the preview clock, frame / 30. That instant falls inside the same preview
          frame as the bag-clock offset recorded for the label.
        </p>
        {handheld.error ? <p className="source-note">{handheld.error} The clips and table below are the published copy.</p> : null}
        <p>{handheld.data?.metricNote ?? handheldPublished.metricNote}</p>
        <div className="wind-media-grid wind-clips">
          <Clip
            jump={(handheld.data?.jumps ?? handheldPublished.jumps)[0]}
            caption="Tripod 20261106_084741, 415 frames, 13.83 s. L03 leaf base is the reviewed pair f126→127: 1 moving point and 10 static points with valid depth."
          />
          <Clip
            jump={(handheld.data?.jumps ?? handheldPublished.jumps)[1]}
            caption="Handheld 20261106_085224, 524 frames, 17.47 s. Reviewed visible-wind / stable-light segment: frames 95–209."
          />
          <Clip
            jump={(handheld.data?.jumps ?? handheldPublished.jumps)[2]}
            caption="Handheld 20261106_085301, 432 frames, 14.40 s. Reviewed visible-wind / stable-light segment: frames 185–229."
          />
        </div>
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
        <div className="wind-media-grid wind-evidence">
          <figure className="still wind-media-card">
            <img
              src={publicUrl('media/trajectory-wind-085224.png')}
              alt="World-frame trajectory figure for the handheld wind recording 20261106_085224."
              width={1984}
              height={928}
            />
            <figcaption>
              Static trajectory figure for 20261106_085224. The IMU curve is RGB-D-assisted,
              not raw integration. The footer of the file is left as published; the wind
              interval is frames 95–209.
            </figcaption>
          </figure>
          <StillFigure still={STILLS.windHandheld} className="wind-media-card" />
        </div>
        <SourceNote>
          <a href={publicUrl('docs/reliability_model.pdf')}>Reliability model report</a>
          {' · '}
          <a href={publicUrl('data/wind-handheld.json')}>Handheld gyro table</a>
        </SourceNote>
      </Section>
    </PageShell>
  )
}
