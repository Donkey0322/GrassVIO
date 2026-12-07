import { publicUrl } from '../../lib/paths.ts'
import { usePublicJson } from '../../lib/usePublicJson.ts'

type Counts = Record<string, number>

type IndexFile = {
  recordings: number
  captureDays: Array<{ day: string; recordings: number }>
  segments: number
  recordingsWithSegments: number
  counts: { camera: Counts; wind: Counts; lighting: Counts; lightingCause: Counts; reviewState: Counts }
  note: string
  recordingRows: Array<{
    recording: string
    durationS: number
    rgbFrames: number
    camera: string
    wind: string
    lighting: string
    streams: string[]
    segments: number
    reviewState: string
  }>
}

const GROUPS = [
  ['camera', 'Camera'],
  ['wind', 'Wind'],
  ['lighting', 'Lighting'],
  ['reviewState', 'Review state'],
] as const

function plain(value: string): string {
  return value.replaceAll('_', ' ')
}

function values(counts: Counts): string {
  return Object.entries(counts)
    .map(([value, count]) => `${plain(value)} ${count}`)
    .join(' · ')
}

function day(value: string): string {
  return `${value.slice(0, 4)}-${value.slice(4, 6)}-${value.slice(6, 8)}`
}

export function DatasetIndex() {
  const file = usePublicJson<IndexFile>('data/dataset-index.json')
  if (file.error) return <p className="source-note">{file.error}</p>
  if (!file.data) return <p className="source-note">Loading the dataset index…</p>
  const data = file.data

  return (
    <div className="dataset-index">
      <dl className="index-totals">
        <div>
          <dt>Recordings</dt>
          <dd>{data.recordings}</dd>
        </div>
        <div>
          <dt>Capture days</dt>
          <dd>{data.captureDays.length}</dd>
        </div>
        <div>
          <dt>Labeled segments</dt>
          <dd>{data.segments}</dd>
        </div>
        <div>
          <dt>Visible-wind segments</dt>
          <dd>{data.counts.wind.visible_wind ?? 0}</dd>
        </div>
        <div>
          <dt>Changing-light segments</dt>
          <dd>{data.counts.lighting.changing ?? 0}</dd>
        </div>
      </dl>
      <h3>Segment labels</h3>
      <dl className="index-groups">
        {GROUPS.map(([key, label]) => (
          <div key={key}>
            <dt>{label}</dt>
            <dd>{values(data.counts[key])}</dd>
          </div>
        ))}
        <div>
          <dt>Cause, changing light only</dt>
          <dd>{values(data.counts.lightingCause)}</dd>
        </div>
      </dl>
      <p className="source-note">
        Counts are out of {data.segments} segments on {data.recordingsWithSegments} recordings. {data.note}
      </p>
      <div className="table-scroll">
        <table className="data-table index-days">
          <caption>Recordings per capture day</caption>
          <thead>
            <tr>
              <th scope="col">Day</th>
              <th scope="col">Recordings</th>
            </tr>
          </thead>
          <tbody>
            {data.captureDays.map((item) => (
              <tr key={item.day}>
                <th scope="row">{day(item.day)}</th>
                <td>{item.recordings}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <details className="reader-details">
        <summary>All {data.recordings} recordings</summary>
        <div className="table-scroll">
          <table className="data-table">
            <caption>Recording-level summaries</caption>
            <thead>
              <tr>
                <th scope="col">Recording</th>
                <th scope="col">Seconds</th>
                <th scope="col">RGB frames</th>
                <th scope="col">Camera</th>
                <th scope="col">Wind</th>
                <th scope="col">Lighting</th>
                <th scope="col">Segments</th>
                <th scope="col">Streams</th>
              </tr>
            </thead>
            <tbody>
              {data.recordingRows.map((row) => (
                <tr key={row.recording}>
                  <th scope="row">{row.recording}</th>
                  <td>{row.durationS.toFixed(1)}</td>
                  <td>{row.rgbFrames}</td>
                  <td>{plain(row.camera)}</td>
                  <td>{plain(row.wind)}</td>
                  <td>{plain(row.lighting)}</td>
                  <td>{row.segments}</td>
                  <td>{row.streams.join(', ')}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="source-note">
          A recording with several segments can be mixed. Streams are the ones present in the extract.
        </p>
      </details>
      <p>
        <a href={publicUrl('data/dataset-index.json')}>Download the index with all {data.segments} segments (JSON)</a>
      </p>
    </div>
  )
}
