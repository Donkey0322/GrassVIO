import { Link } from 'react-router-dom'
import { PageShell, Section } from '../components/layout/PageShell.tsx'
import { PIPELINE_PDF } from '../lib/media.ts'
import { AUTHORS, REPO_COMMIT, REPO_URL, ROUTES } from '../lib/paths.ts'

export function ResourcesPage() {
  return (
    <PageShell
      route={ROUTES.resources}
      kicker="Resources"
      title="Code, reports, and the files this site will publish"
      lede="The website build is meant to run from files under page/. Local out/ and references/ stay on the machines that produced them. Stage 1 publishes stills, the pipeline PDF, and this index."
    >
      <Section id="github" title="Code">
        <p>
          Repository:{' '}
          <a href={REPO_URL}>{REPO_URL}</a>
          . Website baseline commit <code>{REPO_COMMIT}</code>. Authors:{' '}
          {AUTHORS.map((author) => `${author.name} (${author.netid})`).join(', ')}.
        </p>
      </Section>
      <Section id="reports" title="Reports and technical PDFs">
        <ul>
          <li>
            Interactive pipeline original:{' '}
            <a href={PIPELINE_PDF}>GrassVIO_pipeline.pdf</a>
          </li>
          <li>
            Course report sources in <code>report/midterm.tex</code> and{' '}
            <code>report/reliability_model.tex</code>
          </li>
          <li>
            Technical notes in <code>references/docs/</code>: overview, IMU, frames, and
            transforms (local only until later exports)
          </li>
        </ul>
      </Section>
      <Section id="media" title="Selected media and tables">
        <p>
          Homepage stills are listed in <code>public/data/media-sources.json</code>. Later
          stages add cropped JSON/CSV for descriptor charts, wind replay, and the
          20261119_073137 world-frame tables, plus a PLY download. Raw bags are not
          published.
        </p>
      </Section>
      <Section id="reproduce" title="Reproduce">
        <p>
          Python tasks remain <code>poe extract</code>, <code>poe rgbd-benchmark</code>,
          and the reliability / trajectory commands in the repo README. This site’s
          commands are in <code>page/README.md</code>: Node 22.12+, <code>npm ci</code>,
          <code> npm run typecheck</code>, <code>npm run build</code>.
        </p>
      </Section>
      <Section id="extensions" title="Follow-on studies">
        <p>
          Linked from here later: prior-robustness ablations, balanced-wind exploratory
          tuning, loop confirmation, and the OpenVINS adapter. Each keeps its own run ID
          and is not mixed into the primary 121-frame headline.
        </p>
        <p>
          Back to the{' '}
          <Link to={ROUTES.pipeline}>interactive pipeline</Link>.
        </p>
      </Section>
    </PageShell>
  )
}
