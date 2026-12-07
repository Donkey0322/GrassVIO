import { Link } from 'react-router-dom'
import { SourceNote } from '../components/content/SourceNote.tsx'
import { BalancedWind, DevelopmentOutcomes } from '../components/discussion/DiscussionEvidence.tsx'
import { PageShell, Section } from '../components/layout/PageShell.tsx'
import { publicUrl, ROUTES, sectionPath } from '../lib/paths.ts'

export function DiscussionPage() {
  return (
    <PageShell
      route={ROUTES.discussion}
      kicker="Discussion"
      title="What the measurements support, and where they stop"
      lede="Three limits show up in the numbers already on this site. A descriptor can fail on one axis and lead on another. A reliability filter can recover a trajectory and then fail as soon as the pose prior is wrong. A real walk can be compared across sensors without becoming an absolute trajectory error."
    >
      <Section id="descriptor-failure" title="When descriptors fail">
        <p>
          BFM order 5 is built to tolerate in-plane rotation. At yaw 20° it keeps 88.1%
          raw precision and a pose on 450/450 trials, with median rotation error 0.038°.
          The same model at a 0.2 m change in camera height falls to 30.6% raw precision
          and 359/450 poses. HOG does the opposite: it leads raw precision on large roll
          and pitch, and at yaw 20° the pose solver succeeds on 1 of 450 trials even
          though raw precision is still 60.6%. SIFT is the stable pose baseline on this
          grid: 450/450 at every axis and step, with median rotation error typically near
          0.01°.
        </p>
        <p>
          The comparison is not “which descriptor wins.” It is which motion the front end
          can still trust. Yaw at 20° and a 0.2 m sideways slide move the image by a
          similar number of pixels, about 85 and 77, and the ranking still changes. That
          is why the axis charts are separate from a single summary bar.
        </p>
        <p>
          <Link to={sectionPath(ROUTES.features, 'six-axes')}>Open the six-axis charts</Link>.
        </p>
        <p>
          Windblown optical flow and dynamic-point rejection already have precedents.
          GrassVIO asks what local deformation, and its change over time, add beyond one
          residual and a neighborhood that merely moves together. The literature list stays
          in the midterm report.
        </p>
        <SourceNote>
          <a href={publicUrl('docs/midterm.pdf')}>Midterm report</a>
          {' · '}
          <a href={publicUrl('data/descriptor-axes.json')}>Descriptor trial data</a>. Only
          order 5 was tested, so other BFM orders are not compared.
        </SourceNote>
      </Section>
      <Section id="prior-bias" title="Prior bias and filtering">
        <p>
          On the 121-frame primary wind case, a 0° prior is the true relative pose.
          Unfiltered position RMSE is 468.61 mm. The filtered run finishes the same 121
          frames at 0.59 mm. Change that prior by 0.5° or by 1° and
          the filtered run reaches only frame 0. The full-path RMSE is blank because the
          first pose step does not return a pose. Unfiltered tracking still finishes all
          121 frames. Screening is not free of the motion prior that builds the residual.
        </p>
        <p>
          Appearance does not enter this failure. The joint search left the appearance
          cue unwired, and depth did not vary inside the scorable matches, so the stop is
          a geometric one.
        </p>
        <p>
          <Link to={sectionPath(ROUTES.wind, 'priors')}>Prior table</Link>.
        </p>
        <SourceNote>
          <a href={publicUrl('data/wind-primary.json')}>Primary wind prior table</a>, recording
          20260926_102608b, 121 frames.
        </SourceNote>
      </Section>
      <Section id="random-baseline" title="Against a random baseline">
        <p>
          A filter that drops matches should beat dropping the same number at random. This
          run tests that on two recordings held out of the weight search, four kinds of
          synthetic wind, and two priors: 16 conditions of 121 frames. Policies A and B
          keep the 90% of scorable matches they score highest. Random keeps a random 90%,
          five seeds per condition.
        </p>
        <BalancedWind />
        <p>
          Random has the lowest mean, 39.78 mm, against 42.06 mm for A, 41.94 mm for B, and
          44.40 mm unfiltered. A and B improve on unfiltered only on coherent wind, 85.67
          and 84.63 mm against 107.78 mm. On local, mixed, and scattered wind both are worse
          than unfiltered and worse than random. Every path completes, so the difference is
          accuracy, not tracking loss.
        </p>
        <p>
          Neither policy passed the search’s own qualification rule; both are exploratory
          picks. Unfiltered and random do not use the prior, so their 16 conditions are 8
          distinct runs counted at both priors.
        </p>
        <p>
          <Link to={sectionPath(ROUTES.wind, 'filter-conditions')}>Primary and scattered offsets on three recordings</Link>.
        </p>
        <SourceNote>
          <a href={publicUrl('data/discussion-evidence.json')}>Balanced-wind and development counts</a>, run
          balanced-wind-20261201-full-v1, recordings 20260926_155614 and 20261026_173154.
        </SourceNote>
      </Section>
      <Section id="development-cases" title="How often filtering helps">
        <p>
          The reliability score with frozen weights was run on 180 short simulated paths,
          keeping the 90% of matches it scores highest. A case counts as improved or degraded by its median per-frame position
          error against the unfiltered path. All 180 filtered paths reach the last frame.
        </p>
        <DevelopmentOutcomes />
        <p>
          70 cases improve, 14 stay similar, and 96 degrade. The median change is +0.09 mm,
          slightly worse. More cases degrade than improve, by a small amount each. These are
          the development recordings the score was tuned on, so the count is not a held-out
          estimate. A case is similar when the two medians differ by less than 0.001 mm.
        </p>
        <p>
          <Link to={sectionPath(ROUTES.resources, 'extensions')}>The same count at five retention levels</Link>.
        </p>
      </Section>
      <Section id="no-independent-truth" title="What real recordings can support">
        <p>
          Outdoor walks do not have motion-capture translation. The handheld wind table
          therefore uses gyro as the per-frame rotation reference. On{' '}
          <code>20261106_085224</code> frames 95–209 the median step-rotation discrepancies
          are 0.010° / 0.012° / 0.013° / 0.010° for off / spatial / residual / random. On{' '}
          <code>20261106_085301</code> frames 185–229 they are 0.008° / 0.009° / 0.010° /
          0.008°. Both segments finish. Spatial filtering does not reduce that rotation
          gap. The tripod pair can rank one verified moving leaf base, L03, below ten
          static points; it cannot estimate a walking trajectory.
        </p>
        <p>
          The three-way walk reports overlap in one world frame, the frame-2 anchor, and
          36 scored shared samples. ORB-SLAM3’s 901/901 figure is tracking coverage on
          that recording’s RGB frames, a different count from the 899-frame SIFT series.
          Neither number is an absolute error. Stationary tests, known rotations,
          loop-return, and repeatable paths are the claims these references can support.
        </p>
        <p>
          <Link to={sectionPath(ROUTES.trajectories, 'trajectory-comparison')}>
            Trajectory comparison
          </Link>
          .
        </p>
        <SourceNote>
          <Link to={sectionPath(ROUTES.wind, 'real-recordings')}>Handheld gyro table</Link>
          {' · '}
          <a href={publicUrl('data/trajectory-20261119.json')}>Walk comparison data</a>
          {' · '}
          <a href={publicUrl('docs/reliability_model.pdf')}>Reliability model report</a>
        </SourceNote>
      </Section>
    </PageShell>
  )
}
