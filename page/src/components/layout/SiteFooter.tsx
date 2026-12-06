import { Link } from 'react-router-dom'
import { AUTHORS, COURSE, REPO_COMMIT, REPO_URL, ROUTES, sectionPath } from '../../lib/paths.ts'

export function SiteFooter() {
  return (
    <footer className="site-footer">
      <div className="footer-grid">
        <div>
          <p className="footer-kicker">GrassVIO</p>
          <p>
            Vegetation-aware visual front end for visual–inertial odometry. Landmark
            reliability, not a new estimator.
          </p>
        </div>
        <div>
          <p className="footer-kicker">Also in this site</p>
          <ul>
            <li>
              <Link to={sectionPath(ROUTES.data, 'capture')}>Data &amp; calibration</Link>
            </li>
            <li>
              <Link to={sectionPath(ROUTES.reliability, 'scoring')}>Landmark reliability</Link>
            </li>
            <li>
              <Link to={ROUTES.pipeline}>Interactive pipeline</Link>
            </li>
            <li>
              <a href={REPO_URL}>GitHub · {REPO_COMMIT}</a>
            </li>
          </ul>
        </div>
        <div>
          <p className="footer-kicker">{COURSE.school}</p>
          <p>
            {COURSE.code} {COURSE.title}, {COURSE.term}
          </p>
          <p>{AUTHORS.map((author) => author.name).join(' · ')}</p>
        </div>
      </div>
    </footer>
  )
}
