import { useId, useState } from 'react'
import { Link, NavLink } from 'react-router-dom'
import { ROUTES } from '../../lib/paths.ts'
import { NAV } from '../../lib/pipeline.ts'

export function SiteHeader() {
  const [open, setOpen] = useState(false)
  const menuId = useId()
  const close = () => setOpen(false)

  return (
    <header className="site-header">
      <div className="site-header-inner">
        <Link className="brand" to={ROUTES.overview}>
          <span className="brand-mark" aria-hidden="true" />
          <span className="brand-text">
            <strong>GrassVIO</strong>
            <span>CS 566 · UW–Madison</span>
          </span>
        </Link>
        <button
          className="nav-toggle"
          type="button"
          aria-expanded={open}
          aria-controls={menuId}
          onClick={() => setOpen((value) => !value)}
        >
          {open ? 'Close' : 'Menu'}
        </button>
        <nav id={menuId} className={open ? 'site-nav is-open' : 'site-nav'} aria-label="Site">
          {NAV.map((item) =>
            'children' in item ? (
              <details key={item.label} className="nav-group">
                <summary>{item.label}</summary>
                <div className="nav-group-list">
                  {item.children.map((child) => (
                    <NavLink key={child.to} to={child.to} onClick={close}>
                      {child.label}
                    </NavLink>
                  ))}
                </div>
              </details>
            ) : (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === ROUTES.overview}
                onClick={close}
              >
                {item.label}
              </NavLink>
            ),
          )}
        </nav>
      </div>
    </header>
  )
}
