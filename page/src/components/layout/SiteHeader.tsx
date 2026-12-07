import { useEffect, useId, useRef, useState } from 'react'
import { Link, NavLink, useLocation } from 'react-router-dom'
import { ROUTES } from '../../lib/paths.ts'
import { NAV } from '../../lib/pipeline.ts'

function canHoverMenu() {
  return window.matchMedia('(hover: hover) and (pointer: fine)').matches
}

export function SiteHeader() {
  const [menuOpen, setMenuOpen] = useState(false)
  const [resultsOpen, setResultsOpen] = useState(false)
  const menuId = useId()
  const resultsId = useId()
  const location = useLocation()
  const groupRef = useRef<HTMLDivElement>(null)
  const resultsButtonRef = useRef<HTMLButtonElement>(null)
  const panelRef = useRef<HTMLDivElement>(null)
  const pointerInside = useRef(false)
  const pinnedClosed = useRef(false)
  const skipRouteClose = useRef(true)

  function suppressUntilLeave() {
    pinnedClosed.current = pointerInside.current
  }

  function closeMenus() {
    setMenuOpen(false)
    setResultsOpen(false)
    suppressUntilLeave()
  }

  function placePanel() {
    const group = groupRef.current
    const panel = panelRef.current
    if (!group || !panel || panel.hidden) return
    const rect = group.getBoundingClientRect()
    const width = panel.offsetWidth
    const overflows = rect.left + width > window.innerWidth - 8
    panel.style.left = overflows ? 'auto' : '0'
    panel.style.right = overflows ? '0' : 'auto'
  }

  useEffect(() => {
    if (skipRouteClose.current) {
      skipRouteClose.current = false
      return
    }
    setMenuOpen(false)
    setResultsOpen(false)
    suppressUntilLeave()
  }, [location.key, location.pathname, location.search])

  useEffect(() => {
    if (!resultsOpen) return
    placePanel()
    function onPointerDown(event: PointerEvent) {
      if (!groupRef.current?.contains(event.target as Node)) closeMenus()
    }
    function onKeyDown(event: KeyboardEvent) {
      if (event.key !== 'Escape') return
      event.preventDefault()
      setResultsOpen(false)
      suppressUntilLeave()
      resultsButtonRef.current?.focus()
    }
    function onResize() {
      placePanel()
    }
    document.addEventListener('pointerdown', onPointerDown)
    document.addEventListener('keydown', onKeyDown)
    window.addEventListener('resize', onResize)
    return () => {
      document.removeEventListener('pointerdown', onPointerDown)
      document.removeEventListener('keydown', onKeyDown)
      window.removeEventListener('resize', onResize)
    }
  }, [resultsOpen])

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
          aria-expanded={menuOpen}
          aria-controls={menuId}
          onClick={() => setMenuOpen((value) => !value)}
        >
          {menuOpen ? 'Close' : 'Menu'}
        </button>
        <nav id={menuId} className={menuOpen ? 'site-nav is-open' : 'site-nav'} aria-label="Site">
          {NAV.map((item) =>
            'children' in item ? (
              <div
                key={item.label}
                className="nav-group"
                ref={groupRef}
                onPointerEnter={() => {
                  pointerInside.current = true
                  if (!canHoverMenu() || pinnedClosed.current) return
                  setResultsOpen(true)
                }}
                onPointerLeave={() => {
                  pointerInside.current = false
                  pinnedClosed.current = false
                  if (canHoverMenu()) setResultsOpen(false)
                }}
              >
                <button
                  ref={resultsButtonRef}
                  className={
                    location.pathname.startsWith('/results')
                      ? 'nav-group-button active'
                      : 'nav-group-button'
                  }
                  type="button"
                  aria-expanded={resultsOpen}
                  aria-controls={resultsId}
                  onClick={() => {
                    setResultsOpen((value) => {
                      const next = !value
                      pinnedClosed.current = !next && pointerInside.current
                      return next
                    })
                  }}
                  onKeyDown={(event) => {
                    if (event.key !== ' ' && event.key !== 'Spacebar') return
                    event.preventDefault()
                    setResultsOpen((value) => {
                      const next = !value
                      pinnedClosed.current = !next && pointerInside.current
                      return next
                    })
                  }}
                >
                  {item.label}
                </button>
                <div
                  id={resultsId}
                  ref={panelRef}
                  className="nav-group-list"
                  role="group"
                  aria-label={item.label}
                  hidden={!resultsOpen}
                >
                  {item.children.map((child) => (
                    <NavLink key={child.to} to={child.to} onClick={closeMenus}>
                      {child.label}
                    </NavLink>
                  ))}
                </div>
              </div>
            ) : (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === ROUTES.overview}
                onClick={closeMenus}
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
