import type { KeyboardEvent, MouseEvent } from 'react'
import { useLocation } from 'react-router-dom'

function routeHash(pathname: string, search: string): string {
  return `#${pathname}${search}`
}

export function SkipLink() {
  const location = useLocation()
  const hash = routeHash(location.pathname, location.search)

  function focusMain(event: { preventDefault(): void }) {
    event.preventDefault()
    const main = document.getElementById('main')
    if (!main) return
    main.tabIndex = -1
    main.focus()
    main.scrollIntoView({ block: 'start' })
    if (window.location.hash !== hash) {
      const next = `${window.location.pathname}${window.location.search}${hash}`
      window.history.replaceState(null, '', next)
    }
  }

  function onKeyDown(event: KeyboardEvent<HTMLAnchorElement>) {
    if (event.key === 'Enter') focusMain(event)
  }

  return (
    <a className="skip-link" href={hash} onClick={(event: MouseEvent<HTMLAnchorElement>) => focusMain(event)} onKeyDown={onKeyDown}>
      Skip to content
    </a>
  )
}
