import { useEffect } from 'react'
import { useLocation } from 'react-router-dom'

function prefersReducedMotion(): boolean {
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches
}

export function useSectionScroll(): void {
  const location = useLocation()
  const section = new URLSearchParams(location.search).get('section')

  useEffect(() => {
    if (!section) {
      window.scrollTo({ top: 0, left: 0, behavior: prefersReducedMotion() ? 'auto' : 'smooth' })
      return
    }

    const el = document.getElementById(section)
    if (!el) return

    el.scrollIntoView({
      behavior: prefersReducedMotion() ? 'auto' : 'smooth',
      block: 'start',
    })
    if (!el.hasAttribute('tabindex')) {
      el.setAttribute('tabindex', '-1')
    }
    el.focus({ preventScroll: true })
  }, [location.pathname, location.search, section])
}
