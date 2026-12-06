import { useEffect } from 'react'
import { useLocation } from 'react-router-dom'

function prefersReducedMotion(): boolean {
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches
}

function reveal(section: string | null): boolean {
  const behavior = prefersReducedMotion() ? 'auto' : 'smooth'
  if (!section) {
    window.scrollTo({ top: 0, left: 0, behavior })
    return true
  }
  const el = document.getElementById(section)
  if (!el) return false
  el.scrollIntoView({ behavior, block: 'start' })
  if (!el.hasAttribute('tabindex')) el.setAttribute('tabindex', '-1')
  el.focus({ preventScroll: true })
  return true
}

export function useSectionScroll(): void {
  const location = useLocation()
  const section = new URLSearchParams(location.search).get('section')

  useEffect(() => {
    if (reveal(section)) return

    let stopped = false
    const root = document.getElementById('root') ?? document.body
    const observer = new MutationObserver(() => {
      if (stopped) return
      if (reveal(section)) {
        stopped = true
        observer.disconnect()
      }
    })
    observer.observe(root, { childList: true, subtree: true })
    const timer = window.setTimeout(() => {
      stopped = true
      observer.disconnect()
    }, 4000)

    return () => {
      stopped = true
      observer.disconnect()
      window.clearTimeout(timer)
    }
  }, [location.pathname, location.search, section])
}
