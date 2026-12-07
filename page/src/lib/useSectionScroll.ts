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

const USER_EVENTS = ['wheel', 'touchstart', 'keydown', 'pointerdown'] as const
const SETTLE_MS = 4000

// Charts and tables above the target load after the first scroll and push it down.
// Keep the target aligned until the layout settles or the reader takes over.
function hold(section: string): () => void {
  const root = document.getElementById('root') ?? document.body
  let first = true
  const observer = new ResizeObserver(() => {
    if (first) {
      first = false
      return
    }
    const el = document.getElementById(section)
    if (!el) return
    el.scrollIntoView({ behavior: prefersReducedMotion() ? 'auto' : 'smooth', block: 'start' })
  })
  const stop = () => {
    observer.disconnect()
    window.clearTimeout(timer)
    for (const name of USER_EVENTS) window.removeEventListener(name, stop)
  }
  const timer = window.setTimeout(stop, SETTLE_MS)
  for (const name of USER_EVENTS) window.addEventListener(name, stop, { passive: true })
  observer.observe(root)
  return stop
}

export function useSectionScroll(): void {
  const location = useLocation()
  const section = new URLSearchParams(location.search).get('section')

  useEffect(() => {
    let release: (() => void) | null = null
    if (reveal(section)) {
      if (section) release = hold(section)
      return () => release?.()
    }

    let stopped = false
    const root = document.getElementById('root') ?? document.body
    const observer = new MutationObserver(() => {
      if (stopped) return
      if (reveal(section)) {
        stopped = true
        observer.disconnect()
        if (section) release = hold(section)
      }
    })
    observer.observe(root, { childList: true, subtree: true })
    const timer = window.setTimeout(() => {
      stopped = true
      observer.disconnect()
    }, SETTLE_MS)

    return () => {
      stopped = true
      observer.disconnect()
      window.clearTimeout(timer)
      release?.()
    }
  }, [location.pathname, location.search, section])
}
