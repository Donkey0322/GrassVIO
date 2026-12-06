import { Suspense } from 'react'
import { Outlet } from 'react-router-dom'
import { useSectionScroll } from '../../lib/useSectionScroll.ts'
import { SiteFooter } from './SiteFooter.tsx'
import { SiteHeader } from './SiteHeader.tsx'
import { SkipLink } from './SkipLink.tsx'

export function SiteLayout() {
  useSectionScroll()

  return (
    <>
      <SkipLink />
      <SiteHeader />
      <Suspense fallback={<main id="main" className="page" tabIndex={-1}><p className="lede">Loading this page…</p></main>}>
        <Outlet />
      </Suspense>
      <SiteFooter />
    </>
  )
}
