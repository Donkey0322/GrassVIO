import { Outlet } from 'react-router-dom'
import { useSectionScroll } from '../../lib/useSectionScroll.ts'
import { SiteFooter } from './SiteFooter.tsx'
import { SiteHeader } from './SiteHeader.tsx'

export function SiteLayout() {
  useSectionScroll()

  return (
    <>
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <SiteHeader />
      <Outlet />
      <SiteFooter />
    </>
  )
}
