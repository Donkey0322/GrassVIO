import type { ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { PAGE_SECTIONS } from '../../lib/pipeline.ts'
import type { RoutePath } from '../../lib/paths.ts'

type PageShellProps = {
  route: RoutePath
  kicker: string
  title: string
  lede: string
  children: ReactNode
  className?: string
}

export function PageShell({ route, kicker, title, lede, children, className }: PageShellProps) {
  const sections = PAGE_SECTIONS[route] ?? []

  return (
    <main id="main" className={className ? `page ${className}` : 'page'} tabIndex={-1}>
      <header className="page-hero">
        <p className="kicker">{kicker}</p>
        <h1>{title}</h1>
        <p className="lede">{lede}</p>
      </header>
      {sections.length > 0 ? (
        <nav className="section-nav" aria-label="On this page">
          {sections.map((section) => (
            <Link key={section.id} to={{ pathname: route, search: `section=${section.id}` }}>
              {section.label}
            </Link>
          ))}
        </nav>
      ) : null}
      <div className="page-body">{children}</div>
    </main>
  )
}

type SectionProps = {
  id: string
  title: string
  children: ReactNode
  wide?: boolean
}

export function Section({ id, title, children, wide }: SectionProps) {
  return (
    <section id={id} className={wide ? 'section is-wide' : 'section'} tabIndex={-1}>
      <h2>{title}</h2>
      {children}
    </section>
  )
}
