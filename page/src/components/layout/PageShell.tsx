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
}

export function PageShell({ route, kicker, title, lede, children }: PageShellProps) {
  const sections = PAGE_SECTIONS[route] ?? []

  return (
    <main id="main" className="page">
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
}

export function Section({ id, title, children }: SectionProps) {
  return (
    <section id={id} className="section">
      <h2>{title}</h2>
      {children}
    </section>
  )
}
