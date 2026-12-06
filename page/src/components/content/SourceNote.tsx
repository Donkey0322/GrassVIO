import type { ReactNode } from 'react'

export function SourceNote({ children }: { children: ReactNode }) {
  return <p className="source-note">{children}</p>
}
