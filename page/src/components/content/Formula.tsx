import katex from 'katex'
import 'katex/dist/katex.min.css'

type FormulaProps = {
  tex: string
  label: string
}

export function Formula({ tex, label }: FormulaProps) {
  const html = katex.renderToString(tex, {
    displayMode: true,
    throwOnError: false,
    output: 'html',
  })
  return (
    <div className="formula" role="math" aria-label={label} dangerouslySetInnerHTML={{ __html: html }} />
  )
}
