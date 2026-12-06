import type { Still } from '../../lib/media.ts'

type StillFigureProps = {
  still: Still
  className?: string
}

export function StillFigure({ still, className }: StillFigureProps) {
  return (
    <figure className={className ? `still ${className}` : 'still'}>
      <img src={still.src} alt={still.alt} width={640} height={480} />
      <figcaption>{still.caption}</figcaption>
    </figure>
  )
}
