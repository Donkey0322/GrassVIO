export const METHODS = ['orb', 'sift', 'hog', 'bfm'] as const
export type MethodName = (typeof METHODS)[number]

export const METHOD_STYLE: Record<MethodName, { label: string; stroke: string; dash: string }> = {
  orb: { label: 'ORB', stroke: '#1f2c21', dash: '0' },
  sift: { label: 'SIFT', stroke: '#5e7f93', dash: '7 4' },
  hog: { label: 'HOG', stroke: '#b45c32', dash: '2 3' },
  bfm: { label: 'BFM order 5', stroke: '#4f7a46', dash: '10 4 2 4' },
}
