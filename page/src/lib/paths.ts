export const ROUTES = {
  overview: '/',
  pipeline: '/pipeline',
  data: '/data',
  features: '/results/features',
  reliability: '/method/reliability',
  wind: '/results/wind',
  trajectories: '/results/trajectories',
  discussion: '/discussion',
  resources: '/resources',
} as const

export type RoutePath = (typeof ROUTES)[keyof typeof ROUTES]

export const AUTHORS = [
  { name: 'Jinming Xu', netid: 'jxu585', unit: 'Electrical and Computer Engineering' },
  { name: 'Don Lee', netid: 'ylee965', unit: 'Computer Science' },
  { name: 'Julius Wu', netid: 'zwu528', unit: 'Computer Science' },
  { name: 'Harsh Rathore', netid: 'hvardhan2', unit: 'Computer Science' },
] as const

export const COURSE = {
  school: 'University of Wisconsin–Madison',
  code: 'CS 566',
  title: 'Computer Vision',
  term: 'Fall 2026',
} as const

export const REPO_URL = 'https://github.com/Donkey0322/GrassVIO'
export const REPO_COMMIT = 'af8aaea'
export const PRESENTATION_URL = 'https://www.youtube.com/watch?v=1yMPMNlYTVw'

export function publicUrl(path: string): string {
  const base = import.meta.env.BASE_URL
  const clean = path.replace(/^\//, '')
  return `${base}${clean}`
}

export function sectionPath(pathname: RoutePath, section: string): string {
  return `${pathname}?section=${section}`
}
