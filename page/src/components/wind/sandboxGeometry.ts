import { STILLS } from '../../lib/media.ts'

export const SANDBOX_IMAGE = {
  src: STILLS.hero.src,
  width: 640,
  height: 480,
  recording: '20260926_102608b',
  frame: 20,
} as const

export type SandboxPoint = { id: number; x: number; y: number }

/** Teaching layout on the lawn frame. These are not measured matches. */
export const ILLUSTRATIVE_POINTS: readonly SandboxPoint[] = [
  { id: 1, x: 150, y: 190 },
  { id: 2, x: 230, y: 175 },
  { id: 3, x: 310, y: 185 },
  { id: 4, x: 400, y: 170 },
  { id: 5, x: 490, y: 195 },
  { id: 6, x: 130, y: 260 },
  { id: 7, x: 220, y: 250 },
  { id: 8, x: 310, y: 270 },
  { id: 9, x: 400, y: 255 },
  { id: 10, x: 500, y: 275 },
  { id: 11, x: 160, y: 340 },
  { id: 12, x: 250, y: 330 },
  { id: 13, x: 340, y: 350 },
  { id: 14, x: 430, y: 335 },
  { id: 15, x: 510, y: 360 },
  { id: 16, x: 180, y: 420 },
  { id: 17, x: 280, y: 410 },
  { id: 18, x: 370, y: 430 },
  { id: 19, x: 460, y: 415 },
]

export type SandboxState = {
  cx: number
  cy: number
  radius: number
  directionDeg: number
  magnitudePx: number
}

export const DEFAULT_SANDBOX: SandboxState = {
  cx: 320,
  cy: 280,
  radius: 120,
  directionDeg: 0,
  magnitudePx: 48,
}

export function clamp(value: number, low: number, high: number): number {
  return Math.min(high, Math.max(low, value))
}

export function offsetVector(state: SandboxState): { dx: number; dy: number } {
  const radians = (state.directionDeg * Math.PI) / 180
  return {
    dx: state.magnitudePx * Math.cos(radians),
    dy: state.magnitudePx * Math.sin(radians),
  }
}

export function pointInside(point: SandboxPoint, state: SandboxState): boolean {
  const dx = point.x - state.cx
  const dy = point.y - state.cy
  return dx * dx + dy * dy <= state.radius * state.radius
}

export function measureSandbox(state: SandboxState): {
  affected: number
  total: number
  dx: number
  dy: number
  offsetPx: number
  arrows: number
} {
  const { dx, dy } = offsetVector(state)
  const offsetPx = Math.hypot(dx, dy)
  const affected = ILLUSTRATIVE_POINTS.filter((point) => pointInside(point, state)).length
  return {
    affected,
    total: ILLUSTRATIVE_POINTS.length,
    dx,
    dy,
    offsetPx,
    arrows: offsetPx >= 0.5 ? affected : 0,
  }
}
