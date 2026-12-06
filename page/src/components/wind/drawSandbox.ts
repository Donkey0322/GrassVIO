import {
  ILLUSTRATIVE_POINTS,
  SANDBOX_IMAGE,
  offsetVector,
  pointInside,
  type SandboxState,
} from './sandboxGeometry.ts'

const PREDICTED = '#1f2c21'
const OFFSET = '#b45c32'

export function drawSandbox(ctx: CanvasRenderingContext2D, image: CanvasImageSource, state: SandboxState): void {
  const { width, height } = SANDBOX_IMAGE
  ctx.clearRect(0, 0, width, height)
  ctx.drawImage(image, 0, 0, width, height)

  ctx.save()
  ctx.beginPath()
  ctx.arc(state.cx, state.cy, state.radius, 0, Math.PI * 2)
  ctx.fillStyle = 'rgba(196, 160, 90, 0.32)'
  ctx.fill()
  ctx.lineWidth = 2.5
  ctx.setLineDash([10, 7])
  ctx.strokeStyle = '#1b1814'
  ctx.stroke()
  ctx.restore()

  ctx.save()
  ctx.strokeStyle = '#1b1814'
  ctx.lineWidth = 2
  ctx.beginPath()
  ctx.moveTo(state.cx - 10, state.cy)
  ctx.lineTo(state.cx + 10, state.cy)
  ctx.moveTo(state.cx, state.cy - 10)
  ctx.lineTo(state.cx, state.cy + 10)
  ctx.stroke()
  ctx.restore()

  const { dx, dy } = offsetVector(state)
  const showArrow = Math.hypot(dx, dy) >= 0.5
  for (const point of ILLUSTRATIVE_POINTS) {
    const inside = pointInside(point, state)
    if (inside && showArrow) {
      strokeArrow(ctx, point.x, point.y, point.x + dx, point.y + dy)
      dot(ctx, point.x + dx, point.y + dy, OFFSET, 6.5)
    }
    dot(ctx, point.x, point.y, PREDICTED, 5.5)
  }
}

function dot(ctx: CanvasRenderingContext2D, x: number, y: number, color: string, radius: number): void {
  ctx.beginPath()
  ctx.arc(x, y, radius + 1.6, 0, Math.PI * 2)
  ctx.fillStyle = '#f3eee4'
  ctx.fill()
  ctx.beginPath()
  ctx.arc(x, y, radius, 0, Math.PI * 2)
  ctx.fillStyle = color
  ctx.fill()
}

function strokeArrow(ctx: CanvasRenderingContext2D, x1: number, y1: number, x2: number, y2: number): void {
  const dx = x2 - x1
  const dy = y2 - y1
  const length = Math.hypot(dx, dy)
  if (length < 0.5) return
  const ux = dx / length
  const uy = dy / length
  const head = Math.min(16, length * 0.45)
  ctx.save()
  ctx.strokeStyle = OFFSET
  ctx.fillStyle = OFFSET
  ctx.lineWidth = 3
  ctx.lineCap = 'round'
  ctx.beginPath()
  ctx.moveTo(x1, y1)
  ctx.lineTo(x2 - ux * head * 0.7, y2 - uy * head * 0.7)
  ctx.stroke()
  ctx.beginPath()
  ctx.moveTo(x2, y2)
  ctx.lineTo(x2 - ux * head - uy * head * 0.5, y2 - uy * head + ux * head * 0.5)
  ctx.lineTo(x2 - ux * head + uy * head * 0.5, y2 - uy * head - ux * head * 0.5)
  ctx.closePath()
  ctx.fill()
  ctx.restore()
}
