import { useEffect, useId, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import { Link } from 'react-router-dom'
import { ROUTES, sectionPath } from '../../lib/paths.ts'
import { drawSandbox } from './drawSandbox.ts'
import {
  DEFAULT_SANDBOX,
  SANDBOX_IMAGE,
  clamp,
  measureSandbox,
  type SandboxState,
} from './sandboxGeometry.ts'

export function MatchSandbox() {
  const [state, setState] = useState<SandboxState>(DEFAULT_SANDBOX)
  const [image, setImage] = useState<HTMLImageElement | null>(null)
  const stageRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const dragRef = useRef(false)
  const hintId = useId()
  const directionId = useId()
  const magnitudeId = useId()
  const radiusId = useId()
  const measured = measureSandbox(state)

  useEffect(() => {
    const element = new Image()
    element.src = SANDBOX_IMAGE.src
    element.onload = () => setImage(element)
    return () => {
      element.onload = null
    }
  }, [])

  useEffect(() => {
    const stage = stageRef.current
    const canvas = canvasRef.current
    if (!stage || !canvas || !image) return
    const paint = () => {
      const rect = stage.getBoundingClientRect()
      const dpr = window.devicePixelRatio || 1
      canvas.width = Math.max(1, Math.round(rect.width * dpr))
      canvas.height = Math.max(1, Math.round(rect.height * dpr))
      const ctx = canvas.getContext('2d')
      if (!ctx || rect.width <= 0 || rect.height <= 0) return
      ctx.setTransform((dpr * rect.width) / SANDBOX_IMAGE.width, 0, 0, (dpr * rect.height) / SANDBOX_IMAGE.height, 0, 0)
      drawSandbox(ctx, image, state)
    }
    paint()
    const observer = new ResizeObserver(paint)
    observer.observe(stage)
    return () => observer.disconnect()
  }, [image, state])

  function sourceFromEvent(event: ReactPointerEvent<HTMLDivElement>): { x: number; y: number } {
    const rect = event.currentTarget.getBoundingClientRect()
    return {
      x: ((event.clientX - rect.left) / rect.width) * SANDBOX_IMAGE.width,
      y: ((event.clientY - rect.top) / rect.height) * SANDBOX_IMAGE.height,
    }
  }

  function onPointerDown(event: ReactPointerEvent<HTMLDivElement>) {
    event.currentTarget.focus()
    const point = sourceFromEvent(event)
    const slop = (28 / event.currentTarget.getBoundingClientRect().width) * SANDBOX_IMAGE.width
    const dx = point.x - state.cx
    const dy = point.y - state.cy
    if (dx * dx + dy * dy > (state.radius + slop) ** 2) return
    dragRef.current = true
    event.currentTarget.setPointerCapture(event.pointerId)
    setState((current) => ({
      ...current,
      cx: clamp(point.x, 0, SANDBOX_IMAGE.width),
      cy: clamp(point.y, 0, SANDBOX_IMAGE.height),
    }))
  }

  function onPointerMove(event: ReactPointerEvent<HTMLDivElement>) {
    if (!dragRef.current) return
    const point = sourceFromEvent(event)
    setState((current) => ({
      ...current,
      cx: clamp(point.x, 0, SANDBOX_IMAGE.width),
      cy: clamp(point.y, 0, SANDBOX_IMAGE.height),
    }))
  }

  function onPointerUp(event: ReactPointerEvent<HTMLDivElement>) {
    dragRef.current = false
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId)
    }
  }

  function onSliderPointer(
    event: React.PointerEvent<HTMLInputElement>,
    key: 'directionDeg' | 'magnitudePx' | 'radius',
    min: number,
    max: number,
  ) {
    if (event.type === 'pointermove' && event.pointerType === 'mouse' && event.buttons === 0) return
    const rect = event.currentTarget.getBoundingClientRect()
    const fraction = clamp((event.clientX - rect.left) / rect.width, 0, 1)
    const next = Math.round(min + fraction * (max - min))
    setState((current) => ({ ...current, [key]: next }))
  }

  function onSliderKey(
    event: React.KeyboardEvent<HTMLInputElement>,
    key: 'directionDeg' | 'magnitudePx' | 'radius',
    min: number,
    max: number,
  ) {
    const step = event.shiftKey ? 10 : 1
    const delta =
      event.key === 'ArrowRight' || event.key === 'ArrowUp'
        ? step
        : event.key === 'ArrowLeft' || event.key === 'ArrowDown'
          ? -step
          : 0
    const jump = event.key === 'Home' ? min : event.key === 'End' ? max : null
    if (delta === 0 && jump === null) return
    event.preventDefault()
    setState((current) => ({
      ...current,
      [key]: jump === null ? clamp(current[key] + delta, min, max) : jump,
    }))
  }

  function onKeyDown(event: React.KeyboardEvent<HTMLDivElement>) {
    const step = event.shiftKey ? 24 : 8
    const move: Record<string, [number, number]> = {
      ArrowLeft: [-step, 0],
      ArrowRight: [step, 0],
      ArrowUp: [0, -step],
      ArrowDown: [0, step],
    }
    const delta = move[event.key]
    if (!delta) return
    event.preventDefault()
    setState((current) => ({
      ...current,
      cx: clamp(current.cx + delta[0], 0, SANDBOX_IMAGE.width),
      cy: clamp(current.cy + delta[1], 0, SANDBOX_IMAGE.height),
    }))
  }

  return (
    <div className="sandbox">
      <p className="sandbox-badge">Illustrative sandbox</p>
      <div className="sandbox-layout">
        <figure className="sandbox-figure">
          <div
            className="sandbox-stage"
            ref={stageRef}
            tabIndex={0}
            aria-label="Move the offset region. Arrow keys move it in source-image pixels."
            aria-describedby={hintId}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={onPointerUp}
            onPointerCancel={onPointerUp}
            onKeyDown={onKeyDown}
          >
            <img src={SANDBOX_IMAGE.src} alt="" width={SANDBOX_IMAGE.width} height={SANDBOX_IMAGE.height} />
            <canvas ref={canvasRef} />
          </div>
          <figcaption>
            {SANDBOX_IMAGE.recording} frame {SANDBOX_IMAGE.frame}, {SANDBOX_IMAGE.width}×{SANDBOX_IMAGE.height}.
            The lawn is the real RGB frame. The dots are illustrative points. Offsets are pixels in that frame.
          </figcaption>
        </figure>
        <div className="sandbox-controls">
          <label htmlFor={directionId}>
            Direction
            <input
              id={directionId}
              type="range"
              min={0}
              max={359}
              step={1}
              value={state.directionDeg}
              aria-valuetext={`${state.directionDeg} degrees, 0 is image right and 90 is image down`}
              onChange={(event) => setState((current) => ({ ...current, directionDeg: Number(event.target.value) }))}
              onPointerDown={(event) => onSliderPointer(event, 'directionDeg', 0, 359)}
              onPointerMove={(event) => onSliderPointer(event, 'directionDeg', 0, 359)}
              onKeyDown={(event) => onSliderKey(event, 'directionDeg', 0, 359)}
            />
            <span>{state.directionDeg}° · 0° image right, 90° image down</span>
          </label>
          <label htmlFor={magnitudeId}>
            Offset magnitude
            <input
              id={magnitudeId}
              type="range"
              min={0}
              max={80}
              step={1}
              value={state.magnitudePx}
              aria-valuetext={`${state.magnitudePx} source pixels`}
              onChange={(event) => setState((current) => ({ ...current, magnitudePx: Number(event.target.value) }))}
              onPointerDown={(event) => onSliderPointer(event, 'magnitudePx', 0, 80)}
              onPointerMove={(event) => onSliderPointer(event, 'magnitudePx', 0, 80)}
              onKeyDown={(event) => onSliderKey(event, 'magnitudePx', 0, 80)}
            />
            <span>{state.magnitudePx} px in the {SANDBOX_IMAGE.width}×{SANDBOX_IMAGE.height} frame</span>
          </label>
          <label htmlFor={radiusId}>
            Region radius
            <input
              id={radiusId}
              type="range"
              min={40}
              max={220}
              step={1}
              value={state.radius}
              aria-valuetext={`${state.radius} source pixels`}
              onChange={(event) => setState((current) => ({ ...current, radius: Number(event.target.value) }))}
              onPointerDown={(event) => onSliderPointer(event, 'radius', 40, 220)}
              onPointerMove={(event) => onSliderPointer(event, 'radius', 40, 220)}
              onKeyDown={(event) => onSliderKey(event, 'radius', 40, 220)}
            />
            <span>{state.radius} px radius</span>
          </label>
          <button type="button" onClick={() => setState(DEFAULT_SANDBOX)}>
            Reset
          </button>
          <p
            className="sandbox-readout"
            aria-live="polite"
            data-affected={measured.affected}
            data-total={measured.total}
            data-offset-px={measured.offsetPx.toFixed(1)}
            data-arrows={measured.arrows}
            data-dx={measured.dx.toFixed(1)}
            data-dy={measured.dy.toFixed(1)}
            data-cx={state.cx.toFixed(1)}
            data-cy={state.cy.toFixed(1)}
          >
            {measured.affected} / {measured.total} illustrative points inside the region. Offset{' '}
            {measured.offsetPx.toFixed(1)} px ({measured.dx.toFixed(1)}, {measured.dy.toFixed(1)}). Region center{' '}
            {state.cx.toFixed(0)}, {state.cy.toFixed(0)} in source pixels.
          </p>
          <ul className="sandbox-legend">
            <li>
              <span className="swatch is-predicted" /> Predicted position
            </li>
            <li>
              <span className="swatch is-offset" /> Position after the offset
            </li>
            <li>
              <span className="swatch is-region" /> Perturbation region
            </li>
          </ul>
        </div>
      </div>
      <p id={hintId} className="sandbox-hint">
        Drag the shaded region, or focus the picture and use the arrow keys. Shift moves 24 px. The sliders set
        direction, magnitude, and radius. Reset returns the opening sketch.
      </p>
      <p className="sandbox-hint">
        The <Link to={sectionPath(ROUTES.wind, 'replay')}>experiment replay</Link> shows the formal
        121-frame trajectory and RMSE independently of this sketch.
      </p>
    </div>
  )
}
