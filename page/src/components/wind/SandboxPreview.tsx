import { useEffect, useRef, useState } from 'react'
import { drawSandbox } from './drawSandbox.ts'
import { DEFAULT_SANDBOX, SANDBOX_IMAGE } from './sandboxGeometry.ts'

export function SandboxPreview() {
  const stageRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const [image, setImage] = useState<HTMLImageElement | null>(null)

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
      drawSandbox(ctx, image, DEFAULT_SANDBOX)
    }
    paint()
    const observer = new ResizeObserver(paint)
    observer.observe(stage)
    return () => observer.disconnect()
  }, [image])

  return (
    <figure className="sandbox-preview">
      <div className="sandbox-stage is-preview" ref={stageRef}>
        <img src={SANDBOX_IMAGE.src} alt="" width={SANDBOX_IMAGE.width} height={SANDBOX_IMAGE.height} />
        <canvas ref={canvasRef} aria-hidden="true" />
      </div>
      <figcaption>
        Opening sketch on {SANDBOX_IMAGE.recording} frame {SANDBOX_IMAGE.frame}. Arrows show the default offset.
      </figcaption>
    </figure>
  )
}
