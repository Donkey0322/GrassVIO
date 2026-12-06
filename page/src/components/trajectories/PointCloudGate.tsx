import { lazy, Suspense, useState } from 'react'

const PointCloud = lazy(() => import('./PointCloud.tsx').then((module) => ({ default: module.PointCloud })))

let webglSupport: boolean | null = null

function hasWebGL(): boolean {
  if (webglSupport != null) return webglSupport
  try {
    const canvas = document.createElement('canvas')
    webglSupport = Boolean(canvas.getContext('webgl2') || canvas.getContext('webgl'))
  } catch {
    webglSupport = false
  }
  return webglSupport
}

export function PointCloudGate() {
  const [open, setOpen] = useState(false)
  const webgl = hasWebGL()

  if (!webgl) {
    return (
      <p className="source-note">
        WebGL is unavailable in this browser. The registered map and the PLY download are the
        static copy of this reconstruction.
      </p>
    )
  }

  if (!open) {
    return (
      <p>
        <button className="cloud-open" type="button" onClick={() => setOpen(true)}>
          Show the point cloud
        </button>
      </p>
    )
  }

  return (
    <Suspense fallback={<p className="source-note">Loading the point-cloud viewer…</p>}>
      <PointCloud />
    </Suspense>
  )
}
