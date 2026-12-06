import { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js'
import { publicUrl } from '../../lib/paths.ts'

type View = {
  camera: THREE.PerspectiveCamera
  controls: OrbitControls
  render: () => void
}

export function PointCloud() {
  const stageRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const viewRef = useRef<View | null>(null)
  const homeRef = useRef<{ position: THREE.Vector3; target: THREE.Vector3 } | null>(null)
  const [count, setCount] = useState<number | null>(null)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    const stage = stageRef.current
    const canvas = canvasRef.current
    if (!stage || !canvas) return

    let disposed = false
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true })
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    renderer.setClearColor(0xf3eee4)
    const scene = new THREE.Scene()
    const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 100)
    camera.up.set(0, 0, 1)
    const controls = new OrbitControls(camera, canvas)
    controls.enableDamping = false

    const render = () => {
      if (!disposed) renderer.render(scene, camera)
    }
    viewRef.current = { camera, controls, render }

    const loader = new PLYLoader()
    loader.load(
      publicUrl('media/structure-world-20261119.ply'),
      (geometry) => {
        if (disposed) {
          geometry.dispose()
          return
        }
        geometry.computeBoundingSphere()
        const sphere = geometry.boundingSphere
        const material = new THREE.PointsMaterial({
          color: 0x1f2c21,
          size: sphere ? Math.max(sphere.radius / 18, 0.02) : 0.03,
          sizeAttenuation: true,
        })
        scene.add(new THREE.Points(geometry, material))
        setCount(geometry.getAttribute('position').count)
        if (!sphere) return
        controls.target.copy(sphere.center)
        const distance = sphere.radius * 1.8
        camera.position.set(sphere.center.x, sphere.center.y - distance * 0.25, sphere.center.z + distance)
        camera.near = Math.max(sphere.radius / 100, 0.001)
        camera.far = Math.max(sphere.radius * 20, 10)
        camera.updateProjectionMatrix()
        controls.update()
        homeRef.current = {
          position: camera.position.clone(),
          target: controls.target.clone(),
        }
        render()
      },
      undefined,
      () => {
        if (!disposed) setFailed(true)
      },
    )

    controls.addEventListener('change', render)
    const resize = () => {
      const width = stage.clientWidth
      const height = stage.clientHeight
      if (width <= 0 || height <= 0) return
      renderer.setSize(width, height, false)
      camera.aspect = width / height
      camera.updateProjectionMatrix()
      render()
    }
    const observer = new ResizeObserver(resize)
    observer.observe(stage)
    resize()

    return () => {
      disposed = true
      viewRef.current = null
      observer.disconnect()
      controls.removeEventListener('change', render)
      controls.dispose()
      scene.traverse((object) => {
        if (!(object instanceof THREE.Points)) return
        object.geometry.dispose()
        const material = object.material
        if (Array.isArray(material)) material.forEach((item) => item.dispose())
        else material.dispose()
      })
      renderer.dispose()
    }
  }, [])

  function reset() {
    const view = viewRef.current
    const home = homeRef.current
    if (!view || !home) return
    view.camera.position.copy(home.position)
    view.controls.target.copy(home.target)
    view.controls.update()
    view.render()
  }

  function onKeyDown(event: React.KeyboardEvent<HTMLDivElement>) {
    const view = viewRef.current
    if (!view) return
    const turn = event.shiftKey ? 0.18 : 0.08
    const move: Record<string, [number, number, number]> = {
      ArrowLeft: [-turn, 0, 1],
      ArrowRight: [turn, 0, 1],
      ArrowUp: [0, -turn, 1],
      ArrowDown: [0, turn, 1],
      '-': [0, 0, 1.12],
      _: [0, 0, 1.12],
      '+': [0, 0, 0.88],
      '=': [0, 0, 0.88],
    }
    const delta = move[event.key]
    if (!delta) return
    event.preventDefault()
    const offset = view.camera.position.clone().sub(view.controls.target)
    const spherical = new THREE.Spherical().setFromVector3(offset)
    spherical.theta += delta[0]
    spherical.phi = Math.min(Math.PI - 0.08, Math.max(0.08, spherical.phi + delta[1]))
    spherical.radius = Math.min(spherical.radius * 8, Math.max(spherical.radius / 8, spherical.radius * delta[2]))
    offset.setFromSpherical(spherical)
    view.camera.position.copy(view.controls.target).add(offset)
    view.controls.update()
    view.render()
  }

  return (
    <div className="cloud">
      <div
        className="cloud-stage"
        ref={stageRef}
        tabIndex={0}
        aria-label="SfM point cloud. Arrow keys rotate it. Plus and minus zoom. The view uses Z up."
        onKeyDown={onKeyDown}
      >
        <canvas ref={canvasRef} />
      </div>
      <div className="cloud-controls">
        <button type="button" onClick={reset}>
          Reset
        </button>
        <p>
          {failed
            ? 'The point cloud file did not load. The registered map and the PLY download remain available.'
            : count == null
              ? 'Loading structure_world.ply…'
              : `${count} points from structure_world.ply. Drag to rotate, scroll or pinch to zoom.`}
        </p>
      </div>
    </div>
  )
}
