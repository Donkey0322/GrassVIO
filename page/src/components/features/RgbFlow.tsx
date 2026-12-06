import { useId, useState } from 'react'
import { Link } from 'react-router-dom'
import { Formula } from '../content/Formula.tsx'
import { publicUrl, ROUTES, sectionPath } from '../../lib/paths.ts'

const RGB = publicUrl('media/wind-tripod-still.jpg')
const RAW = publicUrl('media/depth/20261106_084741_f000126_depth.jpg')
const ALIGNED = publicUrl('media/depth/20261106_084741_f000126_depth_on_rgb.jpg')

const COLOR = { fx: 385.305, fy: 384.566, cx: 323.055, cy: 250.531 }
const POINT_A = { u: 320, v: 320, label: 'A' }
const POINT_B = { u: 16, v: 240, label: 'B' }
const RAY_START = { x: 48, y: 132 }
const RAY_END = { x: 300, y: 28 }

type View = 'rgb' | 'aligned' | 'raw'

const VIEWS: { id: View; label: string; src: string; alt: string }[] = [
  {
    id: 'rgb',
    label: 'RGB',
    src: RGB,
    alt: 'RGB frame 126 of the fixed-camera lawn recording.',
  },
  {
    id: 'aligned',
    label: 'Depth on RGB',
    src: ALIGNED,
    alt: 'Stereo depth projected onto the RGB camera for the same frame. Black pixels have no depth.',
  },
  {
    id: 'raw',
    label: 'Raw depth',
    src: RAW,
    alt: 'Colorized stereo depth for the same frame, still in the depth camera’s pixel grid.',
  },
]

export function DepthMappingDemo() {
  const [view, setView] = useState<View>('aligned')
  const current = VIEWS.find((item) => item.id === view) ?? VIEWS[1]
  return (
    <div className="flow-demo">
      <div className="axis-switch" role="group" aria-label="Depth mapping view">
        {VIEWS.map((item) => (
          <button key={item.id} type="button" aria-pressed={view === item.id} onClick={() => setView(item.id)}>
            {item.label}
          </button>
        ))}
      </div>
      <div className="flow-pair">
        <figure className="still">
          <img src={current.src} alt={current.alt} width={640} height={480} />
          <figcaption>
            {view === 'raw'
              ? 'Raw stereo depth, still on the depth camera’s grid. Warm is near, cool is far, black is missing. Display scale 0.2–2.5 m.'
              : view === 'aligned'
                ? 'The same depths written into the RGB pixel grid. A matched point can be sampled only after this step.'
                : 'The color frame the descriptors see. Its pixels are not the depth camera’s pixels.'}
          </figcaption>
        </figure>
        <figure className="still flow-zoom">
          <img src={current.src} alt="" width={640} height={480} />
          <figcaption>Enlarged patch of the same picture, around teaching marker A. Not a separate measurement.</figcaption>
        </figure>
      </div>
    </div>
  )
}

export function DepthSamplingDemo() {
  const [which, setWhich] = useState<'A' | 'B'>('A')
  const point = which === 'A' ? POINT_A : POINT_B
  return (
    <div className="flow-demo">
      <div className="axis-switch" role="group" aria-label="Sample pixel">
        <button type="button" aria-pressed={which === 'A'} onClick={() => setWhich('A')}>
          Point A, colored depth
        </button>
        <button type="button" aria-pressed={which === 'B'} onClick={() => setWhich('B')}>
          Point B, missing depth
        </button>
      </div>
      <div className="flow-pair">
        <MarkFrame src={RGB} alt="RGB frame with the selected teaching marker." point={point} />
        <MarkFrame src={ALIGNED} alt="Aligned depth with the same teaching marker." point={point} />
      </div>
      <p className="replay-readout" data-sample={which}>
        Pixel ({point.u}, {point.v}) on both pictures.{' '}
        {which === 'A'
          ? 'Point A sits on colored lawn in the aligned-depth picture, so this location is treated as having a depth. The colorized JPEG does not supply the meter value.'
          : 'Point B sits on the black border of the aligned-depth picture. Missing depth stays blank. Pose estimation does not invent a Z.'}
      </p>
    </div>
  )
}

function MarkFrame({
  src,
  alt,
  point,
}: {
  src: string
  alt: string
  point: { u: number; v: number; label: string }
}) {
  return (
    <figure className="still mark-frame">
      <img src={src} alt={alt} width={640} height={480} />
      <span
        className="mark"
        style={{ left: `${(point.u / 640) * 100}%`, top: `${(point.v / 480) * 100}%` }}
      >
        {point.label}
      </span>
    </figure>
  )
}

export function BackprojectionDemo() {
  const sliderId = useId()
  const [depthM, setDepthM] = useState(1)
  const x = (POINT_A.u - COLOR.cx) / COLOR.fx
  const y = (POINT_A.v - COLOR.cy) / COLOR.fy
  const px = depthM * x
  const py = depthM * y
  const ray = depthM * Math.hypot(x, y, 1)
  const span = (depthM - 0.4) / 1.8
  const along = 0.08 + span * 0.84
  const pointX = RAY_START.x + (RAY_END.x - RAY_START.x) * along
  const pointY = RAY_START.y + (RAY_END.y - RAY_START.y) * along

  function setFromPointer(event: { currentTarget: HTMLInputElement; clientX: number }) {
    const rect = event.currentTarget.getBoundingClientRect()
    if (rect.width <= 0) return
    const fraction = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width))
    setDepthM(Number((0.4 + fraction * 1.8).toFixed(2)))
  }

  return (
    <div className="flow-demo flow-split">
      <figure className="ray-figure">
        <svg viewBox="0 0 360 196" role="img" aria-label="Teaching diagram. Z runs along the optical axis. The point stays on the slanted ray, and depth only slides it along that ray.">
          <line className="axis" x1={RAY_START.x} y1={RAY_START.y} x2="328" y2={RAY_START.y} strokeDasharray="5 4" />
          <text x="308" y={RAY_START.y - 10}>Z</text>
          <line x1={RAY_START.x} y1={RAY_START.y} x2={RAY_END.x} y2={RAY_END.y} />
          <text x={RAY_END.x - 28} y={RAY_END.y + 16}>Ray</text>
          <rect x="30" y="110" width="36" height="44" />
          <text x="24" y="172">Camera</text>
          <circle className="ray-point" cx={pointX} cy={pointY} r="6" />
        </svg>
        <figcaption>
          Teaching sketch for marker A, not a measured depth. The dashed line is Z, depth
          along the optical axis. The point stays on the slanted ray; its distance along
          that ray is longer than Z when the pixel is off center.
        </figcaption>
      </figure>
      <div>
        <Formula
          tex="P = Z K^{-1}\tilde{p}"
          label="Backprojection. P equals Z times K inverse times p tilde."
        />
        <label className="replay-seek" htmlFor={sliderId}>
          Teaching depth Z
          <input
            id={sliderId}
            type="range"
            min={0.4}
            max={2.2}
            step={0.05}
            value={depthM}
            aria-valuetext={`${depthM.toFixed(2)} meters, teaching depth, not a measurement from the colorized image`}
            onChange={(event) => setDepthM(Number(event.target.value))}
            onPointerDown={setFromPointer}
            onPointerMove={(event) => {
              if (event.buttons !== 1) return
              setFromPointer(event)
            }}
            onKeyDown={(event) => {
              if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight' && event.key !== 'Home' && event.key !== 'End') return
              event.preventDefault()
              const step = event.shiftKey ? 0.2 : 0.05
              if (event.key === 'Home') setDepthM(0.4)
              else if (event.key === 'End') setDepthM(2.2)
              else setDepthM((value) => clamp(value + (event.key === 'ArrowRight' ? step : -step), 0.4, 2.2))
            }}
          />
        </label>
        <p className="replay-readout" data-z={depthM.toFixed(2)}>
          Marker A at pixel ({POINT_A.u}, {POINT_A.v}). Published color intrinsics, Z ={' '}
          {depthM.toFixed(2)} m. Camera-frame point ({px.toFixed(3)}, {py.toFixed(3)}, {depthM.toFixed(2)}) m.
          Distance along the ray {ray.toFixed(3)} m. This Z is the slider, not a depth read from the JPEG.
        </p>
      </div>
    </div>
  )
}

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, Number(value.toFixed(2))))
}

export function PnpDemo() {
  const [showOutliers, setShowOutliers] = useState(true)
  return (
    <div className="flow-demo">
      <div className="axis-switch" role="group" aria-label="Correspondence view">
        <button type="button" aria-pressed={!showOutliers} onClick={() => setShowOutliers(false)}>
          Inliers only
        </button>
        <button type="button" aria-pressed={showOutliers} onClick={() => setShowOutliers(true)}>
          Inliers and outliers
        </button>
      </div>
      <figure className="ray-figure">
        <svg viewBox="0 0 520 180" role="img" aria-label="Teaching sketch of 3D points projecting into the next frame. Outliers do not meet the same camera motion.">
          <rect x="300" y="28" width="150" height="100" />
          <text x="308" y="22">Next frame</text>
          <circle cx="70" cy="70" r="5" className="inlier" />
          <circle cx="110" cy="96" r="5" className="inlier" />
          <circle cx="150" cy="58" r="5" className="inlier" />
          <line x1="70" y1="70" x2="340" y2="58" className="inlier" />
          <line x1="110" y1="96" x2="390" y2="88" className="inlier" />
          <line x1="150" y1="58" x2="430" y2="64" className="inlier" />
          {showOutliers ? (
            <>
              <circle cx="96" cy="40" r="5" className="outlier" />
              <line x1="96" y1="40" x2="410" y2="112" className="outlier" />
            </>
          ) : null}
          <text x="40" y="150">3D points</text>
        </svg>
        <figcaption>
          Teaching sketch, not a trial from the 450-trial grid. One attractive match is not
          a pose. The solver needs a set of 3D–2D pairs that agree. A failed trial is left
          blank, not entered as zero error.
        </figcaption>
      </figure>
      <p>
        <Link to={sectionPath(ROUTES.features, 'six-axes')}>Yaw comparison on the six-axis charts</Link>
      </p>
    </div>
  )
}

export function MotionStepDemo() {
  return (
    <div className="flow-demo flow-split">
      <figure className="ray-figure">
        <svg viewBox="0 0 420 180" role="img" aria-label="Two camera positions and a short path. One arrow moves a point between cameras. The other moves the camera.">
          <rect x="36" y="78" width="28" height="34" />
          <rect x="210" y="48" width="28" height="34" />
          <path d="M50 112 C90 150 160 150 224 82" />
          <text x="70" y="168">Camera path</text>
          <circle cx="300" cy="40" r="5" />
          <text x="312" y="44">Same lawn point</text>
        </svg>
        <figcaption>
          A two-frame pose and a chained trajectory are different scales. The path here is
          a sketch. The walk comparison is on Trajectories.
        </figcaption>
      </figure>
      <div>
        <Formula
          tex="P_1 = R_{10} P_0 + t_{10}"
          label="The same point written in the next camera frame."
        />
        <p>
          That equation moves the point. The camera’s own step is the opposite direction,{' '}
          <span className="formula-inline">ΔC₀ = −R₁₀ᵀ t₁₀</span>, in the same frame
          convention. Units on the walk page are meters.
        </p>
        <p>
          <Link to={sectionPath(ROUTES.trajectories, 'trajectory-comparison')}>Open the three-path comparison</Link>
        </p>
      </div>
    </div>
  )
}
