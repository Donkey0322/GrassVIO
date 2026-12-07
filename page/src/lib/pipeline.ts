import { ROUTES, sectionPath, type RoutePath } from './paths.ts'

export type PipelineLane = 'capture' | 'sfm' | 'visual' | 'imu' | 'merge'

export type PipelineNode = {
  id: string
  label: string
  formula?: string
  to: string
  lane: PipelineLane
}

export type PageSection = {
  id: string
  label: string
}

export function node(id: string, label: string, path: RoutePath, section: string, lane: PipelineLane, formula?: string): PipelineNode {
  return { id, label, formula, to: sectionPath(path, section), lane }
}

export const PIPELINE_NODES = {
  recording: node('recording', 'Recording', ROUTES.data, 'capture', 'capture'),
  rgb: node('rgb', 'RGB', ROUTES.data, 'rgb', 'capture', 'I'),
  depth: node('depth', 'Depth', ROUTES.data, 'depth', 'capture', "D̂'"),
  imu: node('imu', 'IMU', ROUTES.data, 'imu', 'capture', 'a, α'),
  matchingSfm: node('matching-sfm', 'Descriptor Matching & Lowe’s Ratio Test', ROUTES.features, 'matching', 'sfm'),
  matchingVisual: node('matching-visual', 'Descriptor Matching & Lowe’s Ratio Test', ROUTES.features, 'matching', 'visual'),
  mapping: node('mapping', 'Mapping', ROUTES.features, 'depth-mapping', 'visual', "f(D̂', K, K_D)"),
  sampling: node('sampling', 'Sampling', ROUTES.features, 'depth-sampling', 'visual', 'Ẑ'),
  reliability: node('reliability', 'Landmark Reliability', ROUTES.reliability, 'scoring', 'visual'),
  backprojection: node('backprojection', 'Backprojection', ROUTES.features, 'backprojection', 'visual', 'P = Z K⁻¹ p̃'),
  pnp: node('pnp', 'PnP + RANSAC', ROUTES.features, 'pnp', 'visual'),
  poseChaining: node('pose-chaining', 'Physical Motion Transform', ROUTES.features, 'pose-chaining', 'visual', 'Rᵛ, ΔCᵛ'),
  sfm: node('sfm', 'Structure from Motion', ROUTES.trajectories, 'sfm', 'sfm'),
  imuIntegration: node('imu-integration', 'Integration', ROUTES.trajectories, 'imu-integration', 'imu', '∫'),
  imuTransform: node('imu-transform', 'Physical Motion Transform', ROUTES.trajectories, 'world-frame', 'imu', 'Rⁱ, ΔCⁱ'),
  fusion: node('fusion', 'Sensor Fusion', ROUTES.trajectories, 'assisted-estimates', 'merge'),
  trajectory: node('trajectory', 'Camera Trajectory', ROUTES.trajectories, 'trajectory-comparison', 'merge'),
} as const

export const PAGE_SECTIONS: Record<string, PageSection[]> = {
  [ROUTES.data]: [
    { id: 'capture', label: 'Capture setup' },
    { id: 'rgb', label: 'RGB' },
    { id: 'depth', label: 'Depth' },
    { id: 'imu', label: 'IMU' },
    { id: 'timestamps', label: 'Timestamps and sync' },
    { id: 'calibration', label: 'Intrinsics and extrinsics' },
    { id: 'condition-labels', label: 'Wind and illumination labels' },
    { id: 'moving-shadow', label: 'A moving shadow, recorded' },
    { id: 'dataset-index', label: 'Dataset index' },
  ],
  [ROUTES.features]: [
    { id: 'matching', label: 'Descriptor matching' },
    { id: 'depth-mapping', label: 'Depth mapping' },
    { id: 'depth-sampling', label: 'Depth sampling' },
    { id: 'backprojection', label: 'Backprojection' },
    { id: 'pnp', label: 'PnP + RANSAC' },
    { id: 'pose-chaining', label: 'Physical motion transform' },
    { id: 'six-axes', label: 'Six motion axes' },
    { id: 'combined-motion', label: 'Combined motion' },
    { id: 'across-recordings', label: 'Across recordings' },
    { id: 'lighting', label: 'Lighting changes' },
    { id: 'metrics', label: 'Precision, pose success, rotation error' },
  ],
  [ROUTES.reliability]: [
    { id: 'scoring', label: 'Reliability score' },
    { id: 'residual', label: 'Residual versus static prediction' },
    { id: 'neighborhood', label: 'Neighborhood cues' },
    { id: 'persistence', label: 'Temporal persistence' },
    { id: 'active-cues', label: 'Cues used in each experiment' },
    { id: 'mixed-corruption', label: 'Full score against the residual alone' },
  ],
  [ROUTES.wind]: [
    { id: 'explore', label: 'Explore the matches' },
    { id: 'replay', label: 'Replay the experiment' },
    { id: 'filter-conditions', label: 'When filtering helps' },
    { id: 'priors', label: 'Prior conditions' },
    { id: 'real-recordings', label: 'Real recordings' },
  ],
  [ROUTES.trajectories]: [
    { id: 'sfm', label: 'Structure from Motion' },
    { id: 'sfm-recordings', label: 'Three SfM recordings' },
    { id: 'imu-integration', label: 'IMU integration' },
    { id: 'frame-to-frame-motion', label: 'Frame-to-frame motion' },
    { id: 'world-frame', label: 'World frame and physical transform' },
    { id: 'assisted-estimates', label: 'Sensor fusion / assisted estimates' },
    { id: 'trajectory-comparison', label: 'Camera trajectory comparison' },
    { id: 'depth-map', label: 'Registered depth map' },
  ],
  [ROUTES.discussion]: [
    { id: 'descriptor-failure', label: 'When descriptors fail' },
    { id: 'prior-bias', label: 'Prior bias and filtering' },
    { id: 'random-baseline', label: 'Against a random baseline' },
    { id: 'development-cases', label: 'How often filtering helps' },
    { id: 'no-independent-truth', label: 'What real recordings can support' },
  ],
  [ROUTES.resources]: [
    { id: 'github', label: 'Code' },
    { id: 'reports', label: 'Reports and technical PDFs' },
    { id: 'media', label: 'Selected media and tables' },
    { id: 'technical', label: 'Technical references' },
    { id: 'reproduce', label: 'Reproduce' },
    { id: 'extensions', label: 'Follow-on studies' },
  ],
}

export const NAV = [
  { label: 'Overview', to: ROUTES.overview },
  { label: 'Pipeline', to: ROUTES.pipeline },
  {
    label: 'Results',
    children: [
      { label: 'Features', to: ROUTES.features },
      { label: 'Wind', to: ROUTES.wind },
      { label: 'Trajectories', to: ROUTES.trajectories },
    ],
  },
  { label: 'Discussion', to: ROUTES.discussion },
  { label: 'Resources', to: ROUTES.resources },
] as const
