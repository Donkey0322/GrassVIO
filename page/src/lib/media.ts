import { publicUrl } from './paths.ts'

export type Still = {
  src: string
  alt: string
  caption: string
}

export const STILLS = {
  hero: {
    src: publicUrl('media/hero-still.jpg'),
    alt: 'RealSense RGB frame of a sunny lawn, recording 20260926_102608b frame 20.',
    caption:
      'Intel RealSense D455f RGB · 20260926_102608b · frame 20 · 640×480. Source RGB used in the descriptor and two-frame VO study.',
  },
  windTripod: {
    src: publicUrl('media/wind-tripod-still.jpg'),
    alt: 'Tripod RGB frame of a lawn with fallen leaves, recording 20261106_084741 frame 126.',
    caption:
      'Camera still, vegetation moving · 20261106_084741 · frame 126. L03 leaf-base review uses this clip.',
  },
  windHandheld: {
    src: publicUrl('media/wind-handheld-still.jpg'),
    alt: 'Handheld RGB frame of a leaf-covered lawn, recording 20261106_085224 frame 95.',
    caption:
      'Handheld wind · 20261106_085224 · frame 95, start of reviewed segment f95–209.',
  },
  trajectory: {
    src: publicUrl('media/trajectory-still.jpg'),
    alt: 'Handheld RGB frame of a frosted lawn and houses, recording 20261119_073137 frame 2.',
    caption:
      'World-frame anchor · 20261119_073137 · frame 2. Shared by SIFT RGB-D, assisted IMU, and SfM.',
  },
} as const satisfies Record<string, Still>

export const PIPELINE_PDF = publicUrl('media/GrassVIO_pipeline.pdf')
