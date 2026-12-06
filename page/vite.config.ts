import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// GitHub Pages project site: https://<user>.github.io/GrassVIO/
export default defineConfig({
  base: '/GrassVIO/',
  plugins: [react()],
  server: {
    port: 5173,
    open: '/GrassVIO/',
  },
  preview: {
    port: 4173,
    open: '/GrassVIO/',
  },
})
