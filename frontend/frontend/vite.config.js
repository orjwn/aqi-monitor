import react from '@vitejs/plugin-react'
import autoprefixer from 'autoprefixer'
import tailwindcss from 'tailwindcss'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react()],
  css: {
    postcss: {
      plugins: [
        tailwindcss({ content: ['./index.html', './src/**/*.{js,jsx}'] }),
        autoprefixer(),
      ],
    },
  },
})
