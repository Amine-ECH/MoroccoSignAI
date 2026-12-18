/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx,ts,tsx}'],
  theme: {
    extend: {
      colors: {
        paper: '#F6F3EC',
        recessed: '#EFECE4',
        hairline: '#D8D1C5',
        ink: '#171C21',
        muted: '#55606B',
        cedar: '#0B5D3B',
        crimson: '#9E2A2B',
        ochre: '#B4690E',
      },
      fontFamily: {
        sans: ['"IBM Plex Sans"', 'system-ui', 'sans-serif'],
        mono: ['"IBM Plex Mono"', 'ui-monospace', 'monospace'],
        arabic: ['"IBM Plex Sans Arabic"', 'Tahoma', 'sans-serif'],
      },
    },
  },
  plugins: [],
}
