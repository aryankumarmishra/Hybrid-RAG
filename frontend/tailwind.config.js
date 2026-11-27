/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  darkMode: 'class',
  theme: { extend: { fontFamily: { sans: ['Inter Variable', 'system-ui', 'sans-serif'] } } },
}
