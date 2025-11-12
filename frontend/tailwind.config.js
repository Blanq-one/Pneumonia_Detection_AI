/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        background: "#0F1419",
        primary: "#0066FF",
        success: "#00D084",
        alert: "#FF6B5B",
        textPrimary: "#FFFFFF",
        textSecondary: "#E8EAED",
        card: "rgba(255,255,255,0.05)",
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "sans-serif"],
      },
      boxShadow: {
        glow: "0 0 20px rgba(0,102,255,0.3)",
        glass: "0 35px 80px rgba(0,0,0,0.45)",
      },
      backdropBlur: {
        xl: "18px",
      },
      maxWidth: {
        content: "1400px",
      },
    },
  },
  plugins: [],
};

