import { motion, useAnimation } from "framer-motion";
import { useEffect } from "react";

interface ConfidenceGaugeProps {
  confidence: number; // between 0 and 1
  status: "normal" | "pneumonia";
}

export function ConfidenceGauge({ confidence, status }: ConfidenceGaugeProps) {
  const controls = useAnimation();
  const percentage = Math.min(100, Math.max(0, confidence * 100));
  const accent = status === "normal" ? "#00D084" : "#FF6B5B";

  useEffect(() => {
    const target = percentage * 3.6;
    controls.start({
      "--angle": `${target}deg`,
      transition: { duration: 1.2, ease: "easeInOut" },
    });
  }, [percentage, controls]);

  return (
    <div className="flex flex-col items-center gap-4">
      <motion.div
        initial={{ "--angle": "0deg" } as any}
        animate={controls}
        className="relative flex h-48 w-48 items-center justify-center rounded-full bg-gradient-to-br from-white/10 to-white/5 shadow-glow"
        style={{
          background:
            "linear-gradient(145deg, rgba(255,255,255,0.08), rgba(0,0,0,0.35))",
        }}
      >
        <motion.div
          className="absolute inset-[14px] rounded-full"
          style={{
            background: `conic-gradient(${accent} var(--angle), rgba(255,255,255,0.06) var(--angle))`,
          }}
        />
        <div className="absolute inset-[38px] rounded-full bg-background/90 backdrop-blur-xl border border-white/10 flex items-center justify-center">
          <motion.span
            className="text-5xl font-semibold text-textPrimary"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ delay: 0.4 }}
          >
            {percentage.toFixed(0)}%
          </motion.span>
        </div>
        <motion.span
          className="absolute bottom-3 text-sm uppercase tracking-[0.2em] text-textSecondary/80"
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.6 }}
        >
          Confidence
        </motion.span>
      </motion.div>
    </div>
  );
}

