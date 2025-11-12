import { motion } from "framer-motion";
import { CheckCircle, TriangleAlert } from "lucide-react";

interface AnimatedBadgeProps {
  status: "normal" | "pneumonia";
}

export function AnimatedBadge({ status }: AnimatedBadgeProps) {
  const isNormal = status === "normal";
  const Icon = isNormal ? CheckCircle : TriangleAlert;
  const text = isNormal ? "Normal" : "Pneumonia Detected";
  const accent = isNormal ? "success" : "alert";

  const colorClasses = isNormal
    ? "border-success/30 bg-success/10 text-success"
    : "border-alert/30 bg-alert/10 text-alert";

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ type: "spring", stiffness: 140, damping: 18 }}
      className={`inline-flex items-center gap-3 rounded-full px-4 py-2 text-sm font-medium uppercase tracking-wide shadow-glow ${colorClasses}`}
    >
      <Icon className="h-4 w-4" />
      {text}
    </motion.div>
  );
}

