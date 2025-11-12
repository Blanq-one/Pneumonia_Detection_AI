import {
  ChangeEvent,
  DragEvent,
  useCallback,
  useMemo,
  useRef,
  useState,
} from "react";
import { motion } from "framer-motion";
import {
  ArrowLeftRight,
  Download,
  Loader2,
  Menu,
  PlusCircle,
  Printer,
  Share2,
  UploadCloud,
} from "lucide-react";
import { AnimatedBadge } from "./components/AnimatedBadge";
import { ConfidenceGauge } from "./components/ConfidenceGauge";

const API_BASE = import.meta.env.VITE_API_BASE ?? "/api";

type AnalysisStatus = "idle" | "processing" | "complete" | "error";

interface AnalysisResult {
  label: string;
  confidence: number;
  probabilities: Record<string, number>;
  heatmapUrl: string | null;
  processingMs: number;
  generatedAt: string;
}

interface ImageMeta {
  width: number;
  height: number;
  sizeMB: string;
}

const formatPercent = (value: number) => `${(value * 100).toFixed(1)}%`;

function App() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [status, setStatus] = useState<AnalysisStatus>("idle");
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [imageMeta, setImageMeta] = useState<ImageMeta | null>(null);
  const [showHeatmap, setShowHeatmap] = useState(true);

  const resetState = useCallback(() => {
    setStatus("idle");
    setResult(null);
    setError(null);
    setShowHeatmap(true);
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    setPreviewUrl(null);
    setImageMeta(null);
  }, [previewUrl]);

  const loadMeta = useCallback((file: File, objectUrl: string) => {
    const img = new Image();
    img.onload = () => {
      setImageMeta({
        width: img.width,
        height: img.height,
        sizeMB: (file.size / (1024 * 1024)).toFixed(2),
      });
    };
    img.src = objectUrl;
  }, []);

  const analyze = useCallback(async (file: File) => {
    setStatus("processing");
    setError(null);
    try {
      const formData = new FormData();
      formData.append("file", file);
      const response = await fetch(`${API_BASE}/infer`, {
        method: "POST",
        body: formData,
      });
      if (!response.ok) {
        const message = await response.text();
        throw new Error(message || "Inference request failed");
      }
      const data = await response.json();
      setResult({
        label: data.label,
        confidence: data.confidence,
        probabilities: data.probabilities ?? {},
        heatmapUrl: data.heatmap_base64
          ? `data:image/png;base64,${data.heatmap_base64}`
          : null,
        processingMs: data.processing_ms ?? 0,
        generatedAt: new Date().toISOString(),
      });
      setStatus("complete");
    } catch (err) {
      console.error(err);
      setError(
        err instanceof Error ? err.message : "Unexpected error during inference",
      );
      setStatus("error");
    }
  }, []);

  const handleFile = useCallback(
    async (file: File) => {
      if (!file) return;
      resetState();
      const objectUrl = URL.createObjectURL(file);
      setPreviewUrl(objectUrl);
      loadMeta(file, objectUrl);
      await analyze(file);
    },
    [analyze, loadMeta, resetState],
  );

  const onInputChange = useCallback(
    async (event: ChangeEvent<HTMLInputElement>) => {
      const file = event.target.files?.[0];
      if (file) {
        await handleFile(file);
      }
    },
    [handleFile],
  );

  const onDrop = useCallback(
    async (event: DragEvent<HTMLDivElement>) => {
      event.preventDefault();
      const file = event.dataTransfer.files?.[0];
      if (file) {
        await handleFile(file);
      }
    },
    [handleFile],
  );

  const onDragOver = useCallback((event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
  }, []);

  const badgeStatus = useMemo(() => {
    if (status !== "complete" || !result) return null;
    return result.label.toLowerCase() === "pneumonia" ? "pneumonia" : "normal";
  }, [result, status]);

  const probabilities = useMemo(() => {
    return {
      normal: result?.probabilities?.Normal ?? 0,
      pneumonia: result?.probabilities?.Pneumonia ?? 0,
    };
  }, [result?.probabilities]);

  const handleDownloadReport = useCallback(() => {
    if (!result) return;
    const summary = [
      "Pneumonia Detection AI Report",
      `Generated: ${new Date(result.generatedAt).toLocaleString()}`,
      `Diagnosis: ${result.label}`,
      `Confidence: ${(result.confidence * 100).toFixed(2)}%`,
      `Normal probability: ${formatPercent(probabilities.normal)}`,
      `Pneumonia probability: ${formatPercent(probabilities.pneumonia)}`,
      `Processing time: ${(result.processingMs / 1000).toFixed(2)} seconds`,
      "",
      "Clinical note: AI output for clinician augmentation only. Correlate with radiologist review.",
    ].join("\n");
    const blob = new Blob([summary], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "pneumonia_detection_report.txt";
    link.click();
    URL.revokeObjectURL(url);
  }, [probabilities.normal, probabilities.pneumonia, result]);

  const handleShare = useCallback(() => {
    if (!result || typeof navigator.share === "undefined") return;
    navigator
      .share({
        title: "Pneumonia Detection Result",
        text: `AI diagnosis: ${result.label} (${(result.confidence * 100).toFixed(1)}% confidence).`,
      })
      .catch(() => {
        // ignore non-support or cancellation
      });
  }, [result]);

  const loader = (
    <div className="flex items-center justify-center gap-3 rounded-2xl border border-primary/30 bg-primary/10 px-4 py-3 text-sm text-primary">
      <Loader2 className="h-4 w-4 animate-spin" />
      Running inference...
    </div>
  );

  return (
    <div className="min-h-screen text-textPrimary">
      <header className="sticky top-0 z-50 border-b border-white/10 bg-background/80 backdrop-blur-xl">
        <div className="mx-auto flex w-full max-w-content items-center justify-between px-8 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-primary/20 text-primary shadow-glow">
              🩺
            </div>
            <div>
              <h1 className="text-xl font-semibold tracking-wide">
                Pneumonia Detection AI
              </h1>
              <p className="text-sm text-textSecondary/80">
                Explainable chest X-ray analysis
              </p>
            </div>
          </div>
          <div className="flex items-center gap-4">
            <div className="rounded-full border border-white/10 bg-white/5 px-4 py-2 text-sm text-textSecondary/90">
              Krish&apos;s Clinic
            </div>
            <button className="rounded-2xl border border-white/10 bg-white/5 p-2 text-textSecondary transition hover:border-white/30 hover:bg-white/10">
              <Menu className="h-5 w-5" />
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto flex w-full max-w-content flex-col gap-8 px-8 py-10">
        <div className="grid gap-8 lg:grid-cols-[3fr_2fr]">
          <motion.section
            className="glass p-8"
            initial={{ opacity: 0, y: 30 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6 }}
          >
            <div className="mb-6 flex flex-wrap items-center justify-between gap-4">
              <div>
                <h2 className="text-2xl font-semibold">Upload Study</h2>
                <p className="text-sm text-textSecondary/70">
                  Drag and drop a chest X-ray (PNG, JPG, DICOM)
                </p>
              </div>
              <div className="flex items-center gap-2 text-xs text-textSecondary/60">
                {["PNG", "JPG", "DICOM"].map((format) => (
                  <span
                    key={format}
                    className="rounded-full border border-white/10 px-3 py-1"
                  >
                    {format}
                  </span>
                ))}
              </div>
            </div>

            <input
              ref={fileInputRef}
              type="file"
              accept="image/png,image/jpeg"
              hidden
              onChange={onInputChange}
            />

            <motion.div
              whileHover={{ scale: 1.01, boxShadow: "0 0 25px rgba(0,102,255,0.2)" }}
              className="relative flex h-56 cursor-pointer items-center justify-center rounded-3xl border border-dashed border-white/20 bg-white/5 transition"
              onClick={() => fileInputRef.current?.click()}
              onDrop={onDrop}
              onDragOver={onDragOver}
            >
              <motion.div
                animate={{
                  boxShadow: [
                    "0 0 0px rgba(0,102,255,0.35)",
                    "0 0 25px rgba(0,102,255,0.25)",
                    "0 0 0px rgba(0,102,255,0.35)",
                  ],
                }}
                transition={{ duration: 3, repeat: Infinity }}
                className="flex flex-col items-center gap-3 rounded-2xl border border-white/15 bg-background/70 px-10 py-8 text-center"
              >
                <UploadCloud className="h-10 w-10 text-primary" />
                <div className="space-y-1">
                  <p className="text-base font-medium">
                    Drop your DICOM export or browse files
                  </p>
                  <p className="text-sm text-textSecondary/70">
                    Max 50MB • Anterior-posterior or PA views preferred
                  </p>
                </div>
                <button className="rounded-full bg-primary/20 px-4 py-1 text-xs font-medium text-primary hover:bg-primary/30">
                  Select File
                </button>
              </motion.div>
            </motion.div>

            <motion.div
              className="mt-8 glass overflow-hidden"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.2 }}
            >
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 px-6 py-4">
                <div>
                  <h3 className="text-lg font-semibold">Study Preview</h3>
                  <p className="text-xs text-textSecondary/60">
                    {imageMeta
                      ? `Dimensions: ${imageMeta.width} × ${imageMeta.height} • File size: ${imageMeta.sizeMB} MB`
                      : "Upload an X-ray to inspect dimensions and metadata."}
                  </p>
                </div>
                <span className="rounded-full bg-white/10 px-3 py-1 text-xs text-textSecondary">
                  {result
                    ? `Processed ${new Date(result.generatedAt).toLocaleTimeString()}`
                    : "Awaiting upload"}
                </span>
              </div>
              <div className="grid gap-4 p-6 lg:grid-cols-2">
                <div className="relative overflow-hidden rounded-2xl border border-white/10">
                  {previewUrl ? (
                    <img
                      src={previewUrl}
                      alt="X-ray preview"
                      className="w-full object-cover"
                    />
                  ) : (
                    <div className="flex h-full min-h-[220px] items-center justify-center text-sm text-textSecondary/60">
                      Upload a study to preview
                    </div>
                  )}
                  <div className="absolute bottom-0 left-0 right-0 bg-gradient-to-t from-black/80 to-transparent p-4 text-xs text-textSecondary">
                    <span>Uploaded image</span>
                  </div>
                </div>
                <div className="flex flex-col justify-center gap-3 text-sm text-textSecondary/80">
                  <div className="rounded-2xl border border-white/5 bg-white/5 p-4">
                    <p className="text-xs uppercase tracking-wide text-textSecondary/60">
                      Acquisition Notes
                    </p>
                    <p>
                      Provide AP or PA chest radiographs. Ensure patient ID is removed
                      before uploading to comply with privacy policies.
                    </p>
                  </div>
                  <div className="rounded-2xl border border-white/5 bg-white/5 p-4">
                    <p className="text-xs uppercase tracking-wide text-textSecondary/60">
                      Workflow Tips
                    </p>
                    <p>
                      After AI triage, consult the radiology team for confirmation. Use
                      the AI report to augment—not replace—clinical judgement.
                    </p>
                  </div>
                  {status === "processing" && loader}
                  {error && (
                    <div className="rounded-2xl border border-alert/30 bg-alert/10 px-4 py-3 text-sm text-alert">
                      {error}
                    </div>
                  )}
                </div>
              </div>
            </motion.div>
          </motion.section>

          <motion.section
            className="glass flex flex-col gap-6 p-8"
            initial={{ opacity: 0, y: 30 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.1, duration: 0.6 }}
          >
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <h2 className="text-2xl font-semibold">AI Analysis</h2>
                <p className="text-sm text-textSecondary/70">
                  Explainable inference powered by ResNet34 + Grad-CAM
                </p>
              </div>
              {badgeStatus ? (
                <AnimatedBadge status={badgeStatus} />
              ) : (
                <div className="rounded-full border border-white/10 bg-white/10 px-4 py-2 text-xs text-textSecondary/70">
                  {status === "processing"
                    ? "Analyzing study..."
                    : "Awaiting inference"}
                </div>
              )}
            </div>

            {status === "complete" && result ? (
              <ConfidenceGauge
                confidence={result.confidence}
                status={badgeStatus ?? "normal"}
              />
            ) : (
              <div className="flex h-48 items-center justify-center rounded-3xl border border-white/10 bg-white/5 text-sm text-textSecondary/60">
                Upload an image and run inference to view confidence metrics.
              </div>
            )}

            <div className="space-y-4">
              <div className="flex items-center justify-between rounded-2xl border border-white/10 bg-white/5 p-4 text-sm text-textSecondary/80">
                <span>Processing Time</span>
                <span className="font-medium text-textSecondary">
                  {result
                    ? `${(result.processingMs / 1000).toFixed(2)} seconds`
                    : "—"}
                </span>
              </div>
              <div className="flex items-center justify-between rounded-2xl border border-white/10 bg-white/5 p-4 text-sm text-textSecondary/80">
                <span>Model Version</span>
                <span className="font-medium text-textSecondary">v1.0.0 (ResNet34)</span>
              </div>
            </div>

            <div className="rounded-3xl border border-white/10 bg-white/5 p-5">
              <div className="mb-4 flex items-center justify-between">
                <h3 className="text-lg font-semibold">Grad-CAM Explanation</h3>
                <button
                  className="flex items-center gap-2 rounded-full border border-white/10 bg-white/10 px-3 py-1 text-xs text-textSecondary transition hover:border-white/30 hover:bg-white/20"
                  onClick={() => setShowHeatmap((prev) => !prev)}
                  disabled={!previewUrl && !result?.heatmapUrl}
                >
                  <ArrowLeftRight className="h-4 w-4" />
                  Toggle view
                </button>
              </div>
              <div className="overflow-hidden rounded-2xl border border-white/10">
                {result?.heatmapUrl || previewUrl ? (
                  <img
                    src={
                      showHeatmap && result?.heatmapUrl ? result.heatmapUrl : previewUrl ?? ""
                    }
                    alt="Grad-CAM overlay"
                    className="w-full object-cover"
                  />
                ) : (
                  <div className="flex h-64 items-center justify-center text-sm text-textSecondary/60">
                    Grad-CAM will appear here after inference.
                  </div>
                )}
              </div>
              <div className="mt-3 flex flex-wrap items-center justify-between gap-3 text-xs text-textSecondary/65">
                <div className="flex items-center gap-3">
                  <span className="flex items-center gap-2">
                    <span className="h-3 w-3 rounded-full bg-alert" />
                    High activation
                  </span>
                  <span className="flex items-center gap-2">
                    <span className="h-3 w-3 rounded-full bg-yellow-400" />
                    Moderate
                  </span>
                  <span className="flex items-center gap-2">
                    <span className="h-3 w-3 rounded-full bg-blue-500" />
                    Low
                  </span>
                </div>
                <span>
                  Focus: {result ? (result.label === "Pneumonia" ? "Potential infiltrate" : "No suspicious region") : "Awaiting analysis"}
                </span>
              </div>
            </div>

            <div className="grid gap-3 rounded-3xl border border-white/10 bg-white/5 p-5 text-sm text-textSecondary/80">
              <div className="flex items-center justify-between">
                <span>Pneumonia probability</span>
                <div className="relative h-2 w-32 overflow-hidden rounded-full bg-white/10">
                  <div
                    className="absolute inset-y-0 left-0 rounded-full bg-alert/80"
                    style={{ width: `${probabilities.pneumonia * 100}%` }}
                  />
                </div>
                <span className="text-xs text-alert/80">
                  {formatPercent(probabilities.pneumonia)}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span>Normal probability</span>
                <div className="relative h-2 w-32 overflow-hidden rounded-full bg-white/10">
                  <div
                    className="absolute inset-y-0 left-0 rounded-full bg-success/70"
                    style={{ width: `${probabilities.normal * 100}%` }}
                  />
                </div>
                <span className="text-xs text-success/80">
                  {formatPercent(probabilities.normal)}
                </span>
              </div>
            </div>

            <div className="flex flex-wrap gap-3">
              <button
                className="flex flex-1 items-center justify-center gap-2 rounded-2xl bg-primary/30 px-4 py-3 text-sm font-semibold text-primary shadow-glow transition hover:bg-primary/40 disabled:cursor-not-allowed disabled:opacity-50"
                onClick={handleDownloadReport}
                disabled={!result}
              >
                <Download className="h-4 w-4" />
                Download Report
              </button>
              <button className="flex items-center gap-2 rounded-2xl border border-white/10 bg-white/5 px-4 py-3 text-sm text-textSecondary transition hover:border-white/30 hover:bg-white/10">
                <Printer className="h-4 w-4" />
                Print
              </button>
              <button
                className="flex items-center gap-2 rounded-2xl border border-white/10 bg-white/5 px-4 py-3 text-sm text-textSecondary transition hover:border-white/30 hover:bg-white/10 disabled:cursor-not-allowed disabled:opacity-50"
                onClick={handleShare}
                disabled={!result || typeof navigator.share === "undefined"}
              >
                <Share2 className="h-4 w-4" />
                Share
              </button>
              <button
                className="flex items-center gap-2 rounded-2xl border border-white/10 bg-white/5 px-4 py-3 text-sm text-textSecondary transition hover:border-white/30 hover:bg-white/10"
                onClick={resetState}
              >
                <PlusCircle className="h-4 w-4" />
                New Scan
              </button>
            </div>

            <p className="rounded-2xl border border-white/5 bg-white/5 p-4 text-xs leading-relaxed text-textSecondary/70">
              <strong>Clinical Disclaimer:</strong> Pneumonia Detection AI is intended for
              clinician augmentation. Review findings with radiologist interpretation and
              patient history prior to clinical decision-making.
            </p>
          </motion.section>
        </div>
      </main>
    </div>
  );
}

export default App;

