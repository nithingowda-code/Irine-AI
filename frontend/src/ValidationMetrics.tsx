import { useState } from "react";

interface ValidationReport {
  dataset: string;
  image_count: number;
  model: string;
  metrics: Record<string, number>;
}

export default function ValidationMetrics() {
  const [report, setReport] = useState<ValidationReport | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function evaluate() {
    setLoading(true);
    setError("");
    try {
      const response = await fetch("/api/evaluation/demo", { method: "POST" });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail ?? "Validation failed.");
      setReport(body as ValidationReport);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Validation failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="panel-card space-y-4 p-5" aria-labelledby="validation-title">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 id="validation-title" className="text-sm font-semibold text-white">Model validation metrics</h2>
          <p className="mt-1 text-xs text-slate-400">Evaluate best.pt on the bundled labeled synthetic dataset.</p>
        </div>
        <button type="button" className="btn-secondary" disabled={loading} onClick={() => void evaluate()}>
          {loading ? "Evaluating…" : "Evaluate sample dataset"}
        </button>
      </div>
      {error && <p role="alert" className="text-sm text-rose-400">{error}</p>}
      {report && <div aria-live="polite" className="space-y-3">
        <div className="grid grid-cols-3 gap-3">
          {([['precision', 'Precision'], ['recall', 'Recall'], ['f1', 'F1 score']] as const).map(([key, label]) => (
            <div key={key} className="rounded-lg border border-white/10 bg-white/[0.03] p-3">
              <div className="text-xs text-slate-400">{label}</div>
              <div className="mt-1 text-xl font-semibold text-accent">{(report.metrics[key] * 100).toFixed(1)}%</div>
            </div>
          ))}
        </div>
        <p className="text-xs text-slate-400">{report.dataset} · {report.image_count} images · {report.model}</p>
      </div>}
      <p className="text-xs text-slate-500">Synthetic demo scores are not a measure of real-world accuracy.</p>
    </section>
  );
}
