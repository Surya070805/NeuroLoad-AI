import { useEffect, useRef, useState } from 'react';
import { DashboardHeader } from './DashboardHeader';
import { modelNames, percent } from './dashboardLabels';

type ModelRow = {
  id: string;
  validation: { balanced_accuracy: number; macro_f1: number; roc_auc: number } | null;
  held_out: { balanced_accuracy: number; macro_f1: number; roc_auc: number };
};

type HistoryRow = {
  epoch: number;
  train_loss: number;
  validation_balanced_accuracy?: number;
  val_loss?: number;
};

type Job = {
  job_id: string;
  model_name: string;
  dataset_source: string;
  status: string;
  progress: string;
  elapsed_seconds: number | null;
  error: string | null;
  metrics: {
    accuracy: number;
    balanced_accuracy: number;
    macro_f1: number;
    roc_auc: number | null;
    train_subjects: number;
    test_subjects: number;
    validation_strategy: string;
    source_warning: string;
  } | null;
};

type BootstrapCI = {
  n_subjects: number;
  mean: number;
  std: number;
  confidence: number;
  ci_low: number;
  ci_high: number;
};

type EvalStats = {
  method: string;
  confidence: number;
  held_out_subject_accuracy_ci: Record<string, BootstrapCI>;
  development_loso_subject_accuracy_ci?: Record<string, BootstrapCI> | null;
};

type DatasetOption = { id: string; name: string; has_labels?: boolean };

function LossChart({ history }: { history: HistoryRow[] }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const el = canvas.current;
    if (!el || !history.length) return;
    function draw() {
      if (!el) return;
      const { width, height } = el.getBoundingClientRect();
      if (!width || !height) return;
      const scale = window.devicePixelRatio || 1;
      el.width = Math.round(width * scale);
      el.height = Math.round(height * scale);
      const ctx = el.getContext('2d');
      if (!ctx) return;
      ctx.scale(scale, scale);

      const vals = history.map((h) => h.train_loss);
      const low = Math.min(...vals) * 0.9;
      const high = Math.max(...vals) * 1.05;
      const range = high - low || 1;
      const left = 54, right = width - 22, top = 16, bottom = height - 28;
      const x = (i: number) => left + ((right - left) * i) / Math.max(1, history.length - 1);
      const y = (v: number) => bottom - ((v - low) / range) * (bottom - top);

      const styles = getComputedStyle(document.documentElement);
      const grid = styles.getPropertyValue('--chart-grid').trim() || '#263347';
      const muted = styles.getPropertyValue('--text-muted').trim() || '#9caec3';
      const mint = styles.getPropertyValue('--mint').trim() || '#69e2ca';

      ctx.font = '11px ui-monospace, monospace';
      ctx.strokeStyle = grid;
      ctx.fillStyle = muted;
      for (let i = 0; i <= 4; i++) {
        const level = low + (range * i) / 4;
        const py = y(level);
        ctx.beginPath();
        ctx.moveTo(left, py);
        ctx.lineTo(right, py);
        ctx.stroke();
        ctx.textAlign = 'right';
        ctx.fillText(level.toFixed(2), left - 8, py + 4);
      }
      ctx.textAlign = 'center';
      history.forEach((h, i) => {
        if (history.length <= 12 || i % 2 === 0 || i === history.length - 1) {
          ctx.fillText(`E${h.epoch}`, x(i), bottom + 17);
        }
      });

      ctx.strokeStyle = mint;
      ctx.lineWidth = 2;
      ctx.beginPath();
      history.forEach((h, i) => {
        if (i === 0) ctx.moveTo(x(i), y(h.train_loss));
        else ctx.lineTo(x(i), y(h.train_loss));
      });
      ctx.stroke();
    }
    const observer = new ResizeObserver(draw);
    observer.observe(el);
    draw();
    return () => observer.disconnect();
  }, [history]);

  return <canvas className="waveform" ref={canvas} role="img" aria-label="Training loss across epochs" />;
}

export function ModelLab() {
  const [models, setModels] = useState<ModelRow[]>([]);
  const [stats, setStats] = useState<EvalStats | null>(null);
  const [history, setHistory] = useState<HistoryRow[]>([]);
  const [datasets, setDatasets] = useState<DatasetOption[]>([{ id: 'synthetic', name: 'Synthetic demo (deterministic, 8 subjects)' }]);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [selectedModel, setSelectedModel] = useState('logistic_regression');
  const [selectedDataset, setSelectedDataset] = useState('synthetic');
  const [error, setError] = useState('');
  const [submitting, setSubmitting] = useState(false);

  async function loadJobs() {
    const r = await fetch('/api/training/jobs');
    if (r.ok) {
      const json = await r.json();
      setJobs(json.jobs);
    }
  }

  useEffect(() => {
    fetch('/api/models')
      .then((r) => r.json())
      .then((json) => {
        setModels(json.models ?? []);
        setHistory(json.training_history ?? []);
      })
      .catch((e: Error) => setError(e.message));
    fetch('/api/evaluation/statistics')
      .then((r) => (r.ok ? r.json() : null))
      .then((json) => {
        if (json) setStats(json);
      })
      .catch(() => undefined);
    fetch('/api/datasets')
      .then((r) => r.json())
      .then((json) => {
        const uploaded = (json.datasets ?? []).filter((d: DatasetOption) => d.id !== 'stew-sample' && d.has_labels);
        setDatasets([{ id: 'synthetic', name: 'Synthetic demo (deterministic, 8 subjects)' }, ...uploaded]);
      })
      .catch(() => undefined);
    fetch('/api/training/jobs')
      .then((r) => (r.ok ? r.json() : null))
      .then((json) => {
        if (json) setJobs(json.jobs);
      })
      .catch(() => undefined);
  }, []);

  useEffect(() => {
    const hasActive = jobs.some((j) => j.status === 'queued' || j.status === 'running');
    if (!hasActive) return;
    const timer = window.setInterval(() => {
      loadJobs().catch(() => undefined);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [jobs]);

  async function startTraining() {
    setSubmitting(true);
    setError('');
    try {
      const response = await fetch('/api/training/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_name: selectedModel, dataset_id: selectedDataset }),
      });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || 'Could not start training job.');
      setJobs((prev) => [body, ...prev]);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <>
      <DashboardHeader active="lab" />
      <main className="wrap">
        <div className="page-heading">
          <div>
            <h1>Model Laboratory</h1>
            <p>Review real saved model comparisons and launch background CPU training runs.</p>
          </div>
        </div>
        {error && <p className="error" role="alert">{error}</p>}

        <div className="shap-grid">
          <section className="panel">
            <div className="panel-heading">
              <div>
                <h2>Background training worker</h2>
                <p>Runs outside the API thread using subject-disjoint GroupShuffleSplit.</p>
              </div>
            </div>
            <div className="form-stack">
              <label>Classical model
                <select value={selectedModel} onChange={(e) => setSelectedModel(e.target.value)}>
                  <option value="dummy">Majority class (baseline)</option>
                  <option value="logistic_regression">Logistic regression</option>
                  <option value="random_forest">Random Forest</option>
                  <option value="rbf_svm">RBF SVM</option>
                  <option value="hist_gradient_boosting">Histogram gradient boosting</option>
                </select>
              </label>
              <label>Training source
                <select value={selectedDataset} onChange={(e) => setSelectedDataset(e.target.value)}>
                  {datasets.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
                </select>
              </label>
              <button className="primary" onClick={startTraining} disabled={submitting}>
                {submitting ? 'Submitting…' : 'Start training job'}
              </button>
              <p className="shap-note">
                Synthetic runs are strictly labeled as simulated integration data and never mixed with real STEW metrics.
              </p>
            </div>
          </section>

          <section className="panel">
            <div className="panel-heading">
              <div>
                <h2>Active 1D-CNN training curve</h2>
                <p>Recorded CPU training loss across epochs from saved report.json.</p>
              </div>
            </div>
            {history.length > 0 ? (
              <div className="chart"><LossChart history={history} /></div>
            ) : (
              <p className="shap-placeholder">No training history recorded in the active run.</p>
            )}
          </section>
        </div>

        {jobs.length > 0 && (
          <section className="panel comparison">
            <div className="panel-heading">
              <div>
                <h2>Background training jobs</h2>
                <p>Live status and actual held-out subject scores from worker threads.</p>
              </div>
            </div>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th scope="col">Job</th>
                    <th scope="col">Model</th>
                    <th scope="col">Source</th>
                    <th scope="col">Status</th>
                    <th scope="col">Bal. Acc.</th>
                    <th scope="col">Macro F1</th>
                    <th scope="col">ROC AUC</th>
                    <th scope="col">Elapsed</th>
                  </tr>
                </thead>
                <tbody>
                  {jobs.map((job) => (
                    <tr key={job.job_id}>
                      <th scope="row">{job.job_id}</th>
                      <td>{modelNames[job.model_name] ?? job.model_name}</td>
                      <td>{job.dataset_source}</td>
                      <td>{job.error ? `failed: ${job.error}` : `${job.status} (${job.progress})`}</td>
                      <td>{job.metrics ? percent(job.metrics.balanced_accuracy) : '—'}</td>
                      <td>{job.metrics ? job.metrics.macro_f1.toFixed(3) : '—'}</td>
                      <td>{job.metrics?.roc_auc != null ? job.metrics.roc_auc.toFixed(3) : '—'}</td>
                      <td>{job.elapsed_seconds != null ? `${job.elapsed_seconds.toFixed(2)}s` : '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}

        <section className="panel comparison">
          <div className="panel-heading">
            <div>
              <h2>Saved STEW model comparison</h2>
              <p>Evaluated on the original 10 held-out subjects.</p>
            </div>
          </div>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th scope="col">Model</th>
                  <th scope="col">Val. Bal. Acc.</th>
                  <th scope="col">Held-out Bal. Acc.</th>
                  <th scope="col">Held-out Macro F1</th>
                  <th scope="col">Held-out ROC AUC</th>
                  <th scope="col">95% Subject CI</th>
                </tr>
              </thead>
              <tbody>
                {models.map((m) => {
                  const ci = stats?.held_out_subject_accuracy_ci?.[m.id];
                  return (
                    <tr key={m.id}>
                      <th scope="row">{modelNames[m.id] ?? m.id}</th>
                      <td>{m.validation ? percent(m.validation.balanced_accuracy) : '—'}</td>
                      <td>{percent(m.held_out.balanced_accuracy)}</td>
                      <td>{m.held_out.macro_f1.toFixed(3)}</td>
                      <td>{m.held_out.roc_auc.toFixed(3)}</td>
                      <td>{ci ? `${percent(ci.ci_low)} – ${percent(ci.ci_high)}` : '—'}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      </main>
    </>
  );
}
