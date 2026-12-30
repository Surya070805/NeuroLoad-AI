import { type FormEvent, useEffect, useState } from 'react';
import { DashboardHeader } from './DashboardHeader';
import { formatCount } from './dashboardLabels';

type DatasetSummary = {
  id: string;
  name: string;
  source: string;
  source_format: string;
  rows: number;
  channels: number;
  sampling_hz: number;
  subject_count?: number;
  has_labels?: boolean;
  signal_quality_score?: number;
  label_distribution?: Record<string, number>;
};

type PreprocessResult = {
  dataset_id: string;
  source: string;
  mode: string;
  sampling_hz: number;
  window_count: number;
  artifact_count: number;
  mean_quality_score: number;
  warnings: string[];
  channel: number;
  before: number[];
  after: number[];
};

export function DatasetsPage() {
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [selectedId, setSelectedId] = useState('stew-sample');
  const [file, setFile] = useState<File | null>(null);
  const [samplingHz, setSamplingHz] = useState('');
  const [uploadMsg, setUploadMsg] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  const [lowHz, setLowHz] = useState(1.0);
  const [highHz, setHighHz] = useState(45.0);
  const [notchHz, setNotchHz] = useState('50');
  const [filterMode, setFilterMode] = useState<'streaming' | 'offline'>('streaming');
  const [car, setCar] = useState(false);
  const [winSec, setWinSec] = useState(2.0);
  const [overlap, setOverlap] = useState(0.5);
  const [preview, setPreview] = useState<PreprocessResult | null>(null);

  async function refresh() {
    const response = await fetch('/api/datasets');
    if (!response.ok) throw new Error('Could not load datasets.');
    const json = await response.json();
    setDatasets(json.datasets);
  }

  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/datasets', { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) throw new Error('Could not load datasets.');
        const json = await response.json();
        setDatasets(json.datasets);
      })
      .catch((e: Error) => {
        if (!controller.signal.aborted) setError(e.message);
      });
    return () => controller.abort();
  }, []);

  async function handleUpload(event: FormEvent) {
    event.preventDefault();
    if (!file) return;
    setBusy(true);
    setError('');
    setUploadMsg('');
    try {
      const form = new FormData();
      form.append('file', file);
      if (samplingHz.trim()) form.append('sampling_hz', samplingHz.trim());
      const response = await fetch('/api/datasets/upload', { method: 'POST', body: form });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || 'Upload failed.');
      setUploadMsg(`Uploaded ${body.name} (${formatCount(body.rows)} rows, ${body.channels} channels, quality ${(body.signal_quality_score * 100).toFixed(1)}%).`);
      setSelectedId(body.id);
      setFile(null);
      await refresh();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function runPreprocessing() {
    setBusy(true);
    setError('');
    try {
      const response = await fetch('/api/preprocessing/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset_id: selectedId,
          bandpass_low_hz: lowHz,
          bandpass_high_hz: highHz,
          notch_frequency_hz: notchHz === 'none' ? null : Number(notchHz),
          filter_mode: filterMode,
          rereference_car: car,
          window_seconds: winSec,
          overlap,
        }),
      });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || 'Preprocessing failed.');
      setPreview(body);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <DashboardHeader active="datasets" />
      <main className="wrap">
        <div className="page-heading">
          <div>
            <h1>Datasets &amp; Preprocessing</h1>
            <p>Upload continuous EEG recordings (CSV, Parquet, HDF5) and test Nyquist-validated preprocessing.</p>
          </div>
        </div>
        {error && <p className="error" role="alert">{error}</p>}
        {uploadMsg && <p className="success-banner" role="status">{uploadMsg}</p>}

        <div className="shap-grid">
          <section className="panel">
            <div className="panel-heading">
              <div>
                <h2>Upload recording</h2>
                <p>Accepts numeric channel columns plus optional <code>subject_id</code>, <code>label</code>, and <code>timestamp</code>.</p>
              </div>
            </div>
            <form className="form-stack" onSubmit={handleUpload}>
              <label>EEG file (.csv, .parquet, .h5/.hdf5)
                <input
                  type="file"
                  accept=".csv,.parquet,.h5,.hdf5"
                  onChange={(e) => setFile(e.target.files?.[0] ?? null)}
                />
              </label>
              <label>Sampling rate (Hz, optional if timestamp present)
                <input
                  type="number"
                  step="any"
                  min="1"
                  placeholder="128"
                  value={samplingHz}
                  onChange={(e) => setSamplingHz(e.target.value)}
                />
              </label>
              <button className="primary" type="submit" disabled={!file || busy}>
                {busy ? 'Working…' : 'Validate & upload'}
              </button>
            </form>
          </section>

          <section className="panel">
            <div className="panel-heading">
              <div>
                <h2>Preprocessing configuration</h2>
                <p>All filter cutoffs are validated against the dataset Nyquist frequency.</p>
              </div>
            </div>
            <div className="form-grid">
              <label>Dataset
                <select value={selectedId} onChange={(e) => setSelectedId(e.target.value)}>
                  {datasets.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
                </select>
              </label>
              <label>Filter mode
                <select value={filterMode} onChange={(e) => setFilterMode(e.target.value as 'streaming' | 'offline')}>
                  <option value="streaming">Causal streaming</option>
                  <option value="offline">Offline zero-phase</option>
                </select>
              </label>
              <label>Bandpass low (Hz)
                <input type="number" step="0.5" min="0.1" value={lowHz} onChange={(e) => setLowHz(Number(e.target.value))} />
              </label>
              <label>Bandpass high (Hz)
                <input type="number" step="0.5" min="1" value={highHz} onChange={(e) => setHighHz(Number(e.target.value))} />
              </label>
              <label>Notch filter
                <select value={notchHz} onChange={(e) => setNotchHz(e.target.value)}>
                  <option value="none">None</option>
                  <option value="50">50 Hz</option>
                  <option value="60">60 Hz</option>
                </select>
              </label>
              <label>Window (s)
                <input type="number" step="0.5" min="0.5" value={winSec} onChange={(e) => setWinSec(Number(e.target.value))} />
              </label>
              <label>Overlap (0–0.9)
                <input type="number" step="0.1" min="0" max="0.9" value={overlap} onChange={(e) => setOverlap(Number(e.target.value))} />
              </label>
              <label className="checkbox-row">
                <input type="checkbox" checked={car} onChange={(e) => setCar(e.target.checked)} />
                Common average ref (CAR)
              </label>
            </div>
            <div className="form-actions">
              <button className="primary" onClick={runPreprocessing} disabled={busy}>Run preprocessing preview</button>
            </div>
          </section>
        </div>

        {preview && (
          <section className="panel comparison">
            <div className="panel-heading">
              <div>
                <h2>Preprocessing summary</h2>
                <p>Mode: {preview.mode} · {preview.sampling_hz} Hz · Channel {preview.channel + 1}</p>
              </div>
            </div>
            <div className="kpi-strip">
              <div><span>Valid windows</span><strong>{formatCount(preview.window_count)}</strong></div>
              <div><span>Artifacts flagged</span><strong>{formatCount(preview.artifact_count)}</strong></div>
              <div><span>Mean quality</span><strong>{(preview.mean_quality_score * 100).toFixed(1)}%</strong></div>
              <div><span>Preview samples</span><strong>{formatCount(preview.before.length)}</strong></div>
            </div>
            {preview.warnings.length > 0 && (
              <ul className="warning-list">{preview.warnings.map((w, i) => <li key={i}>{w}</li>)}</ul>
            )}
          </section>
        )}

        <section className="panel comparison">
          <div className="panel-heading">
            <div>
              <h2>Registered datasets</h2>
              <p>Local-first storage. Uploaded files are validated without executing pickle payloads.</p>
            </div>
          </div>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th scope="col">Dataset</th>
                  <th scope="col">Source</th>
                  <th scope="col">Format</th>
                  <th scope="col">Rows / Epochs</th>
                  <th scope="col">Channels</th>
                  <th scope="col">Rate (Hz)</th>
                  <th scope="col">Subjects</th>
                </tr>
              </thead>
              <tbody>
                {datasets.map((d) => (
                  <tr key={d.id}>
                    <th scope="row">{d.name}</th>
                    <td>{d.source}</td>
                    <td>{d.source_format}</td>
                    <td>{formatCount(d.rows)}</td>
                    <td>{d.channels}</td>
                    <td>{d.sampling_hz}</td>
                    <td>{d.subject_count ?? '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </main>
    </>
  );
}
