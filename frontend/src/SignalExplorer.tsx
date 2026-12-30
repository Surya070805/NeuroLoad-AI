import { useEffect, useRef, useState } from 'react';
import { DashboardHeader } from './DashboardHeader';

type OverviewLite = {
  source: string;
  sampling_hz: number;
  channels: number;
  held_out_subjects: { id: number; epochs: number }[];
};

type PsdData = {
  frequencies_hz: number[];
  psd: number[];
  band_power_abs: Record<string, number>;
  band_power_rel: Record<string, number>;
};

type ExploreResponse = {
  source: string;
  subject_id: number;
  offset: number;
  epoch_count: number;
  channel: number;
  sampling_hz: number;
  reference_class: number;
  filter_mode: 'offline' | 'streaming';
  raw: number[];
  filtered: number[];
  psd_raw: PsdData;
  psd_filtered: PsdData;
  quality_score: number;
  artifact_flagged: boolean;
  artifact_details: {
    non_finite: boolean;
    flatline_channels: number[];
    high_amplitude_channels: number[];
    max_abs: number | null;
  };
};

const BAND_ORDER = ['delta', 'theta', 'alpha', 'beta', 'gamma'] as const;
const BAND_LABELS: Record<string, string> = {
  delta: 'Delta (1–4 Hz)',
  theta: 'Theta (4–8 Hz)',
  alpha: 'Alpha (8–13 Hz)',
  beta: 'Beta (13–30 Hz)',
  gamma: 'Gamma (30–45 Hz)',
};

function DualWaveform({
  primary,
  secondary,
  frequency,
  primaryLabel,
  secondaryLabel,
}: {
  primary: number[];
  secondary: number[];
  frequency: number;
  primaryLabel: string;
  secondaryLabel: string;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const el = canvas.current;
    if (!el || !primary.length) return;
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

      const all = [...primary, ...secondary];
      const low = Math.min(...all);
      const high = Math.max(...all);
      const range = high - low || 1;
      const left = 54, right = width - 20, top = 16, bottom = height - 28;
      const y = (v: number) => bottom - ((v - low) / range) * (bottom - top);

      const styles = getComputedStyle(document.documentElement);
      const grid = styles.getPropertyValue('--chart-grid').trim() || '#263347';
      const muted = styles.getPropertyValue('--text-muted').trim() || '#9caec3';
      const rawColor = '#7d93ae';
      const fltColor = styles.getPropertyValue('--mint').trim() || '#69e2ca';

      ctx.font = '11px ui-monospace, monospace';
      ctx.strokeStyle = grid;
      ctx.fillStyle = muted;
      ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {
        const level = low + (range * i) / 4;
        const py = y(level);
        ctx.beginPath();
        ctx.moveTo(left, py);
        ctx.lineTo(right, py);
        ctx.stroke();
        ctx.textAlign = 'right';
        ctx.fillText(level.toFixed(0), left - 8, py + 4);
        const px = left + ((right - left) * i) / 4;
        ctx.textAlign = 'center';
        ctx.fillText(`${((primary.length / frequency) * i / 4).toFixed(2)}s`, px, bottom + 17);
      }

      const plotLine = (data: number[], color: string, lineWidth: number, dash: number[] = []) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = lineWidth;
        ctx.setLineDash(dash);
        ctx.beginPath();
        data.forEach((v, idx) => {
          const px = left + ((right - left) * idx) / Math.max(1, data.length - 1);
          if (idx === 0) ctx.moveTo(px, y(v));
          else ctx.lineTo(px, y(v));
        });
        ctx.stroke();
        ctx.setLineDash([]);
      };

      plotLine(primary, rawColor, 1.3, [4, 3]);
      plotLine(secondary, fltColor, 1.8);
    }
    const observer = new ResizeObserver(draw);
    observer.observe(el);
    draw();
    return () => observer.disconnect();
  }, [primary, secondary, frequency]);

  return (
    <div>
      <canvas className="waveform" ref={canvas} role="img" aria-label={`${primaryLabel} and ${secondaryLabel} EEG waveforms`} />
      <div className="legend-row">
        <span><i className="swatch muted" />{primaryLabel}</span>
        <span><i className="swatch mint" />{secondaryLabel}</span>
      </div>
    </div>
  );
}

function SpectrumChart({ frequencies, raw, filtered }: { frequencies: number[]; raw: number[]; filtered: number[] }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const el = canvas.current;
    if (!el || !frequencies.length) return;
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

      const all = [...raw, ...filtered].map((v) => Math.log10(Math.max(v, 1e-6)));
      const low = Math.min(...all);
      const high = Math.max(...all);
      const range = high - low || 1;
      const left = 54, right = width - 20, top = 16, bottom = height - 28;
      const maxFreq = frequencies[frequencies.length - 1] || 64;
      const x = (f: number) => left + (f / maxFreq) * (right - left);
      const y = (v: number) => bottom - ((Math.log10(Math.max(v, 1e-6)) - low) / range) * (bottom - top);

      const styles = getComputedStyle(document.documentElement);
      const grid = styles.getPropertyValue('--chart-grid').trim() || '#263347';
      const muted = styles.getPropertyValue('--text-muted').trim() || '#9caec3';
      const mint = styles.getPropertyValue('--mint').trim() || '#69e2ca';

      ctx.font = '11px ui-monospace, monospace';
      ctx.strokeStyle = grid;
      ctx.fillStyle = muted;
      ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {
        const level = low + (range * i) / 4;
        const py = bottom - ((level - low) / range) * (bottom - top);
        ctx.beginPath();
        ctx.moveTo(left, py);
        ctx.lineTo(right, py);
        ctx.stroke();
        ctx.textAlign = 'right';
        ctx.fillText(`1e${level.toFixed(1)}`, left - 8, py + 4);
        const f = (maxFreq * i) / 4;
        ctx.textAlign = 'center';
        ctx.fillText(`${f.toFixed(0)} Hz`, x(f), bottom + 17);
      }

      const drawCurve = (vals: number[], color: string, widthPx: number, dash: number[] = []) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = widthPx;
        ctx.setLineDash(dash);
        ctx.beginPath();
        vals.forEach((v, idx) => {
          const px = x(frequencies[idx]);
          const py = y(v);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
        ctx.setLineDash([]);
      };
      drawCurve(raw, '#7d93ae', 1.3, [4, 3]);
      drawCurve(filtered, mint, 1.8);
    }
    const observer = new ResizeObserver(draw);
    observer.observe(el);
    draw();
    return () => observer.disconnect();
  }, [frequencies, raw, filtered]);

  return (
    <div>
      <canvas className="waveform" ref={canvas} role="img" aria-label="Welch power spectral density" />
      <div className="legend-row">
        <span><i className="swatch muted" />Raw PSD (log scale)</span>
        <span><i className="swatch mint" />Filtered PSD (1–45 Hz)</span>
      </div>
    </div>
  );
}

export function SignalExplorer() {
  const [overview, setOverview] = useState<OverviewLite | null>(null);
  const [subject, setSubject] = useState(0);
  const [offset, setOffset] = useState(0);
  const [channel, setChannel] = useState(0);
  const [filterMode, setFilterMode] = useState<'streaming' | 'offline'>('streaming');
  const [data, setData] = useState<ExploreResponse | null>(null);
  const [error, setError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/overview', { signal: controller.signal })
      .then(async (r) => {
        if (!r.ok) throw new Error('Could not load dataset summary.');
        const json: OverviewLite = await r.json();
        setOverview(json);
        setSubject(json.held_out_subjects[0]?.id ?? 0);
      })
      .catch((e: Error) => {
        if (!controller.signal.aborted) setError(e.message);
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!subject) return;
    const controller = new AbortController();
    const query = new URLSearchParams({
      subject: String(subject),
      offset: String(offset),
      channel: String(channel),
      filter_mode: filterMode,
    });
    fetch(`/api/signal/explore?${query}`, { signal: controller.signal })
      .then(async (r) => {
        if (!r.ok) {
          const err = await r.json().catch(() => ({}));
          throw new Error(err.detail || 'Could not load signal details.');
        }
        setData(await r.json());
        setError('');
      })
      .catch((e: Error) => {
        if (!controller.signal.aborted) setError(e.message);
      });
    return () => controller.abort();
  }, [subject, offset, channel, filterMode]);

  const maxOffset = (overview?.held_out_subjects.find((s) => s.id === subject)?.epochs ?? 1) - 1;

  return (
    <>
      <DashboardHeader active="explorer" />
      <main className="wrap">
        <div className="page-heading">
          <div>
            <h1>Signal Explorer</h1>
            <p>Compare raw and filtered waveforms, Welch spectra, band powers, and quality flags.</p>
          </div>
          {data && <span className="source"><i />{data.source}</span>}
        </div>
        {error && <p className="error" role="alert">{error}</p>}
        {overview && (
          <section className="panel">
            <div className="toolbar explorer-toolbar">
              <label>Held-out subject
                <select value={subject} onChange={(e) => { setSubject(Number(e.target.value)); setOffset(0); }}>
                  {overview.held_out_subjects.map(({ id }) => (
                    <option key={id} value={id}>Subject {id}</option>
                  ))}
                </select>
              </label>
              <label>Channel
                <select value={channel} onChange={(e) => setChannel(Number(e.target.value))}>
                  {Array.from({ length: overview.channels }, (_, i) => (
                    <option key={i} value={i}>Channel {i + 1}</option>
                  ))}
                </select>
              </label>
              <label>Epoch index ({offset + 1} / {maxOffset + 1})
                <input
                  type="number"
                  min={0}
                  max={maxOffset}
                  value={offset}
                  onChange={(e) => setOffset(Math.min(maxOffset, Math.max(0, Number(e.target.value) || 0)))}
                />
              </label>
              <label>Filter mode
                <select value={filterMode} onChange={(e) => setFilterMode(e.target.value as 'streaming' | 'offline')}>
                  <option value="streaming">Causal streaming (matches model)</option>
                  <option value="offline">Offline zero-phase (EDA only)</option>
                </select>
              </label>
            </div>
            {data && (
              <>
                <div className="kpi-strip">
                  <div><span>Quality score</span><strong>{(data.quality_score * 100).toFixed(1)}%</strong></div>
                  <div><span>Artifact flag</span><strong>{data.artifact_flagged ? 'Flagged' : 'Clean'}</strong></div>
                  <div><span>Reference class</span><strong>Class {data.reference_class}</strong></div>
                  <div><span>Max |amplitude|</span><strong>{data.artifact_details.max_abs?.toFixed(1) ?? '—'}</strong></div>
                </div>
                <div className="chart">
                  <DualWaveform
                    primary={data.raw}
                    secondary={data.filtered}
                    frequency={data.sampling_hz}
                    primaryLabel="Raw signal"
                    secondaryLabel={filterMode === 'streaming' ? 'Causal filtered (1–45 Hz)' : 'Zero-phase filtered (1–45 Hz)'}
                  />
                </div>
              </>
            )}
          </section>
        )}

        {data && (
          <div className="shap-grid explorer-grid">
            <section className="panel">
              <div className="panel-heading">
                <div>
                  <h2>Power Spectral Density</h2>
                  <p>Welch spectrum on Channel {data.channel + 1} ({data.sampling_hz} Hz)</p>
                </div>
              </div>
              <div className="chart">
                <SpectrumChart
                  frequencies={data.psd_filtered.frequencies_hz}
                  raw={data.psd_raw.psd}
                  filtered={data.psd_filtered.psd}
                />
              </div>
            </section>
            <section className="panel">
              <div className="panel-heading">
                <div>
                  <h2>Relative band power</h2>
                  <p>Filtered EEG distribution across canonical frequency bands</p>
                </div>
              </div>
              <div className="shap-content">
                <ul className="shap-list">
                  {BAND_ORDER.map((band) => {
                    const rel = data.psd_filtered.band_power_rel[band] ?? 0;
                    return (
                      <li key={band}>
                        <div className="shap-feature">
                          <span>{BAND_LABELS[band]}</span>
                          <strong>{(rel * 100).toFixed(1)}%</strong>
                        </div>
                        <div className="shap-track"><span style={{ width: `${Math.min(100, rel * 100)}%` }} /></div>
                      </li>
                    );
                  })}
                </ul>
                <p className="shap-note" style={{ marginTop: 14 }}>
                  {data.filter_mode === 'offline'
                    ? 'Zero-phase filtering uses future samples and is strictly for offline inspection, never real-time inference.'
                    : 'Causal Butterworth bandpass (1–45 Hz) resets at each independent epoch to match model training and replay.'}
                </p>
              </div>
            </section>
          </div>
        )}
      </main>
    </>
  );
}
