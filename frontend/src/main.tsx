import { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { DashboardHeader } from './DashboardHeader';
import { DatasetsPage } from './DatasetsPage';
import { DeploymentPage } from './DeploymentPage';
import { ForestImportance } from './ForestImportance';
import { ModelLab } from './ModelLab';
import { SessionAnalysis } from './SessionAnalysis';
import { ShapPanel, type ExplanationState } from './ShapPanel';
import { SignalExplorer } from './SignalExplorer';
import { formatCount, modelNames, percent } from './dashboardLabels';
import './styles.css';

type Metrics = { balanced_accuracy: number; macro_f1: number; roc_auc: number };
type Overview = {
  source: string;
  sampling_hz: number;
  epoch_seconds: number;
  channels: number;
  epochs: number;
  explainability: boolean;
  forest_importance: boolean;
  held_out_subjects: { id: number; epochs: number }[];
  models: Record<string, { validation: Metrics | null; held_out: Metrics }>;
};
type Epoch = {
  type: 'epoch';
  subject_id: number;
  offset: number;
  epoch_count: number;
  sampling_hz: number;
  signal: number[][];
  prediction: number;
  probabilities: number[];
  reference: number;
  processing_ms: number;
};
type Message = Epoch | { type: 'complete' } | { type: 'error'; message: string };
type Playback = 'Ready' | 'Connecting' | 'Playing' | 'Paused' | 'Complete' | 'Disconnected';

function Waveform({ signal, frequency }: { signal?: number[]; frequency: number }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const element = canvas.current;
    if (!element || !signal?.length) return;
    const samples = signal;
    function draw() {
      if (!element) return;
      const { width, height } = element.getBoundingClientRect();
      if (!width || !height) return;
      const scale = window.devicePixelRatio || 1;
      element.width = Math.round(width * scale);
      element.height = Math.round(height * scale);
      const context = element.getContext('2d');
      if (!context) return;
      context.scale(scale, scale);
      const low = Math.min(...samples);
      const high = Math.max(...samples);
      const range = high - low || 1;
      const left = 54;
      const right = width - 23;
      const top = 14;
      const bottom = height - 29;
      const y = (value: number) => bottom - ((value - low) / range) * (bottom - top);
      context.font = '11px ui-monospace, monospace';
      context.lineWidth = 1;
      context.strokeStyle = '#263347';
      context.fillStyle = '#9caec3';
      for (let index = 0; index <= 4; index++) {
        const level = low + range * index / 4;
        const horizontal = y(level);
        context.beginPath();
        context.moveTo(left, horizontal);
        context.lineTo(right, horizontal);
        context.stroke();
        context.textAlign = 'right';
        context.fillText(level.toFixed(0), left - 8, horizontal + 4);
        const vertical = left + ((right - left) * index / 4);
        context.beginPath();
        context.moveTo(vertical, top);
        context.lineTo(vertical, bottom);
        context.stroke();
        context.textAlign = 'center';
        context.fillText(`${(samples.length / frequency * index / 4).toFixed(1)}s`, vertical, bottom + 18);
      }
      context.strokeStyle = '#69e2ca';
      context.lineWidth = 1.6;
      context.beginPath();
      samples.forEach((value, index) => {
        const x = left + (right - left) * index / samples.length;
        if (index === 0) context.moveTo(x, y(value));
        else context.lineTo(x, y(value));
      });
      context.stroke();
    }
    const observer = new ResizeObserver(draw);
    observer.observe(element);
    draw();
    return () => observer.disconnect();
  }, [signal, frequency]);

  return signal
    ? <canvas className="waveform" ref={canvas} role="img" aria-label="Raw EEG amplitude over time" />
    : <div className="waveform empty">Start replay to view the recorded signal.</div>;
}

function App() {
  const [overview, setOverview] = useState<Overview | null>(null);
  const [loadError, setLoadError] = useState('');
  const [replayError, setReplayError] = useState('');
  const [subject, setSubject] = useState(0);
  const [channel, setChannel] = useState(0);
  const [frame, setFrame] = useState<Epoch | null>(null);
  const [status, setStatus] = useState<Playback>('Ready');
  const [explanation, setExplanation] = useState<ExplanationState>({ status: 'idle' });
  const connection = useRef<WebSocket | null>(null);
  const explanationRequest = useRef<AbortController | null>(null);
  const nextOffset = useRef(0);

  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/overview', { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) throw new Error('The dataset summary could not be loaded.');
        const data: Overview = await response.json();
        setOverview(data);
        setSubject(data.held_out_subjects[0]?.id ?? 0);
      })
      .catch((error: Error) => {
        if (!controller.signal.aborted) setLoadError(error.message);
      });
    return () => {
      controller.abort();
      connection.current?.close();
      explanationRequest.current?.abort();
    };
  }, []);

  function disconnect() {
    const socket = connection.current;
    connection.current = null;
    socket?.close();
  }

  function stop() {
    disconnect();
    resetExplanation();
    nextOffset.current = 0;
    setFrame(null);
    setReplayError('');
    setStatus('Ready');
  }

  function play() {
    if (connection.current || !subject) return;
    resetExplanation();
    if (status === 'Complete') nextOffset.current = 0;
    setReplayError('');
    const url = new URL('/ws/stream', window.location.href);
    url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
    url.searchParams.set('subject', String(subject));
    url.searchParams.set('offset', String(nextOffset.current));
    const socket = new WebSocket(url);
    connection.current = socket;
    setStatus('Connecting');
    socket.onopen = () => {
      if (connection.current === socket) setStatus('Playing');
    };
    socket.onmessage = ({ data }) => {
      if (connection.current !== socket) return;
      const message: Message = JSON.parse(data);
      if (message.type === 'epoch') {
        setFrame(message);
        nextOffset.current = message.offset + 1;
      } else if (message.type === 'complete') {
        disconnect();
        setStatus('Complete');
      } else {
        setReplayError(message.message);
        disconnect();
        setStatus('Disconnected');
      }
    };
    socket.onerror = () => {
      if (connection.current === socket) setReplayError('The replay connection failed.');
    };
    socket.onclose = () => {
      if (connection.current !== socket) return;
      connection.current = null;
      setStatus('Disconnected');
    };
  }

  function resetExplanation() {
    explanationRequest.current?.abort();
    explanationRequest.current = null;
    setExplanation({ status: 'idle' });
  }

  async function explainDisplayedEpoch() {
    if (!frame) return;
    if (connection.current) {
      disconnect();
      setStatus('Paused');
    }
    explanationRequest.current?.abort();
    const controller = new AbortController();
    explanationRequest.current = controller;
    setExplanation({ status: 'loading' });
    document.getElementById('shap-epoch')?.scrollIntoView({ block: 'nearest' });
    try {
      const query = new URLSearchParams({ subject: String(frame.subject_id), offset: String(frame.offset) });
      const response = await fetch(`/api/explainability/predict?${query}`, { signal: controller.signal });
      if (!response.ok) throw new Error('Epoch explanation is unavailable.');
      const result = await response.json();
      if (!controller.signal.aborted) setExplanation({ status: 'ready', result });
    } catch {
      if (!controller.signal.aborted) setExplanation({ status: 'error' });
    }
  }

  const active = status === 'Playing' || status === 'Connecting';
  const selected = overview?.held_out_subjects.find(({ id }) => id === subject);
  const epochLabel = frame ? `Epoch ${frame.offset + 1} of ${frame.epoch_count}` : 'Awaiting playback';

  return (
    <>
      <DashboardHeader />
      <main className="wrap">
        <div className="page-heading">
          <div>
            <h1>Recorded EEG replay</h1>
            <p>Inspect held-out STEW epochs and compare model performance.</p>
          </div>
          {overview && <div className="page-actions">
            {overview.explainability && <a href="#shap-analysis">SHAP explainability</a>}
            {overview.forest_importance && <a href="#forest-analysis">Random Forest importance</a>}
            <span className="source"><i />{overview.source}</span>
          </div>}
        </div>
        {loadError && <p role="alert" className="error">{loadError}</p>}
        {!overview && !loadError && <p role="status">Loading evaluation and recordings…</p>}
        {overview && (
          <>
            <div className="session-grid">
              <section className="panel signal-panel" aria-labelledby="signal-heading">
                <div className="panel-heading">
                  <div>
                    <h2 id="signal-heading">EEG signal</h2>
                    <p>{overview.sampling_hz} Hz <span className="separator">·</span> {overview.epoch_seconds}-second epochs <span className="separator">·</span> {overview.channels} channels</p>
                  </div>
                  <span className={`status ${active ? 'active' : ''}`} role="status"><i />{status}</span>
                </div>
                <div className="toolbar">
                  <label>Held-out subject
                    <select value={subject} onChange={(event) => {
                      stop();
                      setSubject(Number(event.target.value));
                    }}>
                      {overview.held_out_subjects.map(({ id }) => <option key={id} value={id}>Subject {id}</option>)}
                    </select>
                  </label>
                  <label>Channel
                    <select value={channel} onChange={(event) => setChannel(Number(event.target.value))}>
                      {Array.from({ length: overview.channels }, (_, index) =>
                        <option key={index} value={index}>Channel {index + 1}</option>
                      )}
                    </select>
                  </label>
                  <div className="controls">
                    <button className="primary" onClick={play} disabled={active}>
                      {status === 'Paused' || status === 'Disconnected' ? 'Resume' : status === 'Complete' ? 'Replay' : 'Start replay'}
                    </button>
                    <button onClick={() => { disconnect(); setStatus('Paused'); }} disabled={!active}>Pause</button>
                    <button onClick={stop} disabled={status === 'Ready'}>Stop</button>
                  </div>
                </div>
                <div className="chart">
                  <Waveform signal={frame?.signal[channel]} frequency={overview.sampling_hz} />
                  <div className="chart-footer"><span>{epochLabel}</span><span>Amplitude in export units</span></div>
                </div>
                {replayError && <p className="error" role="alert">{replayError}</p>}
              </section>
              <section className="panel prediction-panel" aria-labelledby="prediction-heading">
                <div className="panel-heading">
                  <div><h2 id="prediction-heading">Prediction</h2><p>CPU 1D-CNN</p></div>
                </div>
                <div className="prediction-body">
                  <span className="caption">Predicted class</span>
                  <p className="prediction" aria-live="polite">{frame ? `Class ${frame.prediction}` : '—'}</p>
                  {[0, 1].map((label) => (
                    <div className="probability" key={label}>
                      <div><span>Class {label}</span><strong>{frame ? percent(frame.probabilities[label]) : '—'}</strong></div>
                      <div className="track" aria-hidden="true"><span style={{ width: frame ? percent(frame.probabilities[label]) : '0%' }} /></div>
                    </div>
                  ))}
                  <dl className="details">
                    <div><dt>Reference class</dt><dd>{frame ? `Class ${frame.reference}` : '—'}</dd></div>
                    <div><dt>Filter + inference</dt><dd>{frame ? `${frame.processing_ms.toFixed(1)} ms` : '—'}</dd></div>
                  </dl>
                  {overview.explainability && (
                    <button
                      className="explain-button"
                      onClick={explainDisplayedEpoch}
                      disabled={!frame || explanation.status === 'loading'}
                    >Explain with logistic regression</button>
                  )}
                </div>
              </section>
            </div>
            {overview.explainability && <ShapPanel state={explanation} />}
            {overview.forest_importance && <ForestImportance />}
            <section className="panel comparison" aria-labelledby="comparison-heading">
              <div className="panel-heading">
                <div>
                  <h2 id="comparison-heading">Model comparison</h2>
                  <p>{overview.held_out_subjects.length} held-out subjects <span className="separator">·</span> {formatCount(overview.epochs)} total epochs</p>
                </div>
              </div>
              <div className="table-scroll">
                <table>
                  <thead><tr><th scope="col">Model</th><th scope="col">Balanced accuracy</th><th scope="col">Macro F1</th><th scope="col">ROC AUC</th></tr></thead>
                  <tbody>
                    {Object.entries(overview.models).map(([name, { held_out }]) => (
                      <tr key={name}><th scope="row">{modelNames[name] ?? name}</th><td>{percent(held_out.balanced_accuracy)}</td><td>{held_out.macro_f1.toFixed(3)}</td><td>{held_out.roc_auc.toFixed(3)}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
            <footer>
              <p>Playback follows export row order. Subject {subject} has {selected?.epochs ?? 0} stored epochs. Channel names, amplitude units, and the class-code mapping remain unverified.</p>
            </footer>
          </>
        )}
      </main>
    </>
  );
}

const root = document.getElementById('root');
if (!root) throw new Error('Dashboard root is missing.');
const pathname = window.location.pathname.replace(/\/$/, '') || '/';
let page = <App />;
if (pathname === '/sessions') {
  document.title = 'NeuroLoad AI | Session Analysis';
  page = <SessionAnalysis />;
} else if (pathname === '/explorer') {
  document.title = 'NeuroLoad AI | Signal Explorer';
  page = <SignalExplorer />;
} else if (pathname === '/datasets') {
  document.title = 'NeuroLoad AI | Datasets & Preprocessing';
  page = <DatasetsPage />;
} else if (pathname === '/lab') {
  document.title = 'NeuroLoad AI | Model Laboratory';
  page = <ModelLab />;
} else if (pathname === '/deployment') {
  document.title = 'NeuroLoad AI | Deployment & Benchmarks';
  page = <DeploymentPage />;
}
createRoot(root).render(page);
