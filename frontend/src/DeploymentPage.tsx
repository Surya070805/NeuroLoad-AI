import { useEffect, useState } from 'react';
import { DashboardHeader } from './DashboardHeader';

type Artifact = {
  run: string;
  name: string;
  kind: string;
  size_bytes: number;
  size_kb: number;
};

type BenchRow = {
  runtime: string;
  model: string;
  artifact: string;
  size_bytes: number;
  mean_ms: number;
  p50_ms: number;
  p95_ms: number;
  throughput_eps: number;
  peak_python_kb: number;
};

type BenchmarkReport = {
  benchmark_id: string;
  run: string;
  created_utc: string;
  iterations: number;
  results: BenchRow[];
  quantization?: {
    size_reduction_pct?: number;
    max_abs_probability_diff?: number;
    class_disagreements?: number;
    status?: string;
    reason?: string;
  } | null;
};

type DeploymentState = {
  system: { platform: string; processor?: string; python: string; torch: string; onnxruntime: string };
  artifacts: Artifact[];
  benchmarks: BenchmarkReport[];
};

export function DeploymentPage() {
  const [state, setState] = useState<DeploymentState | null>(null);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  async function refresh() {
    const r = await fetch('/api/deployment/artifacts');
    if (!r.ok) throw new Error('Could not load deployment artifacts.');
    setState(await r.json());
  }

  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/deployment/artifacts', { signal: controller.signal })
      .then(async (r) => {
        if (!r.ok) throw new Error('Could not load deployment artifacts.');
        setState(await r.json());
      })
      .catch((e: Error) => {
        if (!controller.signal.aborted) setError(e.message);
      });
    return () => controller.abort();
  }, []);

  async function runExport() {
    setBusy(true);
    setError('');
    setMessage('');
    try {
      const r = await fetch('/api/deployment/export', { method: 'POST' });
      const body = await r.json();
      if (!r.ok) throw new Error(body.detail || 'ONNX export failed.');
      setMessage(`ONNX artifact ready: ${body.artifact} (${(body.size_bytes / 1024).toFixed(1)} KB, opset ${body.opset}).`);
      await refresh();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function runBenchmark() {
    setBusy(true);
    setError('');
    setMessage('');
    try {
      const r = await fetch('/api/deployment/benchmark', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ iterations: 50, quantize: true }),
      });
      const body = await r.json();
      if (!r.ok) throw new Error(body.detail || 'Benchmark failed.');
      setMessage(`Benchmark completed (${body.benchmark_id}) on this host CPU.`);
      await refresh();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const latest = state?.benchmarks[0];

  return (
    <>
      <DashboardHeader active="deployment" />
      <main className="wrap">
        <div className="page-heading">
          <div>
            <h1>Deployment &amp; Benchmarks</h1>
            <p>Inspect saved model artifacts, export ONNX graphs, and measure real CPU latency.</p>
          </div>
          <div className="controls">
            <button onClick={runExport} disabled={busy}>Export ONNX</button>
            <button className="primary" onClick={runBenchmark} disabled={busy}>
              {busy ? 'Benchmarking…' : 'Run CPU benchmark'}
            </button>
          </div>
        </div>
        {error && <p className="error" role="alert">{error}</p>}
        {message && <p className="success-banner" role="status">{message}</p>}

        {state && (
          <section className="panel">
            <div className="panel-heading">
              <div>
                <h2>Tested host environment</h2>
                <p>All latency and memory measurements apply strictly to this machine.</p>
              </div>
            </div>
            <div className="kpi-strip">
              <div><span>Platform</span><strong>{state.system.platform}</strong></div>
              <div><span>Python</span><strong>{state.system.python}</strong></div>
              <div><span>PyTorch</span><strong>{state.system.torch}</strong></div>
              <div><span>ONNX Runtime</span><strong>{state.system.onnxruntime}</strong></div>
            </div>
          </section>
        )}

        {latest && (
          <section className="panel comparison">
            <div className="panel-heading">
              <div>
                <h2>Latest CPU benchmark ({latest.run})</h2>
                <p>Batch size 1 · {latest.iterations} measured iterations · ID {latest.benchmark_id}</p>
              </div>
            </div>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th scope="col">Runtime</th>
                    <th scope="col">Artifact</th>
                    <th scope="col">Size (KB)</th>
                    <th scope="col">Mean (ms)</th>
                    <th scope="col">p50 (ms)</th>
                    <th scope="col">p95 (ms)</th>
                    <th scope="col">Throughput (ep/s)</th>
                    <th scope="col">Peak Py (KB)</th>
                  </tr>
                </thead>
                <tbody>
                  {latest.results.map((r, i) => (
                    <tr key={`${r.runtime}-${i}`}>
                      <th scope="row">{r.runtime}</th>
                      <td>{r.artifact}</td>
                      <td>{(r.size_bytes / 1024).toFixed(1)}</td>
                      <td>{r.mean_ms.toFixed(3)}</td>
                      <td>{r.p50_ms.toFixed(3)}</td>
                      <td>{r.p95_ms.toFixed(3)}</td>
                      <td>{r.throughput_eps.toFixed(1)}</td>
                      <td>{r.peak_python_kb.toFixed(1)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {latest.quantization && (
              <p className="session-note">
                {latest.quantization.size_reduction_pct != null
                  ? `Dynamic INT8 quantization: ${latest.quantization.size_reduction_pct.toFixed(2)}% size change, max probability diff ${latest.quantization.max_abs_probability_diff}, class disagreements ${latest.quantization.class_disagreements}.`
                  : `Dynamic INT8 quantization unavailable: ${latest.quantization.reason ?? 'unsupported operators'}`}
              </p>
            )}
          </section>
        )}

        <section className="panel comparison">
          <div className="panel-heading">
            <div>
              <h2>Saved model artifacts</h2>
              <p>Only artifacts produced locally in <code>artifacts/reports/</code> are listed.</p>
            </div>
          </div>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th scope="col">Run</th>
                  <th scope="col">Artifact</th>
                  <th scope="col">Format</th>
                  <th scope="col">Size (KB)</th>
                </tr>
              </thead>
              <tbody>
                {(state?.artifacts ?? []).map((a) => (
                  <tr key={`${a.run}/${a.name}`}>
                    <th scope="row">{a.run}</th>
                    <td>{a.name}</td>
                    <td>{a.kind}</td>
                    <td>{a.size_kb.toFixed(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="panel comparison">
          <div className="panel-heading">
            <div>
              <h2>Edge deployment targets</h2>
              <p>See <code>docs/deployment.md</code> for setup commands. Untested hardware has no claimed numbers.</p>
            </div>
          </div>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th scope="col">Target</th>
                  <th scope="col">Runtime</th>
                  <th scope="col">Status</th>
                </tr>
              </thead>
              <tbody>
                <tr><th scope="row">Desktop / Laptop (Windows/Linux CPU)</th><td>PyTorch CPU / ONNX Runtime</td><td>Tested locally</td></tr>
                <tr><th scope="row">Raspberry Pi 4 / 5</th><td>ONNX Runtime ARM64</td><td>Documented (untested)</td></tr>
                <tr><th scope="row">NVIDIA Jetson Orin / Nano</th><td>ONNX Runtime / optional TensorRT</td><td>Documented (untested)</td></tr>
                <tr><th scope="row">Intel NUC</th><td>ONNX Runtime CPU</td><td>Documented (untested)</td></tr>
              </tbody>
            </table>
          </div>
        </section>
      </main>
    </>
  );
}
