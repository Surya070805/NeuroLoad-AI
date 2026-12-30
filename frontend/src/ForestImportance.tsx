import { useEffect, useState } from 'react';

type Importance = {
  name: string;
  impurity: number;
  permutation_mean: number;
  permutation_std: number;
};
type ForestReport = {
  held_out_subjects: number[];
  held_out_epochs: number;
  baseline_balanced_accuracy: number;
  repeats: number;
  channels: Importance[];
  bands: Importance[];
  features: Importance[];
};
type Metric = 'permutation_mean' | 'impurity';

function Ranking({ entries, metric }: { entries: Importance[]; metric: Metric }) {
  const ordered = [...entries].sort((a, b) => b[metric] - a[metric]);
  const scale = Math.max(...ordered.map((entry) => Math.abs(entry[metric]))) || 1;
  const permutation = metric === 'permutation_mean';
  return (
    <ul className="shap-list">
      {ordered.map((entry) => {
        const value = entry[metric];
        const formatted = permutation
          ? `${value > 0 ? '+' : ''}${(100 * value).toFixed(2)} ± ${(100 * entry.permutation_std).toFixed(2)} pp`
          : `${(100 * value).toFixed(2)}%`;
        return (
          <li key={entry.name}>
            <div className="shap-feature"><span>{entry.name}</span><strong>{formatted}</strong></div>
            <div className={`shap-track${permutation ? ' shap-signed' : ''}`} aria-hidden="true">
              <span className={value < 0 ? 'shap-negative' : ''} style={{
                width: `${(permutation ? 50 : 100) * Math.abs(value) / scale}%`,
              }} />
            </div>
          </li>
        );
      })}
    </ul>
  );
}

export function ForestImportance() {
  const [report, setReport] = useState<ForestReport | null>(null);
  const [failed, setFailed] = useState(false);
  const [metric, setMetric] = useState<Metric>('permutation_mean');
  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/explainability/random-forest', { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) throw new Error('Random Forest importance is unavailable.');
        setReport(await response.json());
      })
      .catch(() => { if (!controller.signal.aborted) setFailed(true); });
    return () => controller.abort();
  }, []);
  const featureRanking = report && [...report.features].sort((a, b) => b[metric] - a[metric]).slice(0, 12);
  return (
    <section className="shap-section" id="forest-analysis" aria-labelledby="forest-heading">
      <div className="shap-section-heading forest-heading">
        <div>
          <h2 id="forest-heading">Random Forest importance</h2>
          {report && <p>{report.held_out_epochs.toLocaleString('en-US')} held-out epochs · {report.held_out_subjects.length} subjects · {(100 * report.baseline_balanced_accuracy).toFixed(1)}% baseline balanced accuracy</p>}
        </div>
        {report && <div className="forest-controls" role="group" aria-label="Importance method">
          <button aria-pressed={metric === 'permutation_mean'} onClick={() => setMetric('permutation_mean')}>Permutation</button>
          <button aria-pressed={metric === 'impurity'} onClick={() => setMetric('impurity')}>Impurity</button>
        </div>}
      </div>
      {failed && <p className="error" role="alert">Random Forest importance could not be loaded.</p>}
      {!report && !failed && <p role="status">Loading Random Forest importance…</p>}
      {report && <>
        <p className="shap-note forest-method">
          {metric === 'permutation_mean'
            ? `Drop in held-out balanced accuracy, in percentage points (pp): mean ± SD across ${report.repeats} within-subject shuffles. Features in each channel or band are shuffled together.`
            : 'Share of the forest’s total impurity decrease. Channel and band shares sum the importance of their features.'}
        </p>
        <div className="shap-grid forest-grid">
          <section className="panel" aria-labelledby="forest-channel-heading">
            <div className="panel-heading"><h2 id="forest-channel-heading">Channel importance</h2></div>
            <div className="shap-content"><Ranking entries={report.channels} metric={metric} /></div>
          </section>
          <div className="forest-stack">
            <section className="panel" aria-labelledby="forest-band-heading">
              <div className="panel-heading"><h2 id="forest-band-heading">Frequency-band importance</h2></div>
              <div className="shap-content"><Ranking entries={report.bands} metric={metric} /></div>
            </section>
            <details className="panel forest-features">
              <summary>Top 12 individual features</summary>
              {featureRanking && <div className="shap-content"><Ranking entries={featureRanking} metric={metric} /></div>}
            </details>
          </div>
        </div>
      </>}
    </section>
  );
}
