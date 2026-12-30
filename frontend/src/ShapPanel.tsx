import { useEffect, useState } from 'react';

type GlobalImportance = {
  held_out_subjects: number;
  held_out_epochs: number;
  background_subjects: number;
  features: { feature: string; mean_abs_shap: number }[];
};

export type LocalExplanation = {
  subject_id: number;
  offset: number;
  prediction: number;
  class_one_probability: number;
  base_log_odds: number;
  log_odds: number;
  contributions: { feature: string; shap: number }[];
};

export type ExplanationState =
  | { status: 'idle' | 'loading' | 'error' }
  | { status: 'ready'; result: LocalExplanation };

const signed = (value: number) => `${value > 0 ? '+' : ''}${value.toFixed(3)}`;

function GlobalFeatures() {
  const [data, setData] = useState<GlobalImportance | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/explainability/global', { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) throw new Error('Global importance is unavailable.');
        setData(await response.json());
      })
      .catch(() => { if (!controller.signal.aborted) setFailed(true); });
    return () => controller.abort();
  }, []);
  if (failed) return <p className="error" role="alert">Global feature importance could not be loaded.</p>;
  if (!data) return <p className="shap-placeholder" role="status">Loading global importance…</p>;
  const largest = data.features[0]?.mean_abs_shap || 1;

  return (
    <div className="shap-content">
      <p className="shap-note">
        Mean absolute SHAP across {data.held_out_epochs.toLocaleString('en-US')} epochs
        from {data.held_out_subjects} held-out subjects. Reference: {data.background_subjects} development subjects.
      </p>
      <ul className="shap-list" aria-label="Top 10 features by mean absolute SHAP">
        {data.features.slice(0, 10).map(({ feature, mean_abs_shap }) => (
          <li key={feature}>
            <div className="shap-feature"><span>{feature}</span><strong>{mean_abs_shap.toFixed(3)}</strong></div>
            <div className="shap-track" aria-hidden="true">
              <span style={{ width: `${100 * mean_abs_shap / largest}%` }} />
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}

function IndividualPrediction({ state }: { state: ExplanationState }) {
  if (state.status !== 'ready') {
    const message = {
      idle: 'Play a recorded epoch, then choose Explain with logistic regression.',
      loading: 'Calculating the explanation…',
      error: 'The explanation could not be loaded. Try the displayed epoch again.',
    }[state.status];
    return <p className="shap-placeholder" role={state.status === 'error' ? 'alert' : 'status'}>{message}</p>;
  }
  const { result } = state;
  const visible = result.contributions.slice(0, 8);
  const others = result.contributions.slice(8);
  const remaining = others.reduce((total, item) => total + item.shap, 0);
  const largest = Math.max(...visible.map(({ shap }) => Math.abs(shap)), Math.abs(remaining)) || 1;

  return (
    <div className="shap-content">
      <p className="shap-note" role="status">
        Subject {result.subject_id} · Epoch {result.offset + 1} · Predicted class {result.prediction}
      </p>
      <dl className="shap-scores">
        <div><dt>Reference log-odds</dt><dd>{signed(result.base_log_odds)}</dd></div>
        <div><dt>Prediction log-odds</dt><dd>{signed(result.log_odds)}</dd></div>
        <div><dt>Class 1 probability</dt><dd>{(100 * result.class_one_probability).toFixed(1)}%</dd></div>
      </dl>
      <p className="shap-note">Positive values favor class 1. Negative values favor class 0.</p>
      <ul className="shap-list" aria-label="Largest signed SHAP contributions">
        {[...visible, { feature: `Remaining ${others.length} features (net)`, shap: remaining }].map(({ feature, shap }) => (
          <li key={feature}>
            <div className="shap-feature"><span>{feature}</span><strong>{signed(shap)}</strong></div>
            <div className="shap-track shap-signed" aria-hidden="true">
              <span
                className={shap < 0 ? 'shap-negative' : ''}
                style={{ width: `${50 * Math.abs(shap) / largest}%` }}
              />
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}

export function ShapPanel({ state }: { state: ExplanationState }) {
  return (
    <section className="shap-section" id="shap-analysis" aria-labelledby="shap-heading">
      <div className="shap-section-heading">
        <h2 id="shap-heading">Logistic regression explainability</h2>
        <p>SHAP feature contributions in class 1 log-odds</p>
      </div>
      <div className="shap-grid">
        <section className="panel" aria-labelledby="shap-global-heading">
          <div className="panel-heading"><h2 id="shap-global-heading">Global feature importance</h2></div>
          <GlobalFeatures />
        </section>
        <section id="shap-epoch" className="panel" aria-labelledby="shap-epoch-heading">
          <div className="panel-heading"><h2 id="shap-epoch-heading">Individual prediction</h2></div>
          <IndividualPrediction state={state} />
        </section>
      </div>
    </section>
  );
}
