import { useEffect, useState } from 'react';
import { DashboardHeader } from './DashboardHeader';
import { formatCount, modelNames, percent } from './dashboardLabels';

type Result = {
  subject_id: number;
  epochs: number;
  class_counts: [number, number];
  accuracy: Record<string, number>;
};
type SubjectResults = { models: string[]; subjects: Result[] };
type SessionReport = SubjectResults & {
  development_loso?: SubjectResults & {
    mean_accuracy: { model: string; development: number; held_out: number }[];
  } | null;
};

export function SessionAnalysis() {
  const [report, setReport] = useState<SessionReport | null>(null);
  const [error, setError] = useState('');
  const [sortModel, setSortModel] = useState('');
  const [cohort, setCohort] = useState<'held-out' | 'development'>('held-out');

  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/sessions', { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) {
          const failure = await response.json();
          throw new Error(failure.detail || 'Held-out subject results could not be loaded.');
        }
        setReport(await response.json());
      })
      .catch((failure: Error) => {
        if (!controller.signal.aborted) setError(failure.message);
      });
    return () => controller.abort();
  }, []);

  const development = report?.development_loso;
  const isDevelopment = cohort === 'development' && Boolean(development);
  const results = isDevelopment ? development : report;
  const heading = isDevelopment ? 'Development LOSO subject accuracy' : 'Held-out subject accuracy';
  const rows = results ? [...results.subjects].sort((a, b) => {
    const gap = sortModel ? b.accuracy[sortModel] - a.accuracy[sortModel] : 0;
    return gap || a.subject_id - b.subject_id;
  }) : [];
  const epochs = rows.reduce((total, row) => total + row.epochs, 0);

  return (
    <>
      <DashboardHeader sessions />
      <main className="wrap session-analysis">
        <div className="page-heading">
          <div>
            <h1>Session Analysis</h1>
            <p>{development ? 'Compare development LOSO and saved held-out results across subjects.' : 'Compare model accuracy across the saved held-out STEW subjects.'}</p>
          </div>
          {report && <a className="session-export" href="/api/sessions/export.csv" download>{development ? 'Export held-out CSV' : 'Export CSV'}</a>}
        </div>
        {error && <p className="error" role="alert">{error}</p>}
        {!error && !report && <p role="status">Loading held-out subject results…</p>}
        {development && report && (
          <section className="panel session-cohorts" aria-labelledby="cohort-comparison-heading">
            <div className="panel-heading">
              <div>
                <h2 id="cohort-comparison-heading">Fixed classical model comparison</h2>
                <p>Mean per-subject accuracy for {development.subjects.length} development and {report.subjects.length} held-out subjects.</p>
              </div>
            </div>
            <div className="table-scroll" tabIndex={0} role="region" aria-label="Classical model cohort comparison">
              <table aria-label="Mean subject accuracy by cohort">
                <thead><tr><th scope="col">Model</th><th scope="col">Development LOSO</th><th scope="col">Saved held-out</th></tr></thead>
                <tbody>
                  {development.mean_accuracy.map(({ model, development, held_out }) => (
                    <tr key={model}>
                      <th scope="row">{modelNames[model] ?? model}</th>
                      <td>{percent(development)}</td>
                      <td>{percent(held_out)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}
        {development && (
          <div className="session-tabs" role="group" aria-label="Subject cohort">
            <button aria-pressed={!isDevelopment} onClick={() => { setCohort('held-out'); setSortModel(''); }}>Held-out subjects</button>
            <button aria-pressed={isDevelopment} onClick={() => { setCohort('development'); setSortModel(''); }}>Development LOSO</button>
          </div>
        )}
        {results && (
          <section className="panel" aria-labelledby="subject-comparison-heading">
            <div className="panel-heading session-comparison-heading">
              <div>
                <h2 id="subject-comparison-heading">{heading}</h2>
                <p>{rows.length} subjects <span className="separator">·</span> {formatCount(epochs)} evaluated epochs <span className="separator">·</span> {results.models.length} models</p>
              </div>
              <div className="toolbar session-sort">
                <label>Sort by
                  <select value={sortModel} onChange={(event) => setSortModel(event.target.value)}>
                    <option value="">Subject ID</option>
                    {results.models.map((name) => (
                      <option key={name} value={name}>{modelNames[name] ?? name} accuracy</option>
                    ))}
                  </select>
                </label>
              </div>
            </div>
            <div className="table-scroll" tabIndex={0} role="region" aria-label="Subject accuracy comparison">
              <table className="session-table" aria-label={isDevelopment ? 'Development LOSO accuracy by subject and model' : 'Held-out accuracy by subject and model'}>
                <thead>
                  <tr>
                    <th scope="col" aria-sort={sortModel ? undefined : 'ascending'}>Subject</th>
                    <th scope="col">Epochs</th>
                    {results.models.map((name) => (
                      <th key={name} scope="col" aria-sort={sortModel === name ? 'descending' : undefined}>
                        {modelNames[name] ?? name}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {rows.map((row) => (
                    <tr key={row.subject_id}>
                      <th scope="row">Subject {row.subject_id}</th>
                      <td>{formatCount(row.epochs)}</td>
                      {results.models.map((name) => (
                        <td key={name} style={{ backgroundColor: `rgba(105, 226, 202, ${0.22 * row.accuracy[name]})` }}>
                          {percent(row.accuracy[name])}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="session-note">{isDevelopment
              ? `Each score comes from a fresh model fitted on the other ${rows.length - 1} development subjects.`
              : 'Accuracy is the share of recorded epochs classified correctly for each subject. The CSV includes class counts and unrounded accuracy.'}</p>
          </section>
        )}
      </main>
    </>
  );
}
