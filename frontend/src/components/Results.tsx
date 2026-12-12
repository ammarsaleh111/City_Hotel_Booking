import { lazy, Suspense, type ComponentProps, type ReactNode } from 'react';
import type { Report, Row, Task, TaskResults } from '../services/api';
import { format, label, metricValue, METRICS, TASK_LABELS, TIMES } from '../services/display';
import { DataTable, type Column } from './DataTable';
const Chart = lazy(() => import('./ModelChart'));

export function ModelChart(props: ComponentProps<typeof Chart>) {
  return (
    <Suspense fallback={<div className="card chart-card"><p className="empty">Loading chart…</p></div>}>
      <Chart {...props} />
    </Suspense>
  );
}

export function Notice({ children, error = false }: { children: ReactNode; error?: boolean }) {
  return <div className={`notice${error ? ' error' : ''}`} role={error ? 'alert' : 'status'}>{children}</div>;
}

export function Parameters({ value }: { value: Row[string] }) {
  if (typeof value !== 'string' || !value) return <span className="muted">Not available</span>;
  let lines = value;
  try {
    lines = Object.entries(JSON.parse(value)).map(([key, setting]) =>
      `${key.replace(/^model__/, '')} = ${JSON.stringify(setting)}`,
    ).join('\n');
  } catch {
    // Some legacy exports preserve non-JSON estimator values, such as NaN.
  }
  return <details className="parameters"><summary>View settings</summary><pre>{lines}</pre></details>;
}

function numberColumns(entries: Record<string, string>): Column[] {
  return Object.entries(entries).map(([key, heading]) => ({
    key, heading, numeric: true, display: (row) => {
      const metric = metricValue(row, key);
      return metric == null ? <span className="muted">Not available</span> : format(metric, 4);
    },
  }));
}

export function ReportTable({ report, task }: { report: Report; task: Task }) {
  const metrics = METRICS[task];
  const holdout = task === 'clustering' ? {} : Object.fromEntries(
    Object.entries(metrics)
      .map(([key, title]) => [key.replace('cv_', 'test_'), title.replace(/^CV /, 'Holdout ')])
      .filter(([key]) => report.rows.some((row) => row[key] != null)),
  );
  const times = Object.fromEntries(Object.entries(TIMES).filter(([key]) =>
    report.rows.some((row) => row[key] != null),
  ));
  const columns: Column[] = [
    { key: 'model', heading: task === 'clustering' ? 'Algorithm' : 'Model', display: (row) => label(row.model ?? row.algorithm) },
    { key: 'version', heading: 'Run', display: (row) => (
      <span className={`run-pill ${row.version === 'tuned' || row.stage === 'tuned' ? 'optimized' : ''}`}>
        {label(row.version ?? row.stage)}
      </span>
    ) },
    ...numberColumns(metrics),
    ...numberColumns(task === 'clustering' ? { n_samples_fitted: 'Sample size', inertia: 'Inertia' } : { ...holdout, ...times }),
    { key: 'parameters', heading: 'Hyperparameters', display: (row) => <Parameters value={row.parameters} /> },
  ];
  return (
    <section className="card table-card">
      <div className="card-heading">
        <h2>{report.title}</h2>
        <p>{report.source}{report.metadata.cv_folds ? ` · ${report.metadata.cv_folds} CV folds` : ''}</p>
      </div>
      <DataTable rows={report.rows} columns={columns} title={report.title} />
    </section>
  );
}

export function TaskReport({ task, results }: { task: Task; results: TaskResults }) {
  const primary = results.reports[0];
  return (
    <div className="stack">
      {results.selection && (
        <div className="selection-line">
          <span>{results.selection.basis}</span>
          <strong>{label(results.selection.model)} · {label(results.selection.version)}</strong>
        </div>
      )}
      {primary ? (
        <>
          <ModelChart task={task} rows={primary.rows} title={`${TASK_LABELS[task]} performance`}
            description={task === 'clustering'
              ? 'Algorithms were evaluated on different sample sizes.'
              : task === 'regression' ? 'Selection uses the lowest grouped CV MAE.'
                : 'Selection uses the highest CV F1 for cancellations.'} />
          {results.reports.map((report) => <ReportTable key={report.source} report={report} task={task} />)}
        </>
      ) : <Notice>Not available. {results.message}</Notice>}
    </div>
  );
}

export function TrialTable({ task, report }: { task: Task; report: Pick<Report, 'source' | 'rows'> }) {
  const columns: Column[] = [
    { key: 'model', heading: task === 'clustering' ? 'Algorithm' : 'Model', display: (row) => label(row.model ?? row.algorithm) },
    { key: 'candidate', heading: task === 'clustering' ? 'Valid' : 'Candidate',
      display: (row) => format(row.candidate ?? row.valid) },
    ...numberColumns(METRICS[task]),
    ...numberColumns(task === 'clustering' ? { n_samples_fitted: 'Sample size' } : { mean_fold_fit_seconds: 'Mean fold fit (s)' }),
    { key: 'parameters', heading: 'Hyperparameters', display: (row) => <Parameters value={row.parameters} /> },
  ];
  return (
    <details className="card trial-card">
      <summary>{report.rows.length} saved trials <span>{report.source}</span></summary>
      <DataTable rows={report.rows} columns={columns} title={`${TASK_LABELS[task]} tuning trials`} />
    </details>
  );
}
