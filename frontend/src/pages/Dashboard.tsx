import { ModelChart, Notice } from '../components/Results';
import { StatCard } from '../components/StatCard';
import { useResource, type Comparison, type Summary } from '../services/api';
import { format, label, metricValue, percent, TASKS, TASK_LABELS } from '../services/display';

const descriptions = {
  regression: 'Average daily rate',
  classification: 'Booking cancellation',
  clustering: 'Booking segments',
};
const taskIcons = { regression: '↑', classification: '◈', clustering: '⠿' };

export function Dashboard({ refresh }: { refresh: number }) {
  const summary = useResource<Summary>('/api/dashboard/summary', refresh);
  const comparison = useResource<Comparison>('/api/models/comparison', refresh);
  const data = summary.data;
  const classification = data?.tasks.classification;
  const clustering = data?.tasks.clustering;
  const dataset = data?.dataset;
  const report = comparison.data?.classification.reports[0];
  const years = dataset?.arrival_year_start != null && dataset.arrival_year_end != null
    ? `${dataset.arrival_year_start}–${dataset.arrival_year_end}`
    : null;

  return (
    <div className="stack">
      {summary.error && <Notice error>{summary.error}</Notice>}
      {comparison.error && <Notice error>{comparison.error}</Notice>}
      {summary.loading && !data && <Notice>Loading dashboard data…</Notice>}
      {dataset?.message && <Notice>{dataset.message}</Notice>}
      {data && (
        <>
          <section className="stats-grid" aria-label="Dataset and model summary">
            <StatCard title="Total bookings" value={format(dataset?.total_records)} symbol="▤"
              detail={years ? `City Hotel H2 · ${years}` : 'City Hotel H2 dataset'} />
            <StatCard title="Dataset features" value={format(dataset?.feature_count)} symbol="▥"
              detail={dataset?.total_columns == null ? 'Excludes both targets' : `${format(dataset.total_columns)} columns with targets`} />
            <StatCard title="ML tasks" value={format(data.task_count)} symbol="◫" detail="Regression, classification, clustering" />
            <StatCard title="Cancellation rate" value={percent(dataset?.cancellation_rate ?? null)} symbol="%"
              detail="Historical share of bookings" />
          </section>
          <div className="overview-grid">
            {report ? <ModelChart task="classification" rows={report.rows} title="Model performance"
              description="Cancellation models · baseline and optimized" />
              : <section className="card chart-card">
                <div className="card-heading"><h2>Model performance</h2><p>Booking cancellation models</p></div>
                <p className="empty">{comparison.loading ? 'Loading comparison…' : 'Not available. No saved comparison.'}</p>
              </section>}
            <section className="card snapshot">
              <div className="card-heading"><h2>Model highlights</h2><p>From the saved experiments</p></div>
              <dl>
                <div><dt>Selected ADR model</dt><dd>{label(data.tasks.regression?.model)}</dd>
                  {data.tasks.regression && <small>{data.tasks.regression.basis} · CV MAE {format(metricValue(data.tasks.regression.metrics, 'cv_mae'))}</small>}</div>
                <div><dt>Cancellation model</dt><dd>{label(classification?.model)}</dd>
                  {classification && <small>{classification.basis} · CV F1 {format(metricValue(classification.metrics, 'cv_f1'))}</small>}</div>
                <div><dt>Clustering profiles</dt><dd>{label(clustering?.model)}</dd>
                  {clustering && <small>{format(clustering.metrics.n_clusters_found)} clusters · Silhouette {format(clustering.metrics.silhouette)}</small>}</div>
              </dl>
              <a className="text-link" href="#comparison">Compare all models <span aria-hidden="true">→</span></a>
            </section>
          </div>
          <section aria-labelledby="tasks-title" className="task-section">
            <div className="section-heading"><h2 id="tasks-title">Explore the ML tasks</h2></div>
            <div className="tasks-grid">
              {TASKS.map((task) => (
                <a className="card task-card" href={`#${task}`} key={task}>
                  <span className="task-icon" aria-hidden="true">{taskIcons[task]}</span>
                  <div><h3>{TASK_LABELS[task]}</h3><p>{descriptions[task]}</p></div>
                  <span className="arrow" aria-hidden="true">→</span>
                </a>
              ))}
            </div>
          </section>
        </>
      )}
    </div>
  );
}
