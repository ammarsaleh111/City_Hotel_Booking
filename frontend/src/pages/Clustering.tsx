import { Notice, TaskReport } from '../components/Results';
import { apiUrl, useResource, type ClusteringResults, type Visualization } from '../services/api';
import { format } from '../services/display';

export function Clustering({ refresh }: { refresh: number }) {
  const results = useResource<ClusteringResults>('/api/clustering/results', refresh);
  const plots = useResource<Visualization>('/api/clustering/visualization', refresh);
  return (
    <div className="stack">
      {results.error && <Notice error>{results.error}</Notice>}
      {results.loading && !results.data && <Notice>Loading clustering results…</Notice>}
      {results.data && (
        <>
          <TaskReport task="clustering" results={results.data} />
          <section aria-labelledby="profiles-title">
            <div className="section-heading"><h2 id="profiles-title">Cluster characteristics</h2>
              <p>Saved K-Means booking segments</p></div>
            {results.data.profiles.length ? (
              <div className="profiles-grid">
                {results.data.profiles.map((profile) => (
                  <article className="card profile-card" key={String(profile.cluster)}>
                    <span className="run-pill optimized">Cluster {format(profile.cluster)}</span>
                    <h3>{format(profile.segment_label)}</h3>
                    <p>{format(profile.segment_description)}</p>
                    <dl>
                      <div><dt>Bookings</dt><dd>{format(profile.booking_count)}</dd></div>
                      <div><dt>Dataset share (%)</dt><dd>{format(profile.share_pct)}</dd></div>
                      <div><dt>Observed mean ADR</dt><dd>{format(profile.posthoc_avg_adr, 2)}</dd></div>
                      <div><dt>Observed cancellations (%)</dt><dd>{format(profile.posthoc_cancellation_rate_pct, 2)}</dd></div>
                    </dl>
                  </article>
                ))}
              </div>
            ) : <Notice>Not available. No saved cluster profiles were found.</Notice>}
          </section>
        </>
      )}
      {plots.error && <Notice error>{plots.error}</Notice>}
      {plots.loading && !plots.data && <Notice>Loading saved figures…</Notice>}
      {plots.data && (
        <section aria-labelledby="figures-title">
          <div className="section-heading"><h2 id="figures-title">Saved visualizations</h2></div>
          {plots.data.message && <Notice>Not available. {plots.data.message}</Notice>}
          <div className="figures-grid">
            {plots.data.figures.map((figure) => {
              const url = apiUrl(`${figure.url}?refresh=${refresh}`);
              return <figure className="card figure-card" key={figure.url}>
                <figcaption>{figure.title}</figcaption>
                <a href={url} target="_blank" rel="noreferrer">
                  <img src={url} alt={figure.title} loading="lazy" />
                </a>
              </figure>;
            })}
          </div>
        </section>
      )}
    </div>
  );
}
