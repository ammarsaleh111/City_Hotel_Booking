export function StatCard({ title, value, detail, symbol }: {
  title: string;
  value: string;
  detail: string;
  symbol: string;
}) {
  return (
    <article className="card stat">
      <div className="stat-top"><h2>{title}</h2><span aria-hidden="true">{symbol}</span></div>
      <strong>{value}</strong>
      <p>{detail}</p>
    </article>
  );
}
