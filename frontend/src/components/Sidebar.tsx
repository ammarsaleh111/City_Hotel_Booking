import { TASKS, TASK_LABELS } from '../services/display';

export type Page = 'overview' | 'comparison' | (typeof TASKS)[number];

export const PAGE_LABELS: Record<Page, string> = {
  overview: 'Overview',
  ...TASK_LABELS,
  comparison: 'Model Comparison',
};

const icons: Record<Page, string> = {
  overview: '▦', regression: '↑', classification: '◈', clustering: '⠿', comparison: '▥',
};

export function Sidebar({ page }: { page: Page }) {
  return (
    <aside className="sidebar">
      <a className="brand" href="#overview">
        <span className="brand-mark" aria-hidden="true">▥</span>
        <span>City Hotel <small>Booking Analytics</small></span>
      </a>
      <nav aria-label="Dashboard navigation">
        <span className="nav-heading">Workspace</span>
        {(['overview', ...TASKS, 'comparison'] as const).map((item) => (
          <a key={item} href={`#${item}`} aria-current={page === item ? 'page' : undefined}>
            <span className="nav-icon" aria-hidden="true">{icons[item]}</span>
            {PAGE_LABELS[item]}
          </a>
        ))}
      </nav>
      <div className="sidebar-foot">
        <span className="historical-mark" aria-hidden="true">◷</span>
        <div>City Hotel H2<small>Historical booking data</small></div>
      </div>
    </aside>
  );
}
