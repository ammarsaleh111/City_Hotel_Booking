import { useEffect, useState } from 'react';
import { Sidebar, PAGE_LABELS, type Page } from './components/Sidebar';
import { Dashboard } from './pages/Dashboard';
import { Supervised } from './pages/Supervised';
import { Clustering } from './pages/Clustering';
import { ModelComparison } from './pages/ModelComparison';

const pageTitles: Record<Page, string> = {
  overview: 'Dashboard overview',
  regression: 'ADR regression',
  classification: 'Cancellation classification',
  clustering: 'Booking clusters',
  comparison: 'Model comparison',
};

const pageDescriptions: Record<Page, string> = {
  overview: 'Historical booking demand and machine learning results for City Hotel.',
  regression: 'Compare average daily rate models and predict ADR from booking details.',
  classification: 'Compare cancellation models and predict whether a booking will be canceled.',
  clustering: 'Explore algorithms and booking segments from saved clustering experiments.',
  comparison: 'Compare baseline and optimized runs across the three machine learning tasks.',
};

function currentPage(): Page {
  const hash = window.location.hash.slice(1);
  return Object.hasOwn(PAGE_LABELS, hash) ? hash as Page : 'overview';
}

export function App() {
  const [page, setPage] = useState(currentPage);
  const [refresh, setRefresh] = useState(0);

  useEffect(() => {
    function navigate() {
      setPage(currentPage());
      window.scrollTo(0, 0);
    }
    window.addEventListener('hashchange', navigate);
    return () => window.removeEventListener('hashchange', navigate);
  }, []);

  useEffect(() => {
    document.title = `${PAGE_LABELS[page]} | City Hotel Analytics`;
  }, [page]);

  return (
    <>
      <a href="#content" className="skip-link" onClick={(event) => {
        event.preventDefault();
        document.getElementById('content')?.focus();
      }}>Skip to content</a>
      <Sidebar page={page} />
      <main id="content" className="main" tabIndex={-1}>
        <div className="topbar">
          <div className="breadcrumb"><span>Analytics</span><span aria-hidden="true">/</span><strong>{PAGE_LABELS[page]}</strong></div>
          <button className="secondary-button" type="button" onClick={() => setRefresh((value) => value + 1)}>
            <span aria-hidden="true">↻</span> Refresh data
          </button>
        </div>
        <div className="content">
          <header className="page-heading">
            <h1>{pageTitles[page]}</h1>
            <p>{pageDescriptions[page]}</p>
          </header>
          {page === 'overview' && <Dashboard refresh={refresh} />}
          {(page === 'regression' || page === 'classification') && <Supervised key={page} task={page} refresh={refresh} />}
          {page === 'clustering' && <Clustering refresh={refresh} />}
          {page === 'comparison' && <ModelComparison refresh={refresh} />}
        </div>
      </main>
    </>
  );
}
