import { useState } from 'react';
import { Notice, TaskReport, TrialTable } from '../components/Results';
import { useResource, type Comparison, type Task, type Tuning } from '../services/api';
import { TASKS, TASK_LABELS } from '../services/display';

export function ModelComparison({ refresh }: { refresh: number }) {
  const [task, setTask] = useState<Task>('classification');
  const comparison = useResource<Comparison>('/api/models/comparison', refresh);
  const tuning = useResource<Tuning>('/api/models/tuning', refresh);
  return (
    <div className="stack">
      <div className="segments" aria-label="Compare by task">
        {TASKS.map((item) => (
          <button type="button" key={item} aria-pressed={item === task} onClick={() => setTask(item)}>
            {TASK_LABELS[item]}
          </button>
        ))}
      </div>
      {comparison.error && <Notice error>{comparison.error}</Notice>}
      {comparison.loading && !comparison.data && <Notice>Loading model comparisons…</Notice>}
      {comparison.data && <TaskReport key={task} task={task} results={comparison.data[task]} />}
      <section className="stack" aria-labelledby="trial-heading">
        <div className="section-heading"><h2 id="trial-heading">Hyperparameter trials</h2></div>
        {tuning.error && <Notice error>{tuning.error}</Notice>}
        {tuning.loading && !tuning.data && <Notice>Loading tuning results…</Notice>}
        {tuning.data && (tuning.data[task].length
          ? tuning.data[task].map((report) => <TrialTable key={report.source} task={task} report={report} />)
          : <Notice>Not available. No saved {task} tuning trials were found.</Notice>)}
      </section>
    </div>
  );
}
