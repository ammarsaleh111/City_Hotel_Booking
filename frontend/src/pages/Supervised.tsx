import { PredictionForm } from '../components/PredictionForm';
import { Notice, TaskReport } from '../components/Results';
import { useResource, type SupervisedResults, type SupervisedTask } from '../services/api';

export function Supervised({ task, refresh }: { task: SupervisedTask; refresh: number }) {
  const { data, error, loading } = useResource<SupervisedResults>(`/api/${task}/results`, refresh);
  return (
    <div className="stack">
      {error && <Notice error>{error}</Notice>}
      {loading && !data && <Notice>Loading model results…</Notice>}
      {data && (
        <>
          <TaskReport task={task} results={data} />
          <PredictionForm task={task} status={data.prediction} />
        </>
      )}
    </div>
  );
}
