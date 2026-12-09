import { useState } from 'react';
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import type { Row, Task } from '../services/api';
import { format, label, metricValue, METRICS, PRIMARY_METRIC, TIMES } from '../services/display';

function chartData(rows: Row[], metric: string) {
  const groups = new Map<string, { name: string; baseline?: number; tuned?: number }>();
  for (const row of rows) {
    const name = label(row.model ?? row.algorithm);
    const stage = row.version ?? row.stage;
    const value = metricValue(row, metric);
    if (typeof value !== 'number' || (stage !== 'baseline' && stage !== 'tuned')) continue;
    const group = groups.get(name) ?? { name };
    group[stage] = value;
    groups.set(name, group);
  }
  return [...groups.values()];
}

export default function ModelChart({ rows, task, title, description }: {
  rows: Row[];
  task: Task;
  title: string;
  description?: string;
}) {
  const [metric, setMetric] = useState(PRIMARY_METRIC[task]);
  const options = Object.entries(task === 'clustering' ? METRICS[task] : { ...METRICS[task], ...TIMES })
    .filter(([key]) => chartData(rows, key).length);
  const current = options.find(([key]) => key === metric) ?? options[0];
  const data = current ? chartData(rows, current[0]) : [];
  const bothStages = data.some((row) => row.baseline !== undefined) &&
    data.some((row) => row.tuned !== undefined);

  return (
    <section className="card chart-card">
      <div className="card-heading chart-heading">
        <div><h2>{title}</h2>{description && <p>{description}</p>}</div>
        {current && <select aria-label={`Metric for ${title}`} value={current[0]}
          onChange={(event) => setMetric(event.target.value)}>
          {options.map(([key, name]) => <option key={key} value={key}>{name}</option>)}
        </select>}
      </div>
      {current ? (
        <div className="chart" aria-label={current[1]}>
          <ResponsiveContainer width="100%" height="100%" minWidth={0}>
            <BarChart data={data} margin={{ top: 8, right: 5, left: -15, bottom: 2 }} barGap={5}>
              <CartesianGrid stroke="#e8edf5" strokeDasharray="4 4" vertical={false} />
              <XAxis dataKey="name" axisLine={false} tickLine={false} tickMargin={10}
                interval={0} tick={{ fill: '#475569', fontSize: 11 }}
                tickFormatter={(name) => ({ 'Logistic Regression': 'Logistic Reg.', 'Agglomerative': 'Agglom.' })[name as string] ?? name} />
              <YAxis axisLine={false} tickLine={false} tickMargin={7} tickCount={5}
                tick={{ fill: '#64748b', fontSize: 11 }}
                domain={task === 'classification' && current[0].startsWith('cv_') ? [0, 1] : ['auto', 'auto']}
                tickFormatter={(value) => format(value, 2)} />
              <Tooltip formatter={(value) => format(value, 4)} cursor={{ fill: '#f2f6fc' }} />
              {bothStages && (
                <Legend iconType="circle" iconSize={8} wrapperStyle={{ fontSize: 12, paddingTop: 13 }}
                  formatter={(name) => <span className="muted">{name}</span>} />
              )}
              {data.some((row) => row.baseline !== undefined) &&
                <Bar dataKey="baseline" name="Baseline" fill="#a8bef7" maxBarSize={31} radius={[4, 4, 0, 0]} isAnimationActive={false} />}
              {data.some((row) => row.tuned !== undefined) &&
                <Bar dataKey="tuned" name="Optimized" fill="#285dde" maxBarSize={31} radius={[4, 4, 0, 0]} isAnimationActive={false} />}
            </BarChart>
          </ResponsiveContainer>
        </div>
      ) : <p className="empty">Not available. No comparable scores in the saved report.</p>}
    </section>
  );
}
