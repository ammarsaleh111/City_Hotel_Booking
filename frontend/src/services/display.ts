import type { Row, Task } from './api';

export const TASKS = ['regression', 'classification', 'clustering'] as const;
export const TASK_LABELS: Record<Task, string> = {
  regression: 'Regression',
  classification: 'Classification',
  clustering: 'Clustering',
};
export const PRIMARY_METRIC: Record<Task, string> = {
  regression: 'cv_mae',
  classification: 'cv_f1',
  clustering: 'silhouette',
};
const LABELS: Record<string, string> = {
  random_forest: 'Random Forest',
  logistic_regression: 'Logistic Regression',
  xgboost: 'XGBoost',
  catboost: 'CatBoost',
  ridge: 'Ridge',
  kmeans: 'K-Means',
  agglomerative: 'Agglomerative',
  dbscan: 'DBSCAN',
  baseline: 'Baseline',
  tuned: 'Optimized',
};

export function label(value: unknown): string {
  if (typeof value !== 'string' || !value) return 'Not available';
  return LABELS[value] ?? value.replaceAll('_', ' ').replace(/^./, (first) => first.toUpperCase());
}

export function metricValue(row: Row, key: string) {
  return row[key] ?? row[`${key}_mean`];
}

export function format(value: unknown, digits = 3): string {
  if (typeof value === 'number') return value.toLocaleString('en-US', { maximumFractionDigits: digits });
  if (typeof value === 'string' && value) return value;
  if (typeof value === 'boolean') return value ? 'Yes' : 'No';
  return 'Not available';
}

export function percent(value: number | null): string {
  return value == null ? 'Not available' : `${(value * 100).toFixed(1)}%`;
}

export const METRICS: Record<Task, Record<string, string>> = {
  regression: { cv_mae: 'CV MAE', cv_rmse: 'CV RMSE', cv_r2: 'CV R²' },
  classification: {
    cv_f1: 'CV F1', cv_accuracy: 'CV accuracy', cv_precision: 'CV precision',
    cv_recall: 'CV recall', cv_roc_auc: 'CV ROC-AUC', cv_pr_auc: 'CV PR-AUC',
  },
  clustering: {
    silhouette: 'Silhouette score', davies_bouldin: 'Davies–Bouldin index',
    calinski_harabasz: 'Calinski–Harabasz score', n_clusters_found: 'Cluster count',
    noise_pct: 'Noise (%)', runtime_sec: 'Runtime (s)',
  },
};
export const TIMES = {
  mean_fold_fit_seconds: 'Mean fold fit (s)', mean_fit_seconds: 'Mean fold fit (s)',
  final_fit_seconds: 'Final fit (s)',
};
