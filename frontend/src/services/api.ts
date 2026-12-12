import { useEffect, useState } from 'react';

export type Task = 'regression' | 'classification' | 'clustering';
export type SupervisedTask = Exclude<Task, 'clustering'>;
export type Row = Record<string, string | number | boolean | null>;

export interface Selection {
  model: string;
  version: string | null;
  basis: string;
  source: string;
  metrics: Row;
}

export interface Report {
  title: string;
  source: string;
  metadata: { cv_folds?: number; selection_metric?: string };
  rows: Row[];
}

export interface Field {
  name: string;
  label: string;
  required: boolean;
  type: 'integer' | 'string';
  enum?: string[];
  minimum?: number;
  maximum?: number;
  maxLength?: number;
}

export interface PredictionStatus {
  available: boolean;
  artifact: string;
  model: string | null;
  message: string | null;
  fields: Field[];
}

export interface TaskResults {
  reports: Report[];
  selection: Selection | null;
  message: string | null;
}

export interface SupervisedResults extends TaskResults {
  prediction: PredictionStatus;
}

export interface ClusteringResults extends TaskResults {
  profiles: Row[];
}

export interface Dataset {
  name: string;
  source: string;
  total_records: number | null;
  total_columns: number | null;
  feature_count: number | null;
  arrival_year_start: number | null;
  arrival_year_end: number | null;
  cancellation_rate: number | null;
  message: string | null;
}

export interface Summary {
  dataset: Dataset;
  task_count: number;
  tasks: Record<Task, Selection | null>;
}

export interface Visualization {
  figures: { title: string; url: string }[];
  message: string | null;
}

export type Comparison = Record<Task, TaskResults>;
export type Tuning = Record<Task, Pick<Report, 'source' | 'rows'>[]>;
export type Prediction =
  | { model: string; adr: number }
  | { model: string; canceled: boolean; cancellation_probability: number | null };

const apiOrigin = (import.meta.env.VITE_API_URL ?? '').replace(/\/$/, '');

export function apiUrl(path: string) {
  return apiOrigin + path;
}

export async function request<T>(path: string, options?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(apiUrl(path), options);
  } catch (error) {
    if (options?.signal?.aborted) throw error;
    throw new Error('Could not reach the API. Check the backend and try again.');
  }
  const payload = await response.json().catch(() => null);
  if (!response.ok || payload === null) {
    if (typeof payload?.detail === 'string') throw new Error(payload.detail);
    if (Array.isArray(payload?.detail)) {
      const errors = payload.detail.map(({ field, message }: { field: string; message: string }) =>
        field === 'body' ? message.replace(/^Value error, /, '') : `${field} — ${message}`,
      );
      throw new Error(errors.join(' '));
    }
    throw new Error('Could not load data from the API. Check the backend and try again.');
  }
  return payload;
}

export function useResource<T>(path: string, refresh: number) {
  const [data, setData] = useState<T>();
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError('');
    request<T>(path, { signal: controller.signal })
      .then((result) => { if (!controller.signal.aborted) setData(result); })
      .catch((failure: Error) => { if (!controller.signal.aborted) setError(failure.message); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [path, refresh]);

  return { data, error, loading };
}
