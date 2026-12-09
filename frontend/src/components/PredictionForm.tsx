import { useState, type FormEvent } from 'react';
import { request, type Field, type Prediction, type PredictionStatus, type SupervisedTask } from '../services/api';
import { format, percent } from '../services/display';
import { Notice } from './Results';

function BookingField({ field }: { field: Field }) {
  const { name, label, required } = field;
  const options = name === 'IsRepeatedGuest' ? ['0', '1'] : field.enum;
  return (
    <label className="field">
      <span>{label}{!required && <small>Optional</small>}</span>
      {options
        ? <select name={name} required={required} defaultValue="">
            <option value="" disabled>Select an option</option>
            {options.map((option) => <option key={option} value={option}>
              {name === 'IsRepeatedGuest' ? (option === '1' ? 'Yes' : 'No') : option}
            </option>)}
          </select>
        : <input name={name} required={required} type={field.type === 'integer' ? 'number' : 'text'}
            min={field.minimum} max={field.maximum} maxLength={field.maxLength} />}
    </label>
  );
}

export function PredictionForm({ task, status }: { task: SupervisedTask; status: PredictionStatus }) {
  const [result, setResult] = useState<Prediction>();
  const [error, setError] = useState('');
  const [pending, setPending] = useState(false);
  const regression = task === 'regression';

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (pending || !status.available) return;
    const data = new FormData(event.currentTarget);
    const payload = Object.fromEntries(status.fields.map(({ name, type }) => {
      const value = String(data.get(name) ?? '').trim();
      return [name, value === '' ? null : type === 'integer' ? Number(value) : value];
    }));
    setPending(true);
    setResult(undefined);
    setError('');
    try {
      setResult(await request<Prediction>(`/api/${task}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }));
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : 'Could not generate a prediction.');
    } finally {
      setPending(false);
    }
  }

  return (
    <section className="card prediction-card" aria-labelledby="prediction-title" id={`${task}-predict`}>
      <div className="card-heading">
        <h2 id="prediction-title">{regression ? 'ADR prediction' : 'Cancellation prediction'}</h2>
        <p>{status.model ? `Fitted model · ${status.model}` : 'Enter details known when the booking is made.'}</p>
      </div>
      {status.message && <Notice>{status.message}</Notice>}
      <form onSubmit={submit}>
        <fieldset disabled={!status.available || pending}>
          <legend className="visually-hidden">Booking details</legend>
          <div className="field-grid">
            {status.fields.map((field) => <BookingField key={field.name} field={field} />)}
          </div>
          <button type="submit" className="primary-button">{pending ? 'Predicting…' : 'Predict'}</button>
        </fieldset>
      </form>
      {error && <Notice error>{error}</Notice>}
      {result && (
        <div className="prediction-result" role="status">
          <span>{result.model}</span>
          <strong>{'adr' in result ? format(result.adr, 2) : result.canceled ? 'Canceled' : 'Not canceled'}</strong>
          <span>{'adr' in result ? 'Predicted average daily rate' : `Cancellation probability · ${percent(result.cancellation_probability)}`}</span>
        </div>
      )}
    </section>
  );
}
