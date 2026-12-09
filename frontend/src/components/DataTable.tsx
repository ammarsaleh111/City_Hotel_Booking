import type { ReactNode } from 'react';
import type { Row } from '../services/api';

export interface Column {
  key: string;
  heading: string;
  display: (row: Row) => ReactNode;
  numeric?: boolean;
}

export function DataTable({ rows, columns, title }: { rows: Row[]; columns: Column[]; title: string }) {
  return (
    <div className="table-scroll">
      <table aria-label={title}>
        <thead><tr>{columns.map((column) => (
          <th key={column.key} scope="col" className={column.numeric ? 'numeric' : undefined}>
            {column.heading}
          </th>
        ))}</tr></thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={index}>
              {columns.map((column, columnIndex) => {
                const props = { className: column.numeric ? 'numeric' : undefined };
                return columnIndex === 0
                  ? <th key={column.key} scope="row" {...props}>{column.display(row)}</th>
                  : <td key={column.key} {...props}>{column.display(row)}</td>;
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
