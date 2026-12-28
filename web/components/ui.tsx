"use client";

import { type FormEvent, type ReactNode, useId, useState } from "react";
import { excerpt, isArabic, useDocument } from "@/lib/document";

export type Notion = { id: string; title: string; view: ReactNode };

/** Page de l'atelier : la liste des notions à gauche, la notion choisie à droite. */
export function Chapter({ title, intro, notions }: { title: string; intro: string; notions: Notion[] }) {
  const [current, setCurrent] = useState(notions[0].id);
  return (
    <main className="chapter">
      <header className="chapter-head">
        <h1>{title}</h1>
        <p>{intro}</p>
      </header>
      <nav className="notions" aria-label="Notions de la page">
        {notions.map((n) => (
          <button key={n.id} type="button" aria-current={n.id === current} onClick={() => setCurrent(n.id)}>
            {n.title}
          </button>
        ))}
      </nav>
      <div className="stage">
        {notions.map((n) => (
          <section key={n.id} hidden={n.id !== current} aria-label={n.title}>
            <h2>{n.title}</h2>
            {n.view}
          </section>
        ))}
      </div>
    </main>
  );
}

export function Lead({ children }: { children: ReactNode }) {
  return <p className="lead">{children}</p>;
}

/** Zone de saisie avec un bouton pour reprendre le document importé. */
export function TextForm({
  value, onChange, onRun, busy, action, max = 1200, label = "Texte à analyser", rows = 4, single = false, children,
}: {
  value: string; onChange: (v: string) => void; onRun: () => void; busy: boolean; action: string; max?: number;
  label?: string; rows?: number; single?: boolean; children?: ReactNode;
}) {
  const id = useId();
  const doc = useDocument();
  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (value.trim()) onRun();
  };
  return (
    <form className="form" onSubmit={submit}>
      <div className="form-top">
        <label htmlFor={id}>{label}</label>
        {doc && !single && (
          <button type="button" className="link" onClick={() => onChange(excerpt(doc.text, max))}>
            Reprendre le début de « {doc.name} »
          </button>
        )}
      </div>
      {single ? (
        <input id={id} value={value} dir="auto" onChange={(e) => onChange(e.target.value)} />
      ) : (
        <textarea id={id} rows={rows} value={value} dir={isArabic(value) ? "rtl" : "ltr"} onChange={(e) => onChange(e.target.value)} />
      )}
      {children && <div className="options">{children}</div>}
      <button className="primary" disabled={busy || !value.trim()}>{busy ? "Calcul en cours…" : action}</button>
    </form>
  );
}

/** Lien qui remplit la saisie et lance le calcul, pour que le résultat suive toujours le texte. */
export function Example({ text, busy, onPick, children }: {
  text: string; busy: boolean; onPick: (text: string) => void; children: ReactNode;
}) {
  return <button type="button" className="link" disabled={busy} onClick={() => onPick(text)}>{children}</button>;
}

export function Check({ label, checked, onChange }: { label: string; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="check">
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      {label}
    </label>
  );
}

export function Select<T extends string>({ label, value, options, onChange }: {
  label: string; value: T; options: readonly (readonly [T, string])[]; onChange: (v: T) => void;
}) {
  return (
    <label className="field">
      <span>{label}</span>
      <select value={value} onChange={(e) => onChange(e.target.value as T)}>
        {options.map(([v, text]) => <option key={v} value={v}>{text}</option>)}
      </select>
    </label>
  );
}

export function Range({ label, value, min, max, step = 1, onChange }: {
  label: string; value: number; min: number; max: number; step?: number; onChange: (v: number) => void;
}) {
  return (
    <label className="field">
      <span>{label} : <output>{value.toLocaleString("fr-FR")}</output></span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
    </label>
  );
}

export function Failure({ text }: { text: string | null }) {
  return text ? <p className="failure" role="alert">{text}</p> : null;
}

export function Note({ children }: { children: ReactNode }) {
  return <p className="note">{children}</p>;
}

/** Barres horizontales : une seule série, valeur écrite au bout. */
export function Bars({ rows, max, format = (v) => v.toLocaleString("fr-FR") }: {
  rows: { label: string; value: number; hint?: string }[]; max?: number; format?: (v: number) => string;
}) {
  const top = max ?? Math.max(...rows.map((r) => Math.abs(r.value)), 1e-9);
  return (
    <ul className="bars">
      {rows.map((r) => (
        <li key={r.label} title={`${r.label} : ${format(r.value)}`}>
          <span className="bar-label" dir="auto">{r.label}{r.hint && <small>{r.hint}</small>}</span>
          <span className="bar-track"><span style={{ width: `${(Math.abs(r.value) / top) * 100}%` }} /></span>
          <span className="bar-value">{format(r.value)}</span>
        </li>
      ))}
    </ul>
  );
}

/** Matrice documents × termes. L'intensité du fond suit la valeur. */
export function Matrix({ columns, rows, data, digits = 0, corner = "" }: {
  columns: string[]; rows: string[]; data: (number | null)[][]; digits?: number; corner?: string;
}) {
  const top = Math.max(...data.flat().map((v) => v ?? 0), 1e-9);
  return (
    <div className="scroll">
      <table className="matrix">
        <thead>
          <tr><th scope="col">{corner}</th>{columns.map((c) => <th key={c} scope="col" dir="auto">{c}</th>)}</tr>
        </thead>
        <tbody>
          {data.map((line, i) => (
            <tr key={i}>
              <th scope="row" dir="auto">{rows[i]}</th>
              {line.map((v, j) => (
                <td key={j} title={`${rows[i]} × ${columns[j]}`} data-zero={!v}
                  style={v && v > 0 ? { backgroundColor: `rgb(42 120 214 / ${(0.08 + 0.32 * (v / top)).toFixed(2)})` } : undefined}>
                  {v === null ? "–" : v.toLocaleString("fr-FR", { minimumFractionDigits: v ? digits : 0, maximumFractionDigits: digits })}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Table({ head, rows }: { head: string[]; rows: ReactNode[][] }) {
  return (
    <div className="scroll">
      <table>
        <thead><tr>{head.map((h) => <th key={h} scope="col">{h}</th>)}</tr></thead>
        <tbody>{rows.map((r, i) => <tr key={i}>{r.map((c, j) => <td key={j} dir="auto">{c}</td>)}</tr>)}</tbody>
      </table>
    </div>
  );
}

const KINDS: Record<string, string> = {
  PER: "per", PERSON: "per", ORG: "org", ORGANIZATION: "org", LOC: "loc", GPE: "loc", FAC: "loc", DATE: "date", TIME: "date",
};
const NAMES: Record<string, string> = {
  PER: "personne", PERSON: "personne", ORG: "organisation", ORGANIZATION: "organisation", LOC: "lieu", GPE: "lieu", FAC: "lieu", DATE: "date",
  TIME: "heure", MONEY: "monnaie", MISC: "divers",
};

/** Entité surlignée, avec une couleur par type. */
export function Entity({ text, label }: { text: string; label: string }) {
  return <mark className={`ent ${KINDS[label] ?? "misc"}`}>{text}<small>{NAMES[label] ?? label}</small></mark>;
}
