"use client";

import { useSyncExternalStore } from "react";

export type Doc = { name: string; text: string; language: string | null; pages: number };

const KEY = "document";
const listeners = new Set<() => void>();
let cache: Doc | null | undefined;

function read(): Doc | null {
  if (cache === undefined) {
    try {
      cache = JSON.parse(sessionStorage.getItem(KEY) ?? "null") as Doc | null;
    } catch {
      cache = null;
    }
  }
  return cache;
}

export function setDocument(doc: Doc | null) {
  cache = doc;
  try {
    if (doc) sessionStorage.setItem(KEY, JSON.stringify(doc));
    else sessionStorage.removeItem(KEY);
  } catch {
    // stockage indisponible : le document reste en mémoire
  }
  listeners.forEach((l) => l());
}

/** Document courant, partagé par toutes les pages. */
export function useDocument(): Doc | null {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    read,
    () => null,
  );
}

/** Début du document, coupé à la fin d'une phrase. */
export function excerpt(text: string, max: number): string {
  const flat = text.replace(/\s+/g, " ").trim();
  if (flat.length <= max) return flat;
  const cut = flat.slice(0, max);
  const end = Math.max(cut.lastIndexOf(". "), cut.lastIndexOf("؟ "), cut.lastIndexOf("! "));
  return end > max / 3 ? cut.slice(0, end + 1) : cut.slice(0, cut.lastIndexOf(" "));
}

export function isArabic(text: string): boolean {
  return (text.match(/[\u0600-\u06FF]/g)?.length ?? 0) > text.length / 4;
}
