"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { REPO, STATIC } from "@/lib/api";
import { useDocument } from "@/lib/document";

const PAGES = [
  ["/", "Document"], ["/introduction", "Introduction"], ["/pretraitement", "Prétraitement"], ["/representation", "Représentation"],
  ["/deep-learning", "Deep Learning"], ["/bonus", "Bonus"], ["/resultats", "Résultats"],
] as const;

export function Nav() {
  const path = usePathname().replace(/(.)\/$/, "$1");
  const doc = useDocument();
  return (
    <>
    <header className="top">
      <Link href="/" className="brand">Atelier <mark>TLN</mark></Link>
      <nav aria-label="Pages">
        {PAGES.map(([href, label]) => (
          <Link key={href} href={href} aria-current={path === href ? "page" : undefined}>{label}</Link>
        ))}
      </nav>
      {!STATIC && <span className="doc-chip" title={doc?.name}>{doc ? doc.name : "Aucun document"}</span>}
    </header>
    {STATIC && (
      <p className="online">
        Version en ligne : résultats, courbes et explications. Les outils interactifs demandent le serveur Python du projet, à lancer
        sur un ordinateur : <a href={REPO}>code et installation</a>.
      </p>
    )}
    </>
  );
}
