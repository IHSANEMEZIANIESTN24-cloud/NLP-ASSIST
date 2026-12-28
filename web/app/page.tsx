"use client";

import Link from "next/link";
import { type DragEvent, useRef, useState } from "react";
import { Failure } from "@/components/ui";
import { REPO, STATIC, useCall } from "@/lib/api";
import { isArabic, setDocument, useDocument } from "@/lib/document";

type Extracted = {
  filename: string; page_count: number; text: string; truncated: boolean; scanned: boolean; language: string | null;
};
const LANGS: Record<string, string> = { fr: "français", en: "anglais", ar: "arabe" };
const SECTIONS = [
  ["/introduction", "Introduction", "Histoire du NLP, applications, niveaux du langage, défis et bibliothèques."],
  ["/pretraitement", "Prétraitement", "Tokens, mots vides, stemming, étiquettes grammaticales, entités, syntaxe."],
  ["/representation", "Représentation", "Sac de mots, TF-IDF, Word2Vec, GloVe, FastText, similarité cosinus."],
  ["/deep-learning", "Deep Learning", "CNN, RNN, LSTM, GRU, Bi-LSTM-CRF, génération de texte et Seq2Seq."],
] as const;

export default function Home() {
  const doc = useDocument();
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const [draft, setDraft] = useState("");
  const [notice, setNotice] = useState<string | null>(null);
  const { error, busy, run } = useUpload(setNotice);

  const drop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    if (e.dataTransfer.files[0]) run(e.dataTransfer.files[0]);
  };

  return (
    <main className="home">
      <section className="hero">
        <h1>Un document, <mark>toutes les étapes</mark> du NLP.</h1>
        <p className="authors">Projet de Machine Learning réalisé par <strong>Fatima Lahraoui</strong> et <strong>Ihsane Meziani</strong></p>
        {STATIC ? (
          <>
            <p>Les modèles que nous avons entraînés, leurs courbes et matrices de confusion, et le principe de chaque notion. L’import de documents fonctionne dans la <a href={REPO}>version à installer</a>.</p>
            <Link href="/resultats" className="button primary">Voir les résultats</Link>
          </>
        ) : (
        <>
        <p>Importez un PDF en français, en anglais ou en arabe, puis suivez-le du nettoyage du texte jusqu’aux réseaux de neurones.</p>
        <div className={over ? "drop over" : "drop"} onDragOver={(e) => { e.preventDefault(); setOver(true); }}
          onDragLeave={() => setOver(false)} onDrop={drop}>
          <input ref={input} type="file" accept="application/pdf" hidden
            onChange={(e) => { if (e.target.files?.[0]) run(e.target.files[0]); e.target.value = ""; }} />
          <button type="button" className="primary" disabled={busy} onClick={() => input.current?.click()}>
            {busy ? "Lecture du PDF…" : "Choisir un PDF"}
          </button>
          <span>ou déposez-le ici (50 Mo au maximum)</span>
        </div>
        <Failure text={error} />
        {notice && <p className="note" role="status">{notice}</p>}
        <details>
          <summary>Coller un texte à la place</summary>
          <textarea rows={5} value={draft} aria-label="Texte à coller" dir={isArabic(draft) ? "rtl" : "ltr"}
            onChange={(e) => setDraft(e.target.value)} />
          <button type="button" disabled={!draft.trim()}
            onClick={() => {
              setNotice(draft.length > 50000 ? "Texte long : seuls les 50 000 premiers caractères sont gardés." : null);
              setDocument({ name: "Texte collé", text: draft.slice(0, 50000), language: null, pages: 1 });
            }}>
            Utiliser ce texte
          </button>
        </details>
        </>
        )}
      </section>

      {!STATIC && <section className="sheet" aria-label="Document courant">
        {doc ? (
          <>
            <div className="sheet-head">
              <h2>{doc.name}</h2>
              <button type="button" className="link" onClick={() => { setDocument(null); setNotice(null); }}>Retirer</button>
            </div>
            <p className="meta">
              {doc.pages} page{doc.pages > 1 ? "s" : ""}, {doc.text.split(/\s+/).length.toLocaleString("fr-FR")} mots
              {doc.language && `, ${LANGS[doc.language]}`}
            </p>
            <div className="sheet-text" tabIndex={0} dir={isArabic(doc.text) ? "rtl" : "ltr"}>{doc.text}</div>
          </>
        ) : (
          <p className="sheet-empty">Le texte de votre document s’affichera ici. Sans document, chaque page propose un exemple.</p>
        )}
      </section>}

      <nav className="chapters" aria-label="Pages de l’atelier">
        {SECTIONS.map(([href, title, text]) => (
          <Link key={href} href={href}><h2>{title}</h2><p>{text}</p></Link>
        ))}
      </nav>
    </main>
  );
}

function useUpload(setNotice: (v: string | null) => void) {
  const { error, busy, run } = useCall<Extracted>();
  const upload = async (file: File) => {
    if (file.size > 50 * 1024 * 1024) {
      setNotice("Ce fichier dépasse 50 Mo.");
      return;
    }
    const body = new FormData();
    body.append("file", file);
    setNotice(null);
    const data = await run("extract", body);
    if (!data) return;
    if (data.scanned) {
      setNotice("Ce PDF ne contient que des images : aucun texte à extraire. Collez le texte à la main.");
      return;
    }
    if (data.truncated) {
      const limit = data.page_count > 100 ? "seules les 100 premières pages sont lues, et 50 000 caractères au maximum" : "seuls les 50 000 premiers caractères sont gardés";
      setNotice(`Document long : ${limit}.`);
    }
    setDocument({ name: data.filename, text: data.text, language: data.language, pages: data.page_count });
  };
  return { error, busy, run: upload };
}
