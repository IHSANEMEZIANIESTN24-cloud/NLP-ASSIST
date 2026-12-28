"use client";

import { useState } from "react";
import { Bars, Entity, Example, Failure, Lead, Note, Range, Table, TextForm } from "@/components/ui";
import { Method } from "@/components/method";
import { useCall } from "@/lib/api";
import { isArabic } from "@/lib/document";

const percent = (v: number) => v.toLocaleString("fr-FR", { style: "percent", maximumFractionDigits: 1 });
export const MODEL_NAMES: Record<string, string> = {
  cnn: "CNN", rnn: "RNN simple", lstm: "LSTM", gru: "GRU", lstm_sans_masque: "LSTM sans masque",
  bilstm: "Bi-LSTM", bilstm_crf: "Bi-LSTM-CRF",
};

type SentimentResult = { language: string; tokens: number; unknown: string[]; models: Record<string, number> };

export function Sentiment() {
  const [text, setText] = useState("Un film magnifique, porté par des acteurs excellents. J’ai adoré du début à la fin !");
  const { data, error, busy, run } = useCall<SentimentResult>();
  const pick = (example: string) => { setText(example); run("sentiment", { text: example }); };
  return (
    <>
      <Lead>Quatre architectures lisent la même critique. Au-dessus de 50 %, l’avis est classé positif.</Lead>
      <Method id="sentiment" />
      <TextForm value={text} onChange={setText} busy={busy} action="Analyser l’avis" label="Critique de film" onRun={() => run("sentiment", { text })} />
      <p className="examples">
        <Example text="Ce plat de clichés est interminable. Quel ennui, je suis sorti avant la fin." busy={busy} onPick={pick}>Avis négatif</Example>
        <Example text="Le film que mon frère m’avait conseillé la semaine dernière était décevant." busy={busy} onPick={pick}>Avis nuancé</Example>
        <Example text="This movie is not good at all, the plot is boring and the acting is terrible." busy={busy} onPick={pick}>En anglais</Example>
      </p>
      <Failure text={error} />
      {data && (
        <>
          <ul className="verdicts">
            {Object.entries(data.models).map(([k, p]) => (
              <li key={k}><b>{MODEL_NAMES[k]}</b><span className="gauge"><i style={{ left: `${p * 100}%` }} /></span>
                <span>{p > 0.5 ? "positif" : "négatif"} <small>{percent(p)}</small></span></li>
            ))}
          </ul>
          <Note>Entraînés sur {data.language === "fr" ? "Allociné, en français" : "IMDB, en anglais"}. Ces modèles ne connaissent que des critiques de films.
            {data.unknown.length > 0 && ` Mots inconnus : ${data.unknown.join(", ")}.`}</Note>
        </>
      )}
    </>
  );
}

type NerResult = { sentences: { tokens: string[]; bilstm: string[]; bilstm_crf: string[]; entities: { text: string; label: string }[] }[] };
const kind = (t: string) => (t === "O" ? "" : ` ${t.slice(2).toLowerCase()}`);

export function Ner() {
  const [text, setText] = useState("Emmanuel Macron est né à Amiens. Le Maroc a gagné contre la France. La Banque du Canada se trouve à Ottawa.");
  const { data, error, busy, run } = useCall<NerResult>();
  const pick = (example: string) => { setText(example); run("ner", { text: example }); };
  const all = data?.sentences.flatMap((s) => s.entities) ?? [];
  return (
    <>
      <Lead>Le Bi-LSTM lit la phrase dans les deux sens. Le CRF choisit ensuite une suite d’étiquettes BIO cohérente.</Lead>
      <Method id="ner" />
      <TextForm value={text} onChange={setText} busy={busy} action="Étiqueter" max={800} onRun={() => run("ner", { text })} />
      <p className="examples"><Example text="ولد نجيب محفوظ في القاهرة. تقع الرباط في المغرب." busy={busy} onPick={pick}>Exemple en arabe</Example></p>
      <Failure text={error} />
      {data && (
        <>
          <p className="marked" dir={isArabic(all.map((e) => e.text).join("")) ? "rtl" : "ltr"}>
            {all.length ? all.map((e, i) => <span key={i}><Entity text={e.text} label={e.label} />{" "}</span>) : "Aucune entité trouvée."}
          </p>
          {data.sentences.map((s, i) => (
            <div className="scroll" key={i}>
              <table className="bio" dir={isArabic(s.tokens.join("")) ? "rtl" : "ltr"}>
                <tbody>
                  <tr><th scope="row">Mot</th>{s.tokens.map((t, j) => <td key={j}>{t}</td>)}</tr>
                  <tr><th scope="row">Bi-LSTM</th>{s.bilstm.map((t, j) => <td key={j} className={t !== s.bilstm_crf[j] ? `tagcell${kind(t)} differs` : `tagcell${kind(t)}`}>{t}</td>)}</tr>
                  <tr><th scope="row">Avec CRF</th>{s.bilstm_crf.map((t, j) => <td key={j} className={`tagcell${kind(t)}`}>{t}</td>)}</tr>
                </tbody>
              </table>
            </div>
          ))}
          <Note>B : début d’entité, I : suite, O : hors entité. Les étiquettes soulignées sont celles où les deux modèles ne sont pas d’accord.</Note>
        </>
      )}
    </>
  );
}

type Generated = { seed: string; text: string; next_words: { word: string; p: number }[]; unknown: string[] };

export function Generation() {
  const [seed, setSeed] = useState("Le capitaine Nemo");
  const [temperature, setTemperature] = useState(0.8);
  const [count, setCount] = useState(40);
  const { data, error, busy, run } = useCall<Generated>();
  return (
    <>
      <Lead>Un LSTM a appris à prédire le mot suivant dans trois romans de Jules Verne. Le mot tiré au sort redevient l’entrée.</Lead>
      <Method id="generation" />
      <TextForm value={seed} onChange={setSeed} busy={busy} action="Continuer le texte" label="Début du texte" single
        onRun={() => run("generate", { seed, temperature, count })}>
        <Range label="Température" value={temperature} min={0.2} max={1.5} step={0.1} onChange={setTemperature} />
        <Range label="Nombre de mots" value={count} min={5} max={120} step={5} onChange={setCount} />
      </TextForm>
      <Failure text={error} />
      {data && (
        <>
          <p className="prose"><b>{data.seed}</b> {data.text}</p>
          <h3>Mots les plus probables juste après votre début</h3>
          <Bars rows={data.next_words.map((w) => ({ label: w.word, value: w.p }))} format={percent} />
          <Note>Température basse : texte prudent et répétitif. Température haute : texte plus varié, mais moins cohérent.
            {data.unknown.length > 0 && ` Mots inconnus du modèle : ${data.unknown.join(", ")}.`}</Note>
        </>
      )}
    </>
  );
}

type Translated = { sentences: { en: string; fr: string; unknown: string[]; too_long: boolean }[] };

export function Translation() {
  const [text, setText] = useState("I am your father. She is reading a book. Where is the train station?");
  const { data, error, busy, run } = useCall<Translated>();
  const pick = (example: string) => { setText(example); run("translate", { text: example, lang: "en" }); };
  return (
    <>
      <Lead>L’encodeur résume la phrase anglaise dans un seul vecteur, le contexte. Le décodeur écrit le français à partir de ce vecteur.</Lead>
      <Method id="seq2seq" />
      <TextForm value={text} onChange={setText} busy={busy} action="Traduire" label="Phrases courtes en anglais" max={300}
        onRun={() => run("translate", { text, lang: "en" })} />
      <p className="examples"><Example text="The old man who lives near the small house at the end of the street bought a new car yesterday." busy={busy} onPick={pick}>Phrase longue : voir la limite du modèle</Example></p>
      <Failure text={error} />
      {data && (
        <>
          <Table head={["Anglais", "Traduction du modèle"]} rows={data.sentences.map((s) => [s.en, <b key="fr">{s.fr}</b>])} />
          {data.sentences.some((s) => s.too_long) && <Note>Phrase de plus de 10 mots : tout doit tenir dans un seul vecteur, donc des détails se perdent. L’attention règle ce problème.</Note>}
          {data.sentences.some((s) => s.unknown.length) && <Note>Mots inconnus : {data.sentences.flatMap((s) => s.unknown).join(", ")}.</Note>}
        </>
      )}
    </>
  );
}
