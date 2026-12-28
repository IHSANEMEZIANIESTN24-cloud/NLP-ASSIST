"use client";

import { useState } from "react";
import { Bars, Example, Failure, Lead, Matrix, Note, Range, Select, Table, TextForm } from "@/components/ui";
import { Method } from "@/components/method";
import { useCall } from "@/lib/api";

const CORPUS = ["Je mange une pomme rouge", "Je bois un jus de pomme", "Une pomme est un fruit", "La banane est un fruit jaune", "Je mange une banane"].join("\n");
const split = (t: string) => t.split(/\n+|(?<=[.!?؟])\s+/).map((s) => s.trim()).filter(Boolean).slice(0, 40);
const short = (docs: string[]) => docs.map((d, i) => `${i + 1}. ${d.length > 34 ? `${d.slice(0, 34)}…` : d}`);

export function Bow() {
  const [text, setText] = useState(CORPUS);
  const [n, setN] = useState<"1-1" | "2-2" | "3-3" | "1-2">("1-1");
  const { data, error, busy, run } = useCall<{ vocab: string[]; matrix: number[][] }>();
  const [docs, setDocs] = useState<string[]>([]);
  const go = () => {
    const d = split(text), [a, b] = n.split("-").map(Number);
    setDocs(d);
    run("bow", { docs: d, n_min: a, n_max: b });
  };
  return (
    <>
      <Lead>Chaque ligne du corpus devient un vecteur qui compte les mots. L’ordre des mots est perdu ; les N-grams en gardent une partie.</Lead>
      <Method id="bow" />
      <TextForm value={text} onChange={setText} busy={busy} action="Construire la matrice" label="Corpus, une phrase par ligne" rows={6} onRun={go}>
        <Select label="Unité" value={n} onChange={setN}
          options={[["1-1", "Mots (unigrammes)"], ["2-2", "Bigrammes"], ["3-3", "Trigrammes"], ["1-2", "Mots et bigrammes"]]} />
      </TextForm>
      <Failure text={error} />
      {data && <><p>{docs.length} documents, vocabulaire de {data.vocab.length} termes.</p>
        <Matrix corner="Document" columns={data.vocab} rows={short(docs)} data={data.matrix} /></>}
    </>
  );
}

type Tf = { word: string; raw: number; normalized: number; log: number };
type Tfidf = { tf: Tf[][]; vocab: string[]; idf: number[]; matrix: number[][]; sklearn: { vocab: string[]; matrix: number[][] } };

export function TfIdf() {
  const [text, setText] = useState(CORPUS);
  const [mode, setMode] = useState<"manual" | "sklearn">("manual");
  const [doc, setDoc] = useState("1");
  const [docs, setDocs] = useState<string[]>([]);
  const { data, error, busy, run } = useCall<Tfidf>();
  const go = (value: string) => { const d = split(value); setDocs(d); run("tfidf", { docs: d }); };
  const view = data && (mode === "manual" ? data : data.sklearn);
  const row = Math.min(Number(doc), docs.length - 1);
  const best = view && view.matrix[row]?.map((v, i) => ({ label: view.vocab[i], value: v })).filter((r) => r.value > 0).sort((a, b) => b.value - a.value).slice(0, 10);
  return (
    <>
      <Lead>Un mot compte beaucoup s’il est fréquent dans le document et rare dans les autres.</Lead>
      <Method id="tfidf" />
      <TextForm value={text} onChange={setText} busy={busy} action="Calculer le TF-IDF" label="Corpus, une phrase par ligne" rows={6}
        onRun={() => go(text)} />
      <p className="examples"><Example text="Le chat dort, le chat mange, le chien dort" busy={busy} onPick={(t) => { const c = `${t}\nLe chien mange`; setText(c); setDoc("0"); go(c); }}>Exemple de calcul du TF</Example></p>
      <Failure text={error} />
      {data && view && (
        <>
          <div className="options">
            <Select label="Calcul" value={mode} onChange={setMode} options={[["manual", "À la main"], ["sklearn", "TfidfVectorizer"]]} />
            <Select label="Document" value={String(row)} onChange={setDoc} options={short(docs).map((d, i) => [String(i), d] as const)} />
          </div>
          <h3>Mots les plus importants de ce document</h3>
          <Bars rows={best ?? []} format={score} />
          <h3>Les trois calculs de TF pour ce document</h3>
          <Table head={["Terme", "Brute", "Normalisée", "Logarithmique"]} rows={data.tf[row].map((t) => [t.word, t.raw, score(t.normalized), score(t.log)])} />
          <Note>Brute : le nombre d’apparitions. Normalisée : la part du mot dans le document. Logarithmique : une version qui réduit l’effet des mots très répétés.</Note>
          <h3>Matrice complète</h3>
          <Matrix corner="Document" columns={view.vocab} rows={mode === "manual" ? [...short(docs), "IDF"] : short(docs)}
            data={mode === "manual" ? [...view.matrix, data.idf] : view.matrix} digits={3} />
          <Note>TfidfVectorizer suit une variante du calcul à la main : ses valeurs sont donc différentes.</Note>
        </>
      )}
    </>
  );
}

type Step = {
  words: string[]; inputs: number[]; targets: number[]; w: number[][]; w_out: number[][]; one_hot: number[][]; embeddings: number[][];
  hidden: number[]; scores: number[]; probs: number[]; loss: number;
};
const list = (v: number[], digits = 3) => `[${v.map((x) => x.toLocaleString("fr-FR", { maximumFractionDigits: digits })).join(" ; ")}]`;

export function Word2VecStep() {
  const [mode, setMode] = useState<"cbow" | "skipgram">("cbow");
  const [center, setCenter] = useState<"0" | "1" | "2">("1");
  const { data, error, busy, run } = useCall<Step>();
  const [ran, setRan] = useState(mode);
  const names = (ids: number[]) => data ? ids.map((i) => `« ${data.words[i]} »`).join(" et ") : "";
  return (
    <>
      <Lead>Une prédiction de Word2Vec avec de petites matrices, pour la phrase « je mange pomme » et une fenêtre de 1.</Lead>
      <Method id="word2vec_step" />
      <form className="form" onSubmit={(e) => { e.preventDefault(); setRan(mode); run("word2vec-step", { mode, center: Number(center) }); }}>
        <div className="options">
          <Select label="Modèle" value={mode} onChange={setMode} options={[["cbow", "CBOW : contexte → mot central"], ["skipgram", "Skip-gram : mot central → contexte"]]} />
          <Select label="Mot central" value={center} onChange={setCenter} options={[["0", "je"], ["1", "mange"], ["2", "pomme"]]} />
        </div>
        <button className="primary" disabled={busy}>{busy ? "Calcul en cours…" : "Calculer"}</button>
      </form>
      <Failure text={error} />
      {data && (
        <>
          <div className="pair">
            <div><h3>Vecteurs des mots en entrée</h3><Matrix columns={["1", "2"]} rows={data.words} data={data.w} digits={1} /></div>
            <div><h3>Poids de sortie</h3><Matrix columns={data.words} rows={["1", "2"]} data={data.w_out} digits={1} /></div>
          </div>
          <ol className="steps">
            <li><b>Entrée</b><p>{data.inputs.map((i, k) => `${data.words[i]} : ${list(data.one_hot[k])}`).join("  |  ")}</p></li>
            <li><b>Vecteurs</b><p>{data.inputs.map((i, k) => `${data.words[i]} : ${list(data.embeddings[k])}`).join("  |  ")}</p></li>
            <li><b>Couche cachée</b><p>{list(data.hidden)}{ran === "cbow" && data.inputs.length > 1 ? ", la moyenne des vecteurs du contexte" : ""}</p></li>
            <li><b>Scores</b><p>{data.words.map((w, i) => `${w} : ${score(data.scores[i])}`).join("  |  ")}</p></li>
          </ol>
          <h3>Probabilités</h3>
          <Bars max={1} format={score} rows={data.words.map((w, i) => ({ label: w, value: data.probs[i], hint: data.targets.includes(i) ? "à prédire" : undefined }))} />
          <Note>À prédire : {names(data.targets)}. Erreur (perte) : {score(data.loss)}. Les probabilités sont presque égales, car le modèle n’a encore rien appris. L’entraînement corrige les poids pour réduire cette erreur.</Note>
        </>
      )}
    </>
  );
}

export function Cooccurrence() {
  const [text, setText] = useState("Un réseau neuronal artificiel est un système informatique");
  const [window, setWindow] = useState(2);
  const [word, setWord] = useState("1");
  const { data, error, busy, run } = useCall<{ vocab: string[]; matrix: number[][]; probabilities: number[][] }>();
  const row = data ? Math.min(Number(word), data.vocab.length - 1) : 0;
  return (
    <>
      <Lead>GloVe commence par compter les mots qui apparaissent près les uns des autres. Ici, avec une phrase courte.</Lead>
      <Method id="cooccurrence" />
      <TextForm value={text} onChange={setText} busy={busy} action="Compter" label="Corpus, une phrase par ligne" onRun={() => run("cooccurrence", { docs: split(text), window })}>
        <Range label="Fenêtre" value={window} min={1} max={5} onChange={setWindow} />
      </TextForm>
      <Failure text={error} />
      {data && (
        <>
          <h3>Matrice des co-occurrences</h3>
          <Matrix corner="Mot cible" columns={data.vocab} rows={data.vocab} data={data.matrix} />
          <h3>Probabilités des voisins</h3>
          <div className="options"><Select label="Mot cible" value={String(row)} onChange={setWord} options={data.vocab.map((w, i) => [String(i), w] as const)} /></div>
          <Bars max={1} format={score} rows={data.vocab.map((w, j) => ({ label: w, value: data.probabilities[row][j] })).filter((r) => r.value > 0)} />
          <Note>« {data.vocab[row]} » a {data.matrix[row].reduce((a, b) => a + b, 0)} voisins comptés en tout. GloVe apprend ensuite des vecteurs à partir de ces comptages. Dans l’onglet « Word2Vec, GloVe, FastText », l’entraînement pondère aussi chaque paire par sa distance.</Note>
        </>
      )}
    </>
  );
}

const ALGOS = [["skipgram", "Word2Vec Skip-gram"], ["cbow", "Word2Vec CBOW"], ["glove", "GloVe"], ["fasttext", "FastText"]] as const;
type Algo = (typeof ALGOS)[number][0];
type Embed = {
  vocab: string[]; points: [number, number][]; sentences: (number | null)[][];
  word: { text: string; in_vocab: boolean; vector: number[] | null } | null;
};

function WordMap({ words, points }: { words: string[]; points: [number, number][] }) {
  const [hover, setHover] = useState<number | null>(null);
  const W = 640, H = 380, P = 44;
  const shown = points.slice(0, 60);
  const xs = shown.map((p) => p[0]), ys = shown.map((p) => p[1]);
  const sx = (v: number) => P + ((v - Math.min(...xs)) / (Math.max(...xs) - Math.min(...xs) || 1)) * (W - 2 * P);
  const sy = (v: number) => H - P - ((v - Math.min(...ys)) / (Math.max(...ys) - Math.min(...ys) || 1)) * (H - 2 * P);
  return (
    <svg className="map" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Carte des mots en deux dimensions">
      <rect x="0.5" y="0.5" width={W - 1} height={H - 1} />
      {shown.map(([a, b], i) => (
        <g key={words[i]} onPointerEnter={() => setHover(i)} onPointerLeave={() => setHover(null)} data-on={hover === i}>
          <circle className="hit" cx={sx(a)} cy={sy(b)} r="14" />
          <circle cx={sx(a)} cy={sy(b)} r="4.5" />
          {(shown.length <= 25 || hover === i) && <text x={sx(a) + 8} y={sy(b) - 7}>{words[i]}</text>}
        </g>
      ))}
    </svg>
  );
}

export function Embeddings() {
  const [text, setText] = useState(CORPUS);
  const [algo, setAlgo] = useState<Algo>("skipgram");
  const [dim, setDim] = useState(10);
  const [window, setWindow] = useState(2);
  const [epochs, setEpochs] = useState(50);
  const [word, setWord] = useState("pommes");
  const [docs, setDocs] = useState<string[]>([]);
  const { data, error, busy, run } = useCall<Embed>();
  return (
    <>
      <Lead>Entraînez un petit modèle sur votre corpus. Chaque mot devient un vecteur dense appris à partir de ses voisins.</Lead>
      <Method id={algo} title={`Principe : ${ALGOS.find(([k]) => k === algo)?.[1]}`} />
      <TextForm value={text} onChange={setText} busy={busy} action="Entraîner" label="Corpus, une phrase par ligne" rows={6}
        onRun={() => { const d = split(text); setDocs(d); run("embeddings", { docs: d, algo, dim, window, epochs, word }); }}>
        <Select label="Algorithme" value={algo} onChange={setAlgo} options={ALGOS} />
        <Range label="Dimension" value={dim} min={2} max={50} onChange={setDim} />
        <Range label="Fenêtre" value={window} min={1} max={5} onChange={setWindow} />
        <Range label="Époques" value={epochs} min={10} max={200} step={10} onChange={setEpochs} />
        <label className="field"><span>Mot à regarder</span><input value={word} onChange={(e) => setWord(e.target.value)} /></label>
      </TextForm>
      <Failure text={error} />
      {data && (
        <>
          {data.word && (
            <>
              <h3>Vecteur de « {data.word.text} »</h3>
              {data.word.vector ? <p className="vector">[{data.word.vector.join(", ")}]</p> : <Note>Mot inconnu : ce modèle n’a aucun vecteur pour lui. Essayez avec FastText.</Note>}
              {!data.word.in_vocab && data.word.vector && <Note>Ce mot n’est pas dans le corpus. FastText a construit son vecteur avec ses morceaux de mots.</Note>}
            </>
          )}
          <h3>Carte des mots</h3>
          <WordMap words={data.vocab} points={data.points} />
          <h3>Similarité cosinus entre les phrases</h3>
          <Matrix columns={docs.map((_, i) => String(i + 1))} rows={short(docs)} data={data.sentences} digits={2} />
          <Note>La carte projette les vecteurs sur deux axes (ACP). Avec si peu de phrases, les distances n’ont pas de vrai sens : c’est le mécanisme qui compte.</Note>
        </>
      )}
    </>
  );
}

const score = (v: number) => v.toLocaleString("fr-FR", { minimumFractionDigits: 3, maximumFractionDigits: 3 });
type Neighbors = Record<string, { known: boolean; words: { word: string; score: number }[] }>;

export function Neighbours() {
  const [word, setWord] = useState("acteur");
  const { data, error, busy, run } = useCall<Neighbors>();
  return (
    <>
      <Lead>Ici, les vecteurs sont appris sur 160 000 critiques de films en français. Les voisins ont enfin du sens.</Lead>
      <Method id="neighbours" />
      <TextForm value={word} onChange={setWord} busy={busy} action="Trouver les voisins" label="Mot français" single
        onRun={() => run(`neighbors?word=${encodeURIComponent(word)}`)} />
      <p><Example text="génialissimement" busy={busy} onPick={(w) => { setWord(w); run(`neighbors?word=${encodeURIComponent(w)}`); }}>Essayer un mot rare : seul FastText sait répondre</Example></p>
      <Failure text={error} />
      {data && (
        <div className="pair">
          {ALGOS.map(([key, name]) => (
            <div key={key}>
              <h3>{name}</h3>
              {data[key].words.length ? <Bars max={1} rows={data[key].words.map((w) => ({ label: w.word, value: w.score }))} format={score} /> : <Note>Mot inconnu de ce modèle.</Note>}
            </div>
          ))}
        </div>
      )}
    </>
  );
}

export function Similarity() {
  const [a, setA] = useState("Un film magnifique avec un excellent acteur");
  const [b, setB] = useState("Une œuvre superbe et une très bonne comédienne");
  const { data, error, busy, run } = useCall<Record<string, number | null>>();
  return (
    <>
      <Lead>Une phrase est la moyenne des vecteurs de ses mots. Le cosinus compare ensuite les deux directions.</Lead>
      <Method id="similarity" />
      <TextForm value={a} onChange={setA} busy={busy} action="Comparer" label="Premier mot ou première phrase" single onRun={() => run("similarity", { a, b })}>
        <label className="field wide"><span>Deuxième mot ou deuxième phrase</span><input value={b} onChange={(e) => setB(e.target.value)} /></label>
      </TextForm>
      <Failure text={error} />
      {data && (
        <>
          <Table head={["Modèle", "Similarité cosinus"]} rows={ALGOS.map(([k, n]) => [n, data[k] === null ? "mots inconnus" : data[k]!.toLocaleString("fr-FR", { minimumFractionDigits: 3 })])} />
          <Note>La moyenne donne des scores élevés dès que les phrases partagent des mots courants. Comparez toujours avec une phrase sans rapport.</Note>
        </>
      )}
    </>
  );
}
