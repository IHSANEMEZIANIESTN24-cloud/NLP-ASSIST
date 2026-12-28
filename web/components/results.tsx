"use client";

import { type ReactNode, useEffect, useState } from "react";
import { MODEL_NAMES } from "@/components/deep-learning";
import { Confusion, LineChart } from "@/components/charts";
import { Method } from "@/components/method";
import { Bars, Chapter, Failure, Note, type Notion, Table } from "@/components/ui";
import { call } from "@/lib/api";

type Pair = [string, string];
type Common = { dataset: string; preparation: Pair[]; settings: Pair[] };
type Curve = Record<string, number>[];
type Binary = { accuracy: number; precision: number; recall: number; f1: number; confusion: number[][] };
type Run = { seconds: number; parameters: number; best_epoch: number; curve: Curve };
type Prf = { precision: number; recall: number; f1: number };
type Tags = Record<"all" | "fr" | "en" | "ar" | "PER" | "ORG" | "LOC", Prf> & { invalid_sentences: number; token_accuracy: number; confusion: number[][] };
type Sentiment = Common & { models: Record<string, Run & Record<"train" | "val" | "test", Binary>> };
type Ner = Common & { tags: string[]; models: Record<string, Run & Tags & { train: Tags; val: Tags }> };
type Spam = Common & { selected: string; models: Record<string, Binary & { kfold_f1_mean: number; kfold_f1_std: number; train: Binary; curve: Curve }> };
type Translation = Common & {
  test_by_length: { words: string; sentences: number; bleu: number }[]; examples: { en: string; model: string; reference: string }[];
  models: { seq2seq: Run & Record<"train" | "val" | "test", { bleu: number; loss: number; word_accuracy: number; sentences: number }> };
};
type Generation = Common & {
  models: { lstm_generation: Run & Record<"train" | "val" | "test", { perplexity: number; top1: number; top5: number; words: number }> };
};
type Vectors = Common & { seconds: Record<string, number>; vocabulary: Record<string, number>; glove_loss: number[]; neighbors: Record<string, Record<string, string[]>> };
type Comment = { use: string; reading: string[] };
type Status = {
  models: Record<string, boolean>;
  results: {
    sentiment_en?: Sentiment; sentiment_fr?: Sentiment; ner?: Ner; spam?: Spam; seq2seq?: Translation;
    generation?: Generation; vectors?: Vectors; commentaires?: Record<string, Comment>;
  };
};

const pc = (v: number) => v.toLocaleString("fr-FR", { style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1 });
const tick = (v: number) => v.toLocaleString("fr-FR", { style: "percent", maximumFractionDigits: 1 });
const n = (v: number) => v.toLocaleString("fr-FR");
const two = (v: number) => v.toLocaleString("fr-FR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const points = (a: number, b: number) =>
  `${((a - b) * 100).toLocaleString("fr-FR", { minimumFractionDigits: 1, maximumFractionDigits: 1, signDisplay: "exceptZero" })}\u00a0pts`;
const PARTS = [["train", "Train"], ["val", "Validation"], ["test", "Test"]] as const;
const VECTOR_NAMES: Record<string, string> = { cbow: "Word2Vec CBOW", skipgram: "Word2Vec Skip-gram", fasttext: "FastText", glove: "GloVe" };

const Legend = ({ kept = true }: { kept?: boolean }) => (
  <p className="legend">
    <span className="train"><i />train</span><span className="val"><i />validation</span>
    {kept && <span><i className="dash" />époque gardée</span>}
  </p>
);

/** Une mesure au fil des époques, sur le train et sur la validation. */
function EpochChart({ title, run, name, format }: { title: string; run: Run; name: string; format: (v: number) => string }) {
  return (
    <LineChart title={title} x={run.curve.map((p) => p.epoch)} xLabel="Époque" kept={run.best_epoch} format={format} series={[
      { name: "train", tone: "train", values: run.curve.map((p) => p[`train_${name}`]) },
      { name: "validation", tone: "val", values: run.curve.map((p) => p[`val_${name}`]) },
    ]} />
  );
}

function CurveTable({ curve, columns }: { curve: Curve; columns: [string, string, (v: number) => string][] }) {
  return (
    <details>
      <summary>Voir les valeurs des courbes</summary>
      <Table head={columns.map((c) => c[1])} rows={curve.map((p) => columns.map(([key, , format]) => format(p[key])))} />
    </details>
  );
}
const lossColumns = (name: string, label: string, format: (v: number) => string): [string, string, (v: number) => string][] => [
  ["epoch", "Époque", n], ["train_loss", "Perte train", two], ["val_loss", "Perte validation", two],
  [`train_${name}`, `${label} train`, format], [`val_${name}`, `${label} validation`, format],
];

/** Plan commun à tous les cas d'usage : données, modèle, scores, courbes, matrices, lecture. */
function UseCase({ data, comment, changes = [], children }: { data: Common; comment?: Comment; changes?: Pair[]; children: ReactNode }) {
  return (
    <>
      {comment && <p className="lead">{comment.use}</p>}
      <h3>Données et modifications : {data.dataset}</h3>
      <ul className="steps prep">{data.preparation.map(([k, v]) => <li key={k}><b>{k}</b><span>{v}</span></li>)}</ul>
      <h3>Réglages</h3>
      <Table head={["Réglage", "Valeur"]} rows={[...changes, ...data.settings]} />
      {children}
      {comment && <><h3>Ce que l’on observe</h3><ul className="reading">{comment.reading.map((t) => <li key={t}>{t}</li>)}</ul></>}
    </>
  );
}

function SentimentView({ data, comment }: { data: Sentiment; comment?: Comment }) {
  const models = Object.entries(data.models);
  return (
    <UseCase data={data} comment={comment}>
      <h3>Scores sur le train et sur le test</h3>
      <Table head={["Modèle", "Exactitude train", "Exactitude test", "Écart", "Précision test", "Rappel test", "F1 train", "F1 test", "Paramètres", "Durée"]}
        rows={models.map(([k, m]) => [MODEL_NAMES[k], pc(m.train.accuracy), pc(m.test.accuracy), points(m.train.accuracy, m.test.accuracy),
          pc(m.test.precision), pc(m.test.recall), pc(m.train.f1), pc(m.test.f1), n(m.parameters), `${n(m.seconds)}\u00a0s`])} />
      <h3>Exactitude sur le test</h3>
      <Bars max={1} format={pc} rows={models.map(([k, m]) => ({ label: MODEL_NAMES[k], value: m.test.accuracy }))} />
      <h3>Courbes et matrices de confusion par modèle</h3>
      {models.map(([k, m]) => (
        <div className="model" key={k}>
          <h4>{MODEL_NAMES[k]}</h4>
          <Legend />
          <div className="graphs">
            <EpochChart title="Perte" run={m} name="loss" format={two} />
            <EpochChart title="Exactitude" run={m} name="accuracy" format={tick} />
            <Confusion title="Matrice de confusion, train" labels={["négatif", "positif"]} data={m.train.confusion} />
            <Confusion title="Matrice de confusion, test" labels={["négatif", "positif"]} data={m.test.confusion} />
          </div>
          <CurveTable curve={m.curve} columns={lossColumns("accuracy", "Exactitude", pc)} />
        </div>
      ))}
      <Note>Les courbes du train sont mesurées sans dropout, sur une partie fixe du train de la taille de la validation. Les scores du tableau portent sur le train entier.</Note>
    </UseCase>
  );
}

function NerView({ data, comment }: { data: Ner; comment?: Comment }) {
  const models = Object.entries(data.models);
  return (
    <UseCase data={data} comment={comment}>
      <h3>Scores sur le train et sur le test</h3>
      <Note>Une entité compte seulement si ses limites et son type sont exacts.</Note>
      <Table head={["Modèle", "F1 train", "F1 test", "Écart", "Précision test", "Rappel test", "Étiquettes justes (test)", "Phrases avec une suite BIO impossible (test)", "Durée"]}
        rows={models.map(([k, m]) => [MODEL_NAMES[k], pc(m.train.all.f1), pc(m.all.f1), points(m.train.all.f1, m.all.f1), pc(m.all.precision),
          pc(m.all.recall), pc(m.token_accuracy), n(m.invalid_sentences), `${n(m.seconds)}\u00a0s`])} />
      <h3>F1 sur le test, par langue et par type</h3>
      <Table head={["Modèle", "Français", "Anglais", "Arabe", "Personnes", "Organisations", "Lieux"]}
        rows={models.map(([k, m]) => [MODEL_NAMES[k], ...(["fr", "en", "ar", "PER", "ORG", "LOC"] as const).map((c) => pc(m[c].f1))])} />
      <h3>Courbes et matrices de confusion par modèle</h3>
      <Note>Matrices mot par mot : chaque ligne montre où vont les mots d’une étiquette réelle. Le pourcentage est la part de la ligne.</Note>
      {models.map(([k, m]) => (
        <div className="model" key={k}>
          <h4>{MODEL_NAMES[k]}</h4>
          <Legend />
          <div className="graphs">
            <EpochChart title={k === "bilstm_crf" ? "Perte par phrase" : "Perte par mot"} run={m} name="loss" format={two} />
            <EpochChart title="F1 par entité" run={m} name="f1" format={tick} />
          </div>
          <div className="graphs wide">
            <Confusion title="Matrice de confusion, train" labels={data.tags} data={m.train.confusion} />
            <Confusion title="Matrice de confusion, test" labels={data.tags} data={m.confusion} />
          </div>
          <CurveTable curve={m.curve} columns={lossColumns("f1", "F1", pc)} />
        </div>
      ))}
      <Note>Les pertes des deux modèles ne se comparent pas : l’une est calculée par mot, l’autre par phrase entière. Les courbes du train portent sur 10 000 phrases tirées au hasard.</Note>
    </UseCase>
  );
}

function SpamView({ data, comment }: { data: Spam; comment?: Comment }) {
  const models = Object.entries(data.models);
  return (
    <UseCase data={data} comment={comment} changes={[["Modèle retenu", data.selected]]}>
      <h3>Scores sur le train et sur le test</h3>
      <Table head={["Modèle", "F1 K-Fold (k = 5)", "F1 train", "F1 test", "Écart", "Précision test", "Rappel test", "Exactitude test"]}
        rows={models.map(([k, m]) => [k, `${pc(m.kfold_f1_mean)} ± ${pc(m.kfold_f1_std)}`, pc(m.train.f1), pc(m.f1), points(m.train.f1, m.f1),
          pc(m.precision), pc(m.recall), pc(m.accuracy)])} />
      <h3>Courbes et matrices de confusion par modèle</h3>
      <Note>Ces modèles n’ont pas d’époques. La courbe montre donc le F1 selon le nombre de messages d’entraînement, en moyenne sur les 5 folds.</Note>
      {models.map(([k, m]) => (
        <div className="model" key={k}>
          <h4>{k}</h4>
          <Legend kept={false} />
          <LineChart title="F1 selon la taille du train" x={m.curve.map((p) => p.messages)} xLabel="Messages" format={tick} series={[
            { name: "train", tone: "train", values: m.curve.map((p) => p.train_f1) },
            { name: "validation", tone: "val", values: m.curve.map((p) => p.val_f1) },
          ]} />
          <div className="graphs">
            <Confusion title="Matrice de confusion, train" labels={["normal", "spam"]} data={m.train.confusion} />
            <Confusion title="Matrice de confusion, test" labels={["normal", "spam"]} data={m.confusion} />
          </div>
          <CurveTable curve={m.curve} columns={[["messages", "Messages", n], ["train_f1", "F1 train", pc], ["val_f1", "F1 validation", pc]]} />
        </div>
      ))}
    </UseCase>
  );
}

function TranslationView({ data, comment }: { data: Translation; comment?: Comment }) {
  const m = data.models.seq2seq;
  return (
    <UseCase data={data} comment={comment}>
      <h3>Scores sur le train et sur le test</h3>
      <Table head={["Partie", "Phrases anglaises", "BLEU", "Perte", "Mots justes"]}
        rows={PARTS.map(([k, label]) => [k === "train" ? "Train (partie)" : label, n(m[k].sentences), two(m[k].bleu), two(m[k].loss), pc(m[k].word_accuracy)])} />
      <Note>Le train est mesuré sur une partie de la taille de la validation. « Mots justes » : le décodeur reçoit la bonne traduction jusqu’au mot précédent.</Note>
      <h3>Courbes</h3>
      <Legend />
      <div className="graphs">
        <EpochChart title="Perte" run={m} name="loss" format={two} />
        <EpochChart title="BLEU" run={m} name="bleu" format={n} />
      </div>
      <CurveTable curve={m.curve} columns={lossColumns("bleu", "BLEU", two)} />
      <h3>BLEU sur le test selon la longueur de la phrase</h3>
      <Bars format={two} rows={data.test_by_length.map((r) => ({ label: `${r.words} mots`, value: r.bleu, hint: `${n(r.sentences)} phrases` }))} />
      <Note>Pas de matrice de confusion ici : le modèle produit une phrase entière, et plusieurs traductions sont correctes. Le BLEU compare la phrase produite à toutes les références.</Note>
      <h3>Exemples du test</h3>
      <Table head={["Anglais", "Modèle", "Référence"]} rows={data.examples.map((e) => [e.en, e.model, e.reference])} />
    </UseCase>
  );
}

function GenerationView({ data, comment }: { data: Generation; comment?: Comment }) {
  const m = data.models.lstm_generation;
  return (
    <UseCase data={data} comment={comment}>
      <h3>Scores sur le train et sur le test</h3>
      <Table head={["Partie", "Mots", "Perplexité", "Mot suivant trouvé", "Trouvé parmi les 5 premiers"]}
        rows={PARTS.map(([k, label]) => [label, n(m[k].words), two(m[k].perplexity), pc(m[k].top1), pc(m[k].top5)])} />
      <Note>Une perplexité de 80 veut dire que le modèle hésite comme s’il choisissait entre 80 mots également probables. Plus elle est basse, mieux c’est.</Note>
      <h3>Courbes</h3>
      <Legend />
      <div className="graphs">
        <EpochChart title="Perte" run={m} name="loss" format={two} />
        <EpochChart title="Perplexité" run={m} name="perplexity" format={n} />
      </div>
      <CurveTable curve={m.curve} columns={lossColumns("perplexity", "Perplexité", two)} />
      <Note>Pas de matrice de confusion ici : chaque mot du vocabulaire serait une classe, soit plus de 10 000 lignes et colonnes. Le taux de mots trouvés la remplace.</Note>
    </UseCase>
  );
}

function VectorsView({ data, comment }: { data: Vectors; comment?: Comment }) {
  const algos = Object.keys(data.seconds);
  return (
    <UseCase data={data} comment={comment}>
      <h3>Modèles entraînés</h3>
      <Table head={["Modèle", "Mots gardés", "Durée"]} rows={algos.map((k) => [VECTOR_NAMES[k], n(data.vocabulary[k]), `${n(data.seconds[k])}\u00a0s`])} />
      <h3>Courbe</h3>
      <LineChart title="GloVe, perte moyenne sur le train" x={data.glove_loss.map((_, i) => i + 1)} xLabel="Époque" format={(v) => v.toLocaleString("fr-FR")}
        series={[{ name: "train", tone: "train", values: data.glove_loss }]} />
      <Note>Pas de test ni de matrice de confusion : ces modèles apprennent sans étiquettes, il n’y a donc pas de bonne réponse à comparer. Nous n’avons pas enregistré la perte de Word2Vec et de FastText. On juge les vecteurs par les mots voisins.</Note>
      <h3>Mots les plus proches</h3>
      <Table head={["Mot", ...algos.map((k) => VECTOR_NAMES[k])]}
        rows={Object.entries(data.neighbors).map(([word, by]) => [<b key={word}>{word}</b>, ...algos.map((k) => by[k].join(", "))])} />
    </UseCase>
  );
}

function Overview({ r }: { r: Status["results"] }) {
  const rows: ReactNode[][] = [];
  for (const [task, s] of [["Sentiment français", r.sentiment_fr], ["Sentiment anglais", r.sentiment_en]] as const) {
    if (s) for (const [k, m] of Object.entries(s.models)) rows.push([task, MODEL_NAMES[k], s.dataset, "Exactitude", pc(m.train.accuracy), pc(m.test.accuracy)]);
  }
  if (r.ner) for (const [k, m] of Object.entries(r.ner.models)) rows.push(["Entités nommées", MODEL_NAMES[k], r.ner.dataset, "F1 par entité", pc(m.train.all.f1), pc(m.all.f1)]);
  if (r.spam) for (const [k, m] of Object.entries(r.spam.models)) rows.push(["Spam", k, r.spam.dataset, "F1", pc(m.train.f1), pc(m.f1)]);
  if (r.seq2seq) rows.push(["Traduction", "Seq2Seq LSTM", "Tatoeba", "BLEU", two(r.seq2seq.models.seq2seq.train.bleu), two(r.seq2seq.models.seq2seq.test.bleu)]);
  if (r.generation) {
    const m = r.generation.models.lstm_generation;
    rows.push(["Génération", "LSTM", "3 romans de Jules Verne", "Perplexité (à minimiser)", two(m.train.perplexity), two(m.test.perplexity)]);
  }
  if (r.vectors) for (const k of Object.keys(r.vectors.seconds)) rows.push(["Vecteurs de mots", VECTOR_NAMES[k], "Allociné", "Sans étiquettes", "–", "–"]);
  return (
    <>
      <p className="lead">Tous ces modèles ont été entraînés par nous. Le modèle gardé est celui de la meilleure époque en validation. Le test sert une seule fois, à la fin.</p>
      <Table head={["Cas d’usage", "Modèle", "Données", "Mesure", "Train", "Test"]} rows={rows} />
      <Method id="metrics" title="Comment lire les mesures" />
      <Note>Chaque cas d’usage a sa page dans la liste : données et modifications, réglages, courbes, matrices de confusion.</Note>
    </>
  );
}

export function Results() {
  const [data, setData] = useState<Status | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    call<Status>("status").then(setData, (e: Error) => setError(e.message));
  }, []);
  if (!data) {
    return (
      <main>
        <h1>Résultats</h1>
        <Failure text={error} />
        {!error && <p className="note">Chargement des résultats…</p>}
      </main>
    );
  }
  const r = data.results, c = r.commentaires ?? {};
  const missing = Object.entries(data.models).filter(([, v]) => !v).map(([k]) => k);
  const pages: (Notion | false | undefined)[] = [
    { id: "ensemble", title: "Vue d’ensemble", view: <>{missing.length > 0 && <Note>Modèles non entraînés sur cette machine : {missing.join(", ")}.</Note>}<Overview r={r} /></> },
    r.sentiment_fr && { id: "sentiment_fr", title: "Sentiment français", view: <SentimentView data={r.sentiment_fr} comment={c.sentiment_fr} /> },
    r.sentiment_en && { id: "sentiment_en", title: "Sentiment anglais", view: <SentimentView data={r.sentiment_en} comment={c.sentiment_en} /> },
    r.ner && { id: "ner", title: "Entités nommées", view: <NerView data={r.ner} comment={c.ner} /> },
    r.spam && { id: "spam", title: "Spam", view: <SpamView data={r.spam} comment={c.spam} /> },
    r.seq2seq && { id: "seq2seq", title: "Traduction", view: <TranslationView data={r.seq2seq} comment={c.seq2seq} /> },
    r.generation && { id: "generation", title: "Génération de texte", view: <GenerationView data={r.generation} comment={c.generation} /> },
    r.vectors && { id: "vectors", title: "Vecteurs de mots", view: <VectorsView data={r.vectors} comment={c.vectors} /> },
  ];
  return <Chapter title="Résultats" intro="Pour chaque cas d’usage : les données, le modèle, les scores sur le train et sur le test." notions={pages.filter((p): p is Notion => !!p)} />;
}
