"use client";

import { useState } from "react";
import { Bars, Check, Entity, Example, Failure, Lead, Note, Range, Select, Table, TextForm } from "@/components/ui";
import { Method } from "@/components/method";
import { useCall } from "@/lib/api";
import { isArabic } from "@/lib/document";

type Token = { text: string; lemma: string; pos: string; dep: string; shape: string; is_alpha: boolean; is_stop: boolean; head: number; sentence: number };
export type Analysis = {
  language: string; engine: string; tokens: Token[]; sentences: string[]; pos_counts: Record<string, number>;
  entities: { start: number; end: number; text: string; label: string }[];
};
export const POS: Record<string, string> = {
  NOUN: "nom", PROPN: "nom propre", VERB: "verbe", AUX: "auxiliaire", ADJ: "adjectif", ADV: "adverbe", DET: "déterminant",
  PRON: "pronom", ADP: "préposition", CCONJ: "conjonction", SCONJ: "conj. de subordination", PUNCT: "ponctuation",
  NUM: "nombre", PART: "particule", INTJ: "interjection", SYM: "symbole", X: "autre",
};

export function Pipeline() {
  const [text, setText] = useState("Dr. Martin a acheté 3 pommes 🍎 à 2,50 euros ! Les enfants jouaient dans le jardin.");
  const [o, setO] = useState({ abbreviations: true, emojis: true, mask_numbers: true, lower: true, punctuation: true, stopwords: true });
  const [min, setMin] = useState(0);
  const [final, setFinal] = useState<"none" | "stem" | "lemma">("lemma");
  const [custom, setCustom] = useState("");
  const { data, error, busy, run } = useCall<{ steps: { name: string; text: string }[] }>();
  const labels = [["abbreviations", "Développer les abréviations"], ["emojis", "Supprimer les emojis"], ["mask_numbers", "Masquer les nombres"],
    ["lower", "Minuscules"], ["punctuation", "Supprimer la ponctuation"], ["stopwords", "Supprimer les mots vides"]] as const;
  return (
    <>
      <Lead>Le texte brut est nettoyé étape par étape. Chaque ligne montre ce que l’étape a changé.</Lead>
      <Method id="pipeline" />
      <TextForm value={text} onChange={setText} busy={busy} action="Prétraiter"
        onRun={() => run("normalize", { text, ...o, min_length: min, final, custom_stopwords: custom.split(/[\s,]+/).filter(Boolean) })}>
        {labels.map(([k, l]) => <Check key={k} label={l} checked={o[k]} onChange={(v) => setO({ ...o, [k]: v })} />)}
        <Range label="Supprimer les tokens de longueur ≤" value={min} min={0} max={6} onChange={setMin} />
        <Select label="Forme finale" value={final} onChange={setFinal}
          options={[["none", "Aucune"], ["stem", "Stemming"], ["lemma", "Lemmatisation"]]} />
        <label className="field"><span>Mots vides personnalisés</span>
          <input value={custom} onChange={(e) => setCustom(e.target.value)} placeholder="ex. euros, jardin" /></label>
      </TextForm>
      <Failure text={error} />
      {data && <ol className="steps">{data.steps.map((s) => <li key={s.name}><b>{s.name}</b><p dir="auto">{s.text}</p></li>)}</ol>}
    </>
  );
}

function Pieces({ title, items }: { title: string; items: string[] }) {
  return (
    <div>
      <h3>{title} <small>{items.length}</small></h3>
      <p className="tokens" dir={isArabic(items.join("")) ? "rtl" : "ltr"}>{items.map((t, i) => <span key={i}>{t}</span>)}</p>
    </div>
  );
}

type Split = {
  language: string; nltk: string[]; spacy: string[]; nltk_sentences: string[]; spacy_sentences: string[];
  details: { text: string; shape: string; is_alpha: boolean; is_stop: boolean }[]; colon?: string[]; naive?: string[]; stanza?: string[];
};
const yes = (v: boolean) => (v ? "oui" : "non");

export function Tokens() {
  const [text, setText] = useState("A 5km NYC cab ride costs $10.30. We're moving to L.A.! Contact support@site.com");
  const { data, error, busy, run } = useCall<Split>();
  const pick = (example: string) => { setText(example); run("tokenize", { text: example }); };
  return (
    <>
      <Lead>Deux bibliothèques, deux découpages. Regardez « 5km », « $10.30 » et l’adresse e-mail.</Lead>
      <Method id="tokens" />
      <TextForm value={text} onChange={setText} busy={busy} action="Découper" onRun={() => run("tokenize", { text })} />
      <p className="examples">
        <Example text="She loves math: He prefers physics. They both enjoy science." busy={busy} onPick={pick}>Phrases et deux-points</Example>
        <Example text="ولد عمر بن الخطاب رضي الله عنه عام 583م. توفي في 644م. كان ثاني الخلفاء الراشدين." busy={busy} onPick={pick}>Abréviations en arabe</Example>
      </p>
      <Failure text={error} />
      {data && (
        <>
          <div className="pair">
            <Pieces title="Mots, NLTK" items={data.nltk} /><Pieces title="Mots, spaCy" items={data.spacy} />
            {data.naive && data.stanza ? (
              <><Pieces title="Phrases, coupure à chaque point" items={data.naive} /><Pieces title="Phrases, Stanza" items={data.stanza} /></>
            ) : (
              <><Pieces title="Phrases, NLTK" items={data.nltk_sentences} /><Pieces title="Phrases, spaCy" items={data.spacy_sentences} />
                {data.colon && <Pieces title="Phrases, spaCy avec notre règle" items={data.colon} />}</>
            )}
          </div>
          {data.stanza ? <Note>Dans « 583م. », le point termine une abréviation, pas une phrase. Stanza a appris à faire la différence.</Note>
            : <Note>Notre règle est un composant ajouté à spaCy : « : » ou « ; » termine la phrase s’il est suivi d’un espace et d’une majuscule.</Note>}
          <h3>Attributs des tokens dans spaCy</h3>
          <Table head={["text", "shape_", "is_alpha", "is_stop"]} rows={data.details.slice(0, 60).map((t) => [t.text, <code key="s">{t.shape}</code>, yes(t.is_alpha), yes(t.is_stop)])} />
          {data.details.length > 60 && <Note>Seuls les 60 premiers tokens sont affichés.</Note>}
        </>
      )}
    </>
  );
}

type Stem = { word: string; pos: string; snowball: string; lemma: string; porter?: string; lancaster?: string; wordnet?: string };

export function Stems() {
  const [text, setText] = useState("The mice were running easily, and she is playing with better toys at the university meeting.");
  const { data, error, busy, run } = useCall<{ language: string; rows: Stem[] }>();
  const en = data?.language === "en";
  return (
    <>
      <Lead>Le stemming coupe les suffixes avec des règles. La lemmatisation retrouve la forme du dictionnaire.</Lead>
      <Method id="stems" />
      <TextForm value={text} onChange={setText} busy={busy} action="Comparer" onRun={() => run("stem", { text })} />
      <Failure text={error} />
      {data && (
        <>
          <Table head={en ? ["Mot", "Catégorie", "Porter", "Snowball", "Lancaster", "Lemme WordNet", "Lemme spaCy"] : ["Mot", "Catégorie", "Snowball", "Lemme"]}
            rows={data.rows.map((r) => en ? [r.word, POS[r.pos] ?? r.pos, r.porter, r.snowball, r.lancaster, r.wordnet, r.lemma] : [r.word, POS[r.pos] ?? r.pos, r.snowball, r.lemma])} />
          {!en && <Note>Porter, Lancaster et WordNet n’existent que pour l’anglais.</Note>}
        </>
      )}
    </>
  );
}

type NltkResult = { tags: { text: string; tag: string; meaning: string }[]; entities: { text: string; label: string }[] };

export function Tags() {
  const [text, setText] = useState("He plays football every Sunday. The plays of Shakespeare are famous.");
  const { data, error, busy, run } = useCall<Analysis>();
  const nltk = useCall<NltkResult>();
  const go = async (value: string) => {
    const result = await run("analyze", { text: value });
    if (result?.language === "en") nltk.run("nltk", { text: value });
  };
  return (
    <>
      <Lead>Chaque mot reçoit sa catégorie grammaticale. « plays » est un verbe, puis un nom.</Lead>
      <Method id="pos" />
      <TextForm value={text} onChange={setText} busy={busy} action="Étiqueter" onRun={() => go(text)} />
      <p className="examples"><Example text="Moses supposes his toeses are roses." busy={busy} onPick={(t) => { setText(t); go(t); }}>Exemple du cours</Example></p>
      <Failure text={error} />
      {data && (
        <>
          <p className="gloss" dir={data.language === "ar" ? "rtl" : "ltr"}>
            {data.tokens.map((t, i) => (
              <span key={i} title={`lemme : ${t.lemma}${t.shape ? `, forme : ${t.shape}` : ""}${t.is_stop ? ", mot vide" : ""}`}>
                {t.text}<small>{t.pos}</small>
              </span>
            ))}
          </p>
          <h3>Nombre de mots par catégorie</h3>
          <Bars rows={Object.entries(data.pos_counts).map(([k, v]) => ({ label: POS[k] ?? k, value: v, hint: k }))} />
          <Note>Analyse : {data.engine}.</Note>
          {data.language === "en" ? (
            <>
              <h3>La même phrase avec NLTK</h3>
              <Failure text={nltk.error} />
              {nltk.data && <Table head={["Mot", "Étiquette", "Sens"]} rows={nltk.data.tags.slice(0, 60).map((t) => [t.text, <code key="t">{t.tag}</code>, t.meaning])} />}
              <Note>NLTK utilise les étiquettes Penn Treebank, plus détaillées : le temps du verbe, le pluriel.</Note>
            </>
          ) : <Note>L’étiqueteur de NLTK n’existe qu’en anglais. Essayez l’exemple du cours pour le comparer à spaCy.</Note>}
        </>
      )}
    </>
  );
}

export function Entities() {
  const [text, setText] = useState("Amina travaille chez Google à Casablanca. Emmanuel Macron a visité Rabat avec une équipe de Renault.");
  const [ran, setRan] = useState("");
  const { data, error, busy, run } = useCall<Analysis>();
  const nltk = useCall<NltkResult>();
  const go = async (value: string) => {
    setRan(value);
    const result = await run("analyze", { text: value });
    if (result?.language === "en") nltk.run("nltk", { text: value });
  };
  const parts = [];
  if (data) {
    // spaCy compte en caractères Unicode, JavaScript en unités UTF-16
    const chars = Array.from(ran);
    let at = 0;
    for (const e of data.entities) {
      parts.push(chars.slice(at, e.start).join(""), <Entity key={e.start} text={e.text} label={e.label} />);
      at = e.end;
    }
    parts.push(chars.slice(at).join(""));
  }
  return (
    <>
      <Lead>La NER repère les personnes, les organisations et les lieux, comme un surligneur à plusieurs couleurs.</Lead>
      <Method id="entities" />
      <TextForm value={text} onChange={setText} busy={busy} action="Repérer les entités" onRun={() => go(text)} />
      <p className="examples"><Example text="Apple was founded by Steve Jobs in Cupertino in 1976." busy={busy} onPick={(t) => { setText(t); go(t); }}>Exemple du cours, en anglais</Example></p>
      <Failure text={error} />
      {data?.language === "ar" && <Note>Pas de modèle spaCy pour l’arabe. Le Bi-LSTM-CRF du chapitre Deep Learning la fait.</Note>}
      {data && data.language !== "ar" && (
        <>
          <p className="marked">{parts}</p>
          {data.entities.length === 0 && <Note>Aucune entité trouvée dans ce texte.</Note>}
          <Note>Analyse : {data.engine}. C’est un petit modèle : il se trompe parfois.</Note>
          {data.language === "en" && (
            <>
              <h3>Avec NLTK</h3>
              <Failure text={nltk.error} />
              {nltk.data && (nltk.data.entities.length
                ? <p className="marked">{nltk.data.entities.map((e, i) => <span key={i}><Entity text={e.text} label={e.label} />{" "}</span>)}</p>
                : <Note>NLTK ne trouve aucune entité.</Note>)}
              <Note>Dans l’exemple du cours, NLTK prend « Apple » pour une personne.</Note>
            </>
          )}
        </>
      )}
    </>
  );
}

export function Matchers() {
  const [text, setText] = useState("Le petit chat mange une pomme rouge. Le traitement du langage naturel étudie les textes longs.");
  const [kind, setKind] = useState<"token" | "phrase" | "dependency">("token");
  const [phrases, setPhrases] = useState("langage naturel, pomme rouge");
  const { data, error, busy, run } = useCall<{ rule: string; matches: { text: string; start: number; end: number }[] }>();
  return (
    <>
      <Lead>Un matcher cherche des motifs au niveau des mots, avec leur catégorie ou leur rôle dans la phrase.</Lead>
      <Method id={`matcher_${kind}`} />
      <TextForm value={text} onChange={setText} busy={busy} action="Chercher"
        onRun={() => run("match", { text, kind, phrases: phrases.split(",").map((p) => p.trim()).filter(Boolean) })}>
        <Select label="Type" value={kind} onChange={setKind}
          options={[["token", "Matcher : motif de mots"], ["phrase", "PhraseMatcher : liste d’expressions"], ["dependency", "DependencyMatcher : syntaxe"]]} />
        {kind === "phrase" && (
          <label className="field"><span>Expressions, séparées par des virgules</span>
            <input value={phrases} onChange={(e) => setPhrases(e.target.value)} /></label>
        )}
      </TextForm>
      <p><Example text="أنا أكتب رسالة. هو كتب رسالة أمس. نحن نكتب كل يوم. هم يكتبون رواية." busy={busy}
        onPick={(t) => { setText(t); setKind("token"); run("match", { text: t, kind: "token", phrases: [] }); }}>Essayer l’exemple arabe du cours</Example></p>
      <Failure text={error} />
      {data && (
        <>
          <p><b>Motif :</b> {data.rule}</p>
          {data.matches.length ? <Table head={["Trouvé", "Position (mots)"]} rows={data.matches.map((m) => [m.text, `${m.start} à ${m.end}`])} />
            : <Note>Aucune correspondance dans ce texte.</Note>}
        </>
      )}
    </>
  );
}

function Arcs({ tokens, rtl }: { tokens: Token[]; rtl: boolean }) {
  const widths = tokens.map((t) => Math.max(64, t.text.length * 10 + 24));
  const total = widths.reduce((a, b) => a + b, 0);
  const starts = widths.map((_, i) => widths.slice(0, i).reduce((a, b) => a + b, 0));
  const x = (i: number) => (rtl ? total - starts[i] - widths[i] / 2 : starts[i] + widths[i] / 2);
  const base = Math.min(...tokens.map((t) => t.head).filter((h) => h >= 0));
  const first = tokens.findIndex((t, i) => t.head === i) >= 0 ? 0 : base;
  const span = Math.max(1, ...tokens.map((t, i) => Math.abs(t.head - first - i)));
  const top = Math.min(span, 9) * 26 + 24;
  return (
    <div className="scroll">
      <svg width={total} height={top + 56} role="img" aria-label={tokens.map((t, i) => `${t.text} : ${t.dep}${t.head !== i ? ` de ${tokens[t.head]?.text}` : ""}`).join(", ")}>
        {tokens.map((t, i) => {
          if (t.head === i || !tokens[t.head]) return null;
          const from = x(t.head), to = x(i) + (x(t.head) > x(i) ? 6 : -6);
          const h = top - Math.min(Math.abs(t.head - i), 9) * 26;
          return (
            <g key={i} className="arc">
              <path d={`M${from},${top} C${from},${h - 6} ${to},${h - 6} ${to},${top - 5}`} />
              <path className="tip" d={`M${to - 4},${top - 8} L${to + 4},${top - 8} L${to},${top} Z`} />
              <text x={(from + to) / 2} y={h + (top - h) * 0.25 - 8}>{t.dep}</text>
            </g>
          );
        })}
        {tokens.map((t, i) => (
          <g key={i}>
            <text className="word" x={x(i)} y={top + 22}>{t.text}</text>
            <text className="tag" x={x(i)} y={top + 42}>{t.head === i ? "racine" : t.pos}</text>
          </g>
        ))}
      </svg>
    </div>
  );
}

export function Dependencies() {
  const [text, setText] = useState("Marie mange une pomme dans le jardin.");
  const [n, setN] = useState(0);
  const { data, error, busy, run } = useCall<Analysis>();
  const current = Math.min(n, (data?.sentences.length ?? 1) - 1);
  const offset = data?.tokens.findIndex((t) => t.sentence === current) ?? 0;
  const tokens = data?.tokens.filter((t) => t.sentence === current).map((t) => ({ ...t, head: t.head - offset })) ?? [];
  return (
    <>
      <Lead>Chaque mot dépend d’un autre, sauf la racine, qui est le plus souvent le verbe principal. La flèche va de la tête vers le mot dépendant.</Lead>
      <Method id="dependencies" />
      <TextForm value={text} onChange={setText} busy={busy} action="Dessiner l’arbre" max={400} rows={2}
        onRun={() => { setN(0); run("analyze", { text }); }} />
      <Failure text={error} />
      {data && data.sentences.length > 1 && (
        <Select label="Phrase" value={String(current)} onChange={(v) => setN(Number(v))}
          options={data.sentences.map((s, i) => [String(i), s.length > 80 ? `${s.slice(0, 80)}…` : s] as const)} />
      )}
      {tokens.length > 0 && <Arcs tokens={tokens} rtl={data?.language === "ar"} />}
    </>
  );
}

type Node = { label: string; children: Node[] };
type Placed = { label: string; x: number; y: number; leaf: boolean; parent?: { x: number; y: number } };

function place(node: Node, depth: number, next: { x: number }, out: Placed[]): Placed {
  const me: Placed = { label: node.label, x: 0, y: depth * 58 + 22, leaf: node.children.length === 0 };
  if (me.leaf) {
    me.x = next.x + 46;
    next.x += 92;
  } else {
    const kids = node.children.map((c) => place(c, depth + 1, next, out));
    me.x = (kids[0].x + kids[kids.length - 1].x) / 2;
    kids.forEach((k) => { k.parent = me; });
  }
  out.push(me);
  return me;
}

function Tree({ tree }: { tree: Node }) {
  const nodes: Placed[] = [];
  const next = { x: 0 };
  place(tree, 0, next, nodes);
  return (
    <div className="scroll">
      <svg width={next.x} height={Math.max(...nodes.map((n) => n.y)) + 20} role="img" aria-label="Arbre de constituants">
        {nodes.map((n, i) => n.parent && <line key={i} x1={n.parent.x} y1={n.parent.y + 7} x2={n.x} y2={n.y - 17} />)}
        {nodes.map((n, i) => <text key={i} className={n.leaf ? "word" : "tag strong"} x={n.x} y={n.y}>{n.label}</text>)}
      </svg>
    </div>
  );
}

export function Constituents() {
  const [text, setText] = useState("Marie mange une pomme");
  const { data, error, busy, run } = useCall<{ trees: Node[]; unknown: string[]; vocabulary: string[] }>();
  return (
    <>
      <Lead>La phrase est découpée en groupes emboîtés : S, NP (groupe nominal), VP (groupe verbal), PP (groupe prépositionnel).</Lead>
      <Method id="constituents" />
      <TextForm value={text} onChange={setText} busy={busy} action="Construire l’arbre" label="Phrase simple" single
        onRun={() => run("constituency", { sentence: text })} />
      <p><Example text="Marie regarde le chat dans le jardin" busy={busy} onPick={(t) => { setText(t); run("constituency", { sentence: t }); }}>Essayer une phrase ambiguë</Example></p>
      <Failure text={error} />
      {data?.trees.map((t, i) => <div key={i}>{data.trees.length > 1 && <h3>Lecture {i + 1}</h3>}<Tree tree={t} /></div>)}
      {data && data.unknown.length > 0 && <Note>Mots absents de la grammaire : {data.unknown.join(", ")}. Mots possibles : {data.vocabulary.join(", ")}.</Note>}
      {data && !data.unknown.length && !data.trees.length && <Note>La grammaire ne reconnaît pas cette phrase.</Note>}
      <Note>Cette grammaire est écrite à la main avec NLTK. Elle ne connaît que quelques mots, pour montrer le principe.</Note>
    </>
  );
}
