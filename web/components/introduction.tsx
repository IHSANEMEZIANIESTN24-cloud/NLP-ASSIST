"use client";

import Link from "next/link";
import { useState } from "react";
import { type Analysis, POS } from "@/components/preprocessing";
import { Example, Failure, Lead, Note, Table, TextForm } from "@/components/ui";
import { useCall } from "@/lib/api";

export function Overview() {
  return (
    <>
      <Lead>Le NLP, ou TAL en français, apprend à une machine à comprendre, interpréter et produire du langage humain, écrit ou parlé. Il réunit l’informatique, la linguistique et l’intelligence artificielle.</Lead>
      <h3>Deux moitiés : comprendre et produire</h3>
      <Table head={["", "NLU, comprendre", "NLG, produire"]} rows={[
        [<b key="b">But</b>, "Trouver le sens d’un texte.", "Écrire un texte lisible à partir de données."],
        [<b key="b">Travail</b>, "Lever les ambiguïtés sur les mots, la structure et le sens.", "Choisir le contenu, organiser les phrases, puis les écrire correctement."],
        [<b key="b">Ici</b>, <span key="s">Sentiment et entités (<Link href="/deep-learning">Deep Learning</Link>)</span>, <span key="s">Génération de texte et traduction (<Link href="/deep-learning">Deep Learning</Link>)</span>],
      ]} />
      <h3>Trois sortes d’ambiguïté</h3>
      <Table head={["Ambiguïté", "Ce qui est double", "Exemple"]} rows={[
        ["Lexicale", "Un mot a plusieurs sens.", "« banc » : un meuble, ou un groupe de poissons"],
        ["Syntaxique", "La phrase a plusieurs structures possibles.", "« Il regarde l’homme avec un télescope » : qui a le télescope ?"],
        ["Sémantique", "La phrase entière a plusieurs sens.", "« Tous les étudiants ont lu un livre » : le même livre, ou chacun le sien ?"],
      ]} />
      <h3>Langue naturelle et langue formelle</h3>
      <p>Une langue naturelle est parlée par des humains : français, arabe, anglais. Une langue formelle a été construite avec des règles strictes, comme un langage de programmation. Elle ne laisse pas de place au doute, une langue naturelle si.</p>
      <p>Le texte peut venir d’un fichier, d’une image, d’un manuscrit, de la voix ou d’une page web. Cet atelier lit le texte des PDF.</p>
    </>
  );
}

const PERIODS = [
  ["1940-1950", "Les bases", "McCulloch et Pitts décrivent un neurone artificiel (1943). Turing propose son test (1950) : une machine peut-elle passer pour un humain dans une conversation écrite ?"],
  ["1954", "Première traduction automatique", "L’expérience Georgetown-IBM traduit plus de 60 phrases du russe vers l’anglais, avec un vocabulaire très limité."],
  ["Années 1960", "Premiers chatbots", "ELIZA imite un psychothérapeute avec des règles. SHRDLU obéit à des ordres dans un monde de blocs."],
  ["1970-1980", "Systèmes experts", "Les règles se multiplient (MARGIE, SAM, PAM). Elles coûtent cher à maintenir : c’est l’« hiver de l’IA »."],
  ["Années 1990", "Approches statistiques", "Les modèles apprennent sur des corpus annotés : n-grammes, modèles de Markov cachés."],
  ["Années 2000", "Machine learning", "Les mots commencent à être représentés par des vecteurs. Internet fournit beaucoup de textes."],
  ["Années 2010", "Deep learning", "Les Transformers (BERT, GPT) tiennent compte du contexte. Siri, Alexa, Cortana et Google Assistant arrivent."],
  ["Années 2020", "Grands modèles de langage", "Les modèles combinent texte, voix et images. L’éthique et l’équité deviennent centrales."],
];

export function History() {
  const [text, setText] = useState("Mon ami dit que je suis triste.");
  const { data, error, busy, run } = useCall<{ answer: string; rule: string | null; captured: string[] }>();
  const pick = (example: string) => { setText(example); run("eliza", { text: example }); };
  return (
    <>
      <Lead>Le NLP est passé des règles écrites à la main aux statistiques, puis aux réseaux de neurones.</Lead>
      <Table head={["Période", "Étape", "Ce qui change"]} rows={PERIODS.map(([date, title, body]) => [<b key="b">{date}</b>, title, body])} />
      <h3>Parler à un petit ELIZA</h3>
      <p>Nous avons réécrit le principe d’ELIZA avec sept règles en français. Le programme repère un motif et retourne la phrase. Il ne comprend rien.</p>
      <TextForm single value={text} onChange={setText} busy={busy} action="Envoyer" label="Votre message" onRun={() => run("eliza", { text })} />
      <p className="examples">
        <Example text="Je suis fatigué parce que j’ai trop de travail." busy={busy} onPick={pick}>Je suis fatigué…</Example>
        <Example text="Il pleut depuis ce matin." busy={busy} onPick={pick}>Une phrase sans règle</Example>
      </p>
      <Failure text={error} />
      {data && (
        <>
          <p className="answer">{data.answer}</p>
          <Note>{data.rule ? <>Règle utilisée : « {data.rule} ». Morceau repris : {data.captured.length ? data.captured.map((c) => `« ${c} »`).join(", ") : "aucun"}.</>
            : "Aucune règle ne convient : le programme donne sa réponse passe-partout. C’est la limite des systèmes à règles."}</Note>
        </>
      )}
    </>
  );
}

const to = (href: string, label: string) => <Link href={href}>{label}</Link>;
const APPLICATIONS = [
  ["Traduction automatique", "Passer un texte d’une langue à une autre.", to("/deep-learning", "Deep Learning, Traduction Seq2Seq")],
  ["Analyse des sentiments", "Savoir si un avis est positif ou négatif.", to("/deep-learning", "Deep Learning, Sentiment")],
  ["Recherche d’information et questions-réponses", "Trouver la réponse à une demande dans des documents.", <span key="s">En partie : {to("/representation", "Représentation, similarité")}</span>],
  ["Résumé automatique", "Garder les points clés d’un long texte.", to("/bonus", "Bonus, Résumé")],
  ["Chatbots et assistants", "Dialoguer avec un utilisateur.", "ELIZA, dans l’onglet Évolution"],
  ["Reconnaissance et synthèse vocale", "Passer de la voix au texte, et du texte à la voix.", "Non : l’atelier traite le texte écrit"],
  ["Classification et modération", "Ranger des documents, repérer les spams ou les contenus haineux.", to("/bonus", "Bonus, Détection de spam")],
  ["Extraction d’information (NER)", "Repérer les personnes, les lieux et les organisations.", <span key="s">{to("/pretraitement", "Prétraitement")} et {to("/deep-learning", "Deep Learning")}, Entités</span>],
];

export function Applications() {
  return (
    <>
      <Lead>Huit applications courantes, et l’endroit où les essayer dans cet atelier.</Lead>
      <Table head={["Application", "À quoi elle sert", "Dans l’atelier"]} rows={APPLICATIONS.map(([name, use, where]) => [<b key="b">{name}</b>, use, where])} />
    </>
  );
}

const LEVELS = [
  ["Phonétique", "Les sons, tels qu’on les prononce et les entend.", "Reconnaissance et synthèse vocale"],
  ["Phonologie", "Les phonèmes : les sons qui distinguent un mot d’un autre, comme « pain » et « bain ».", "Prononciation, détection d’accents"],
  ["Orthographe", "L’écriture des sons selon les règles de la langue.", "Correction, normalisation, découpage en mots"],
  ["Morphologie", "La structure des mots : chanter, chante, chantons.", "Lemmatisation, étiquettes grammaticales"],
  ["Syntaxe", "L’organisation des mots dans la phrase.", "Analyse syntaxique, traduction"],
  ["Sémantique", "Le sens des mots et des phrases.", "Sentiment, recherche d’information"],
  ["Pragmatique", "Le sens dans une situation : l’intention, le ton.", "Assistants, analyse d’intentions"],
  ["Discours", "Le lien entre plusieurs phrases.", "Résumé, questions-réponses"],
];

/** Ce que spaCy ou Stanza trouve pour chaque mot. */
function Words({ data, title }: { data: Analysis; title?: string }) {
  return (
    <div>
      {title && <h3>{title}</h3>}
      <Table head={["Mot (orthographe)", "Lemme (morphologie)", "Catégorie (morphologie)", "Dépend de (syntaxe)"]}
        rows={data.tokens.slice(0, 60).map((t, i) => [t.text, t.lemma, POS[t.pos] ?? t.pos, t.head === i ? "racine de la phrase" : data.tokens[t.head]?.text])} />
      {data.tokens.length > 60 && <Note>Seuls les 60 premiers mots sont affichés.</Note>}
    </div>
  );
}

export function Levels() {
  const [text, setText] = useState("Les étudiantes chantaient une belle chanson.");
  const { data, error, busy, run } = useCall<Analysis>();
  return (
    <>
      <Lead>Le langage s’étudie à huit niveaux, du son jusqu’au discours entier.</Lead>
      <Table head={["Niveau", "Ce qu’il étudie", "Utilité en NLP"]} rows={LEVELS.map(([name, study, use]) => [<b key="b">{name}</b>, study, use])} />
      <h3>Voir trois niveaux sur une phrase</h3>
      <TextForm value={text} onChange={setText} busy={busy} action="Analyser les niveaux" max={300} rows={2} onRun={() => run("analyze", { text })} />
      <Failure text={error} />
      {data && <Words data={data} />}
      <Note>Pour le sens des mots, voir Word2Vec et la similarité dans <Link href="/representation">Représentation</Link>.</Note>
    </>
  );
}

const CHALLENGES = [
  ["Ambiguïté", "Un mot a plusieurs sens. « عين » désigne l’œil ou une source d’eau."],
  ["Variabilité et dialectes", "Une même langue change selon la région, le milieu et la situation."],
  ["Contexte et implicite", "« Il fait un froid de canard » ne parle pas d’un canard. « Merci, c’est malin ! » est ironique."],
  ["Données bruyantes", "« dmn j v t’apl » est clair pour un humain, pas pour une machine."],
  ["Biais et équité", "Un modèle reproduit les préjugés de ses données. Il faut des corpus variés et des contrôles."],
  ["Explicabilité", "Un réseau profond est une « boîte noire » : on voit le résultat, pas le raisonnement."],
  ["Langues peu dotées", "L’arabe dialectal et l’amazigh ont peu de corpus, donc des outils moins bons."],
  ["Multimodalité", "Le sens passe aussi par la voix, les gestes et les images."],
];

const percent = (v: number) => v.toLocaleString("fr-FR", { style: "percent", maximumFractionDigits: 0 });

export function Challenges() {
  const irony = useCall<{ models: Record<string, number> }>();
  const noisy = useCall<Analysis>(), clean = useCall<Analysis>();
  const first = useCall<Analysis>(), second = useCall<Analysis>();
  return (
    <>
      <Lead>Les défis sont linguistiques, techniques et éthiques. Trois d’entre eux se vérifient ici sur nos propres outils.</Lead>
      <Table head={["Défi", "Pourquoi c’est difficile"]} rows={CHALLENGES.map(([name, why]) => [<b key="b">{name}</b>, why])} />

      <h3>Test 1 : l’ironie</h3>
      <p>« Merci, c’est malin ! » est un reproche. Que répondent nos quatre modèles de sentiment ?</p>
      <button type="button" className="primary" disabled={irony.busy} onClick={() => irony.run("sentiment", { text: "Merci, c’est malin !", lang: "fr" })}>
        {irony.busy ? "Calcul en cours…" : "Tester l’ironie"}
      </button>
      <Failure text={irony.error} />
      {irony.data && (
        <>
          <Table head={["Modèle", "Avis du modèle", "Score positif"]} rows={Object.entries(irony.data.models).map(([name, v]) => [name.toUpperCase(), v >= 0.5 ? "positif" : "négatif", percent(v)])} />
          <Note>Les modèles voient les mots « merci » et « malin », pas le ton. Ils ont aussi été entraînés sur des critiques de films, pas sur des conversations.</Note>
        </>
      )}

      <h3>Test 2 : le texte bruyant</h3>
      <p>Le même message, en style SMS puis en français standard.</p>
      <button type="button" className="primary" disabled={noisy.busy || clean.busy}
        onClick={() => { noisy.run("analyze", { text: "dmn j v t’apl", lang: "fr" }); clean.run("analyze", { text: "Demain je vais t’appeler", lang: "fr" }); }}>
        {noisy.busy || clean.busy ? "Calcul en cours…" : "Comparer les deux messages"}
      </button>
      <Failure text={noisy.error ?? clean.error} />
      {noisy.data && <Words data={noisy.data} title="« dmn j v t’apl »" />}
      {clean.data && <Words data={clean.data} title="« Demain je vais t’appeler »" />}
      {noisy.data && clean.data && <Note>En style SMS, spaCy ne retrouve ni « aller » ni « appeler ». D’où l’intérêt de la normalisation, dans la page Prétraitement.</Note>}

      <h3>Test 3 : la ponctuation change le sens</h3>
      <p>Mêmes mots, dans le même ordre. Seule la ponctuation change.</p>
      <button type="button" className="primary" disabled={first.busy || second.busy}
        onClick={() => { first.run("analyze", { text: "A woman, without her man, is nothing.", lang: "en" }); second.run("analyze", { text: "A woman: without her, man is nothing.", lang: "en" }); }}>
        {first.busy || second.busy ? "Calcul en cours…" : "Comparer les deux phrases"}
      </button>
      <Failure text={first.error ?? second.error} />
      {first.data && second.data && (
        <>
          <Table head={["Phrase", "« her » dépend de", "« man » dépend de"]} rows={[
            ["A woman, without her man, is nothing.", headOf(first.data, "her"), headOf(first.data, "man")],
            ["A woman: without her, man is nothing.", headOf(second.data, "her"), headOf(second.data, "man")],
          ]} />
          <Note>Première phrase : « man » suit « without », c’est la femme qui n’est rien sans lui. Seconde phrase : « man » est le sujet de « is », c’est l’homme qui n’est rien sans elle.</Note>
        </>
      )}
    </>
  );
}

function headOf(data: Analysis, word: string) {
  const token = data.tokens.find((t) => t.text === word);
  return token ? data.tokens[token.head].text : "–";
}

const LIBRARIES = [
  ["NLTK", "Créée en 2001 pour l’enseignement et la recherche. Outils de base : mots, lemmes, étiquettes, entités.", "Oui, Prétraitement"],
  ["spaCy", "Rapide, faite pour les vraies applications. Modèles prêts à l’emploi, dont le français.", "Oui, Prétraitement"],
  ["re (regex)", "Module de Python qui cherche des motifs dans un texte.", "Oui, partout"],
  ["Stanza", "Analyse de nombreuses langues.", "Oui, pour l’arabe"],
  ["Gensim et FastText", "Vecteurs de mots.", "Oui, Représentation"],
];

export function Libraries() {
  const [text, setText] = useState("Appelez le 123-456-7890 ou écrivez à contact@exemple.ma avant le 15/01/2027.  Adresse : 62000 Nador !");
  const { data, error, busy, run } = useCall<{ patterns: { name: string; pattern: string; found: string[] }[]; clean: string }>();
  return (
    <>
      <Lead>Les bibliothèques que ce projet utilise.</Lead>
      <Table head={["Bibliothèque", "Rôle", "Utilisée dans l’atelier"]} rows={LIBRARIES.map(([name, role, used]) => [<b key="b">{name}</b>, role, used])} />
      <Note>Il existe aussi TextBlob, Textacy, VADER, AllenNLP, Pattern, PyNLPl, Hugging Face Transformers, Flair et Polyglot. L’atelier ne s’en sert pas.</Note>
      <h3>Expressions régulières</h3>
      <p>Une expression régulière décrit la forme d’un texte. Par exemple « trois chiffres, un tiret, trois chiffres, un tiret, quatre chiffres » pour un numéro de téléphone.</p>
      <TextForm value={text} onChange={setText} busy={busy} action="Extraire et nettoyer" max={1000} rows={3} onRun={() => run("regex", { text })} />
      <Failure text={error} />
      {data && (
        <>
          <Table head={["Recherche", "Motif", "Trouvé"]} rows={data.patterns.map((p) => [p.name, <code key="c">{p.pattern}</code>, p.found.length ? p.found.join(", ") : "rien"])} />
          <h3>Texte nettoyé</h3>
          <p dir="auto">{data.clean}</p>
          <Note>La ponctuation et les espaces multiples sont supprimés.</Note>
        </>
      )}
    </>
  );
}
