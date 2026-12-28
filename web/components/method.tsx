type Line = { name: string; text?: string; code?: string };

/* Le principe de chaque notion, avec des mots et sans formule. */
const METHODS = {
  /* ---------- prétraitement */
  pipeline: [
    { name: "Ordre", text: "texte brut → abréviations → emojis → nombres → minuscules → ponctuation → tokens → mots vides → stemming ou lemmatisation" },
    { name: "Filtrage", text: "On retire les mots vides et, si vous le demandez, les mots trop courts. Les nombres peuvent être remplacés par <NUM>." },
  ],
  tokens: [
    { name: "Mots", text: "spaCy coupe aux espaces, puis détache les préfixes et les suffixes (« $ », « ! »), sauf pour ses exceptions (« L.A. »). NLTK applique une suite d’expressions régulières." },
    { name: "Phrases", text: "« . », « ! » ou « ? » termine une phrase, sauf dans une abréviation ou un nombre. NLTK utilise Punkt, qui apprend les abréviations sur un corpus. spaCy déduit les limites de l’analyse syntaxique." },
    { name: "Notre règle", text: "« : » ou « ; », suivi d’un espace et d’une majuscule, commence une nouvelle phrase." },
  ],
  stems: [
    { name: "Stemming", text: "Des règles coupent les suffixes, sans dictionnaire : running → run, easily → easili. Le résultat n’est pas toujours un vrai mot." },
    { name: "Lemmatisation", text: "On cherche le mot dans un dictionnaire, avec sa catégorie : meeting reste meeting comme nom, et devient meet comme verbe. Le résultat est toujours un vrai mot." },
  ],
  pos: [
    { name: "En bref", text: "Pour chaque mot, le modèle garde l’étiquette la plus probable. Le contexte permet de distinguer « plays » verbe et « plays » nom." },
    { name: "Modèles", text: "spaCy utilise un petit réseau de neurones, NLTK un perceptron, et Stanza un réseau récurrent pour l’arabe." },
  ],
  entities: [
    { name: "En bref", text: "Le modèle lit la phrase de gauche à droite et décide, pour chaque mot, s’il commence une entité, s’il la continue ou s’il est en dehors." },
    { name: "Exemple", code: "Emmanuel B-PER   Macron I-PER   a O   visité O   Rabat B-LOC" },
    { name: "NLTK", text: "Deux étapes : les étiquettes grammaticales d’abord, puis le regroupement des noms propres." },
  ],
  dependencies: [
    { name: "En bref", text: "Chaque mot est relié à un seul autre mot, sa tête. Seule la racine n’en a pas." },
    { name: "Relations", text: "Les plus courantes : nsubj (sujet), obj (complément d’objet), det (déterminant), case (préposition)." },
    { name: "Exemple", text: "Dans « Marie mange une pomme », Marie est le sujet de mange, pomme est son complément, et une est le déterminant de pomme." },
  ],
  constituents: [
    { name: "En bref", text: "Une grammaire dit comment former les groupes : une phrase contient un groupe nominal et un groupe verbal, un groupe nominal contient un déterminant et un nom, etc. L’analyseur cherche toutes les façons d’obtenir la phrase. S’il en trouve plusieurs, la phrase est ambiguë." },
  ],
  matcher_token: [
    { name: "En bref", text: "On décrit une suite de mots par leurs catégories : ici, un nom suivi d’un adjectif. En français l’ordre inverse est aussi cherché ; en anglais, seul adjectif puis nom. En arabe, on cherche les formes du verbe كتب." },
  ],
  matcher_phrase: [
    { name: "En bref", text: "Compare directement le texte aux expressions de votre liste, sans tenir compte des majuscules." },
  ],
  matcher_dependency: [
    { name: "En bref", text: "Cherche un verbe et son sujet en suivant l’arbre de dépendances : les deux mots peuvent être éloignés dans la phrase." },
  ],
  /* ---------- représentation */
  bow: [
    { name: "Sac de mots", text: "On compte combien de fois chaque mot du vocabulaire apparaît dans le document." },
    { name: "N-gram", text: "On compte des groupes de mots qui se suivent : par deux, « pomme rouge » ; par trois, « une pomme rouge »." },
  ],
  tfidf: [
    { name: "TF", text: "La fréquence du mot dans le document." },
    { name: "IDF", text: "La rareté du mot dans le corpus : plus il apparaît dans des documents différents, moins il compte." },
    { name: "TF-IDF", text: "Combine les deux. Un mot présent dans tous les documents a un score nul." },
  ],
  skipgram: [
    { name: "But", text: "Le mot central prédit chaque mot voisin." },
    { name: "Entraînement", text: "On rapproche le mot de ses vrais voisins, et on l’éloigne de 5 mots tirés au hasard." },
  ],
  cbow: [
    { name: "But", text: "Les mots voisins prédisent ensemble le mot central." },
    { name: "Entraînement", text: "On rapproche les voisins du vrai mot central, et on les éloigne de 5 mots tirés au hasard." },
  ],
  glove: [
    { name: "But", text: "Deux mots souvent proches dans le corpus doivent avoir des vecteurs qui vont bien ensemble." },
    { name: "Entraînement", text: "On compte d’abord les voisinages dans tout le corpus, puis on ajuste les vecteurs pour retrouver ces comptages. Les paires rares comptent moins." },
  ],
  fasttext: [
    { name: "But", text: "Un mot est découpé en morceaux de 3 à 6 lettres, et son vecteur vient de ces morceaux. Un mot jamais vu a donc quand même un vecteur." },
    { name: "Entraînement", text: "Comme Skip-gram : le mot prédit ses voisins." },
  ],
  word2vec_step: [
    { name: "Étape 1", text: "Chaque mot d’entrée est remplacé par son vecteur. S’il y en a plusieurs, on prend leur moyenne." },
    { name: "Étape 2", text: "Le modèle donne un score à chaque mot du vocabulaire, puis change ces scores en probabilités." },
    { name: "Étape 3", text: "On compare avec la bonne réponse. L’erreur sert à corriger les vecteurs." },
  ],
  cooccurrence: [
    { name: "Comptage", text: "Pour chaque mot, on compte les mots qui apparaissent dans sa fenêtre." },
    { name: "Probabilités", text: "On regarde ensuite quelle part des voisins chaque mot représente." },
  ],
  neighbours: [
    { name: "En bref", text: "On compare le mot choisi à tous les mots du vocabulaire, puis on garde les 8 plus semblables." },
  ],
  similarity: [
    { name: "Lecture du score", text: "Proche de 1 : très semblables. Proche de 0 : peu de rapport. Proche de −1 : opposés." },
  ],
  /* ---------- deep learning */
  sentiment: [
    { name: "CNN", text: "Des filtres glissent sur 2, 3 ou 4 mots à la fois et repèrent des expressions comme « très bon ». On garde le signal le plus fort de chaque filtre." },
    { name: "RNN simple", text: "Lit les mots un par un et garde une mémoire. Il oublie vite le début d’un long texte." },
    { name: "LSTM", text: "Un RNN avec trois portes qui décident quoi oublier, quoi retenir et quoi transmettre." },
    { name: "GRU", text: "Une version plus légère du LSTM, avec deux portes." },
  ],
  ner: [
    { name: "Bi-LSTM", text: "Lit la phrase dans les deux sens, puis donne un score à chaque étiquette possible pour chaque mot." },
    { name: "CRF", text: "Choisit la meilleure suite d’étiquettes pour toute la phrase et interdit les suites impossibles. Sans CRF, chaque mot choisit son étiquette seul." },
  ],
  generation: [
    { name: "En bref", text: "Le LSTM lit les mots précédents et donne une probabilité à chaque mot du vocabulaire. Le mot suivant est tiré au sort, puis on recommence." },
    { name: "Température", text: "Règle le hasard du tirage." },
  ],
  seq2seq: [
    { name: "Encodeur", text: "Un LSTM lit la phrase anglaise et la résume." },
    { name: "Décodeur", text: "Un second LSTM écrit la traduction mot par mot. À chaque étape, il garde le mot le plus probable, jusqu’à la marque de fin." },
  ],
  /* ---------- bonus */
  summary: [
    { name: "En bref", text: "Chaque phrase reçoit un score selon l’importance de ses mots, corrigé pour ne pas toujours choisir les plus longues. Les meilleures sont gardées, dans l’ordre du texte." },
  ],
  spam: [
    { name: "Décision", text: "Chaque mot a un poids appris : certains poussent vers « spam », d’autres vers « normal ». Le total décide." },
    { name: "K-Fold", text: "Le train est coupé en 5 parties. Chacune sert une fois de validation, et on fait la moyenne." },
  ],
  /* ---------- résultats */
  metrics: [
    { name: "Exactitude", text: "La part de bonnes réponses." },
    { name: "Précision", text: "Parmi ce que le modèle a signalé, la part qui est juste." },
    { name: "Rappel", text: "Parmi ce qu’il fallait trouver, la part que le modèle a trouvée." },
    { name: "F1", text: "Un seul score qui résume la précision et le rappel. Il est bon seulement si les deux sont bons." },
    { name: "Perplexité", text: "Pour la génération : l’hésitation du modèle devant le mot suivant. Plus elle est basse, mieux c’est." },
    { name: "BLEU", text: "Pour la traduction : la ressemblance avec des traductions de référence, de 0 à 100." },
  ],
} satisfies Record<string, Line[]>;

export type MethodId = keyof typeof METHODS;

/** Principe d'une notion, visible avant tout calcul. */
export function Method({ id, title = "Principe" }: { id: MethodId; title?: string }) {
  const lines: Line[] = METHODS[id];
  return (
    <div className="method" role="group" aria-label={title}>
      <p className="method-title">{title}</p>
      <dl>
        {lines.map((l) => (
          <div key={l.name}>
            <dt>{l.name}</dt>
            <dd>
              {l.code && <pre>{l.code}</pre>}
              {l.text && <p>{l.text}</p>}
            </dd>
          </div>
        ))}
      </dl>
    </div>
  );
}
