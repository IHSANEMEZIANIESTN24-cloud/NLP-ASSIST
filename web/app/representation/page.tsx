import { Bow, Cooccurrence, Embeddings, Neighbours, Similarity, TfIdf, Word2VecStep } from "@/components/representation";
import { Chapter } from "@/components/ui";

export default function Page() {
  return (
    <Chapter title="Représentation du texte" intro="Transformer des mots en nombres, puis mesurer leur ressemblance."
      notions={[
        { id: "bow", title: "Sac de mots et N-grams", view: <Bow /> },
        { id: "tfidf", title: "TF-IDF", view: <TfIdf /> },
        { id: "emb", title: "Word2Vec, GloVe, FastText", view: <Embeddings /> },
        { id: "step", title: "Word2Vec pas à pas", view: <Word2VecStep /> },
        { id: "cooc", title: "Co-occurrences de GloVe", view: <Cooccurrence /> },
        { id: "near", title: "Mots voisins", view: <Neighbours /> },
        { id: "sim", title: "Similarité", view: <Similarity /> },
      ]} />
  );
}
