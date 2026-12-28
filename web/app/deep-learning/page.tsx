import { Generation, Ner, Sentiment, Translation } from "@/components/deep-learning";
import { Chapter } from "@/components/ui";

export default function Page() {
  return (
    <Chapter title="NLP avec Deep Learning" intro="Des réseaux de neurones entraînés pour ce projet, sur des corpus publics."
      notions={[
        { id: "sentiment", title: "Sentiment : CNN, RNN, LSTM, GRU", view: <Sentiment /> },
        { id: "ner", title: "Entités : Bi-LSTM-CRF", view: <Ner /> },
        { id: "gen", title: "Génération de texte", view: <Generation /> },
        { id: "seq", title: "Traduction : Seq2Seq", view: <Translation /> },
      ]} />
  );
}
