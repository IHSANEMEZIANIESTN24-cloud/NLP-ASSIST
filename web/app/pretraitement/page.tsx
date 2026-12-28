import { Constituents, Dependencies, Entities, Matchers, Pipeline, Stems, Tags, Tokens } from "@/components/preprocessing";
import { Chapter } from "@/components/ui";

export default function Page() {
  return (
    <Chapter title="Prétraitement des données textuelles" intro="Passer d’un texte brut à une forme que l’on peut analyser."
      notions={[
        { id: "pipeline", title: "Normalisation", view: <Pipeline /> },
        { id: "tokens", title: "Tokenisation et phrases", view: <Tokens /> },
        { id: "stems", title: "Stemming et lemmatisation", view: <Stems /> },
        { id: "pos", title: "Étiquettes grammaticales", view: <Tags /> },
        { id: "ner", title: "Entités nommées", view: <Entities /> },
        { id: "matchers", title: "Matchers", view: <Matchers /> },
        { id: "dep", title: "Dépendances", view: <Dependencies /> },
        { id: "const", title: "Constituants", view: <Constituents /> },
      ]} />
  );
}
