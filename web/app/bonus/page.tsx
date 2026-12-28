import { Spam, Summary } from "@/components/bonus";
import { Chapter } from "@/components/ui";

export default function Page() {
  return (
    <Chapter title="Bonus" intro="Deux applications qui réutilisent le TF-IDF."
      notions={[
        { id: "summary", title: "Résumé d’un document", view: <Summary /> },
        { id: "spam", title: "Détection de spam", view: <Spam /> },
      ]} />
  );
}
