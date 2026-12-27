import { Applications, Challenges, History, Levels, Libraries, Overview } from "@/components/chapter1";
import { Chapter } from "@/components/ui";

export default function Page() {
  return (
    <Chapter title="Introduction au NLP" intro="Chapitre 1. Ce qu’est le traitement du langage naturel, à quoi il sert et pourquoi il est difficile."
      notions={[
        { id: "overview", title: "Le NLP en bref", view: <Overview /> },
        { id: "history", title: "Évolution et ELIZA", view: <History /> },
        { id: "applications", title: "Applications", view: <Applications /> },
        { id: "levels", title: "Niveaux du langage", view: <Levels /> },
        { id: "challenges", title: "Défis", view: <Challenges /> },
        { id: "libraries", title: "Bibliothèques et regex", view: <Libraries /> },
      ]} />
  );
}
