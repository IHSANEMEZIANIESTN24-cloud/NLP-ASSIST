# Interface de l'Atelier TLN

Interface Next.js du projet. Elle affiche les notions des chapitres 1 à 4 et envoie les textes à l'API Python.

```bash
npm ci
npm run dev      # développement, http://localhost:3100
npm run build && npm start
```

L'API doit tourner sur `http://127.0.0.1:8000`. Pour une autre adresse, définir `API_URL` avant `npm run build`.

`npm run build:static` crée dans `out/` la version en ligne, sans API : résultats, courbes et explications seulement. Sur Render (site statique) : commande `cd web && npm ci --include=dev && npm run build:static`, dossier publié `web/out`.
