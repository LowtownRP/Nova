<div align="center">

# ✦ NOVA — Autonomous AI Dev, 3D/WASM & Security Workbench

**Une plateforme d'ingénierie IA autonome complète, auto-hébergeable et durcie : Orchestrateur Multi-Agents, Sandbox Hors-Ligne, QA Navigateur Chromium + Vision, CyberShield OWASP/CWE, Moteur 3D/WASM et Application Desktop Tauri v2.**

*Self-hosted autonomous AI engineering workbench — Rust + Python + Docker + Tauri v2 with offline execution sandbox, real Chromium visual QA, independent auditing, and zero-data-retention model routing.*

[![License: MIT](https://img.shields.io/badge/License-MIT-10b981.svg?style=flat-square)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-Axum%20%2B%20Tauri%20v2%20%2B%20Wasmtime-f97316?style=flat-square&logo=rust&logoColor=white)](rust-tools/)
[![Python](https://img.shields.io/badge/Python-3.12%20FastAPI%20Orchestrator-3b82f6?style=flat-square&logo=python&logoColor=white)](crew-orchestrator/)
[![Docker](https://img.shields.io/badge/Docker-9%20Hardened%20Services-0ea5e9?style=flat-square&logo=docker&logoColor=white)](compose.yaml)
[![Tests](https://img.shields.io/badge/Tests-213%20Python%20%2B%20Rust%20%2B%20Playwright-22c55e?style=flat-square)](crew-orchestrator/test_nova.py)
[![Security](https://img.shields.io/badge/Sandbox-Offline%20%7C%20Read--Only%20%7C%20ZDR-8b5cf6?style=flat-square)](SECURITY.md)

<br />

<img src="docs/screenshots/nova-v15-dev.png" alt="Nova Desktop v1.5 — Studio de développement : interface épurée, 10 commandes locales, Diffs à la demande et synchronisation PC sécurisée" width="100%" />

*Nova Desktop v1.5.1 : refonte Studio sombre, 10 commandes locales `0 €` (`/recette`, `/outils`, `/competences`, `/details`…), Diffs paresseux et synchronisation 3-voies SHA-256 (propagation sécurisée des suppressions + garde anti-purge sur dossier absent).*

</div>

---

## ✨ Pourquoi Nova ?

La plupart des assistants IA génèrent du code « à l'aveugle » sans le compiler, sans l'exécuter dans un vrai navigateur et sans contrôle indépendant. **Nova ferme entièrement la boucle d'ingénierie** sur votre propre serveur (VPS ou machine locale) :

1. **Planification dynamique & checklist temps réel** : dès l'envoi d'un prompt, **Nova Lead** identifie le domaine (Web AAA, 3D/WASM, Rust, Python, Sécurité, Clonage de site, Streaming SRE, VPS/DevOps) et adapte ses étapes en direct dans l'interface.
2. **Exécution autonome multi-outils** : l'agent écrit/patche les fichiers, interroge l'AST, compile hors-ligne (`cargo`, `rustc`, `python3`, `pytest`, `node`, `bun`, `tsc`) et s'auto-corrige sur les diagnostics exacts.
3. **Double vérification navigateur réelle** :
   - **Lightpanda V8** (headless ultra-rapide, 12 frames + détection `NaN` / erreurs JS / WASM).
   - **Chromium Headless (Playwright)** en **1280×800 Desktop + 375×812 Mobile**, clic automatique sur les boutons clés, capture écran et **critique visuelle Vision IA** (`/10`).
4. **Auditeur indépendant obligatoire (Truth Contract)** : un second modèle audite le diff réel et les preuves de compilation/runtime. **La Preview reste bloquée tant que l'audit n'est pas `PASS`.**
5. **Maîtrise totale des coûts & confidentialité (ZDR)** : démarrage sur tiers gratuits (`$0.00`), escalade ciblée vers des modèles Zero-Data-Retention ultra-économiques (`~$0.01–$0.02` par mission complète), plafond strict par mission, et fallback local **Ollama**.

---

## 📸 Galerie de l'application & réalisations réelles

### Nova Desktop v1.5 — Interface Studio (Dev, Chat & Synchronisation PC)

| Chat Lecture Seule (`0 €` · Web parallèle) | Synchronisation 3-Voies PC ↔ VPS (`sync_guard.rs`) |
| :---: | :---: |
| <img src="docs/screenshots/nova-v15-chat.png" alt="Nova Desktop v1.5 — Mode Chat" width="100%" /> | <img src="docs/screenshots/nova-v15-folders.png" alt="Nova Desktop v1.5 — Projets et dossiers synchronisés" width="100%" /> |
| *Mode Chat isolé en lecture seule, fetch Web parallèle (`611 ms → 209 ms`), choix `fast-local` (Ollama) et protection des secrets.* | *Synchronisation sécurisée par empreinte SHA-256 : écritures atomiques, garde anti-jonctions Windows, résolution de conflits sans perte.* |

### Missions autonomes en direct (Checklist, Auto-QA Chromium, 3D/WASM & Sécurité)

| Nova Desktop en mission active (Checklist + QA Chromium) | Développement 3D / Rust + WASM + Preview Live |
| :---: | :---: |
| <img src="docs/screenshots/nova-desktop-hero.png" alt="Nova Desktop — Checklist dynamique et Auto-QA Chromium" width="100%" /> | <img src="docs/screenshots/nova-workbench-3d-wasm.jpg" alt="Nova Workbench Rust WASM 3D" width="100%" /> |
| *Checklist contextuelle temps réel, Auto-QA Chromium (`9.2/10`), audit indépendant et Navigateur Nova sandboxé.* | *Compilation `cargo test --offline` + `wasm32`, audit indépendant `PASS` (`$0.01188`) et preview WebGL2 sandboxée.* |

| Audit Sécurité CyberShield + Tests Pytest | Bibliothèque Cryptographique Rust pure (`24/24` tests) |
| :---: | :---: |
| <img src="docs/screenshots/nova-workbench-security.jpg" alt="Nova Workbench Audit Sécurité" width="100%" /> | <img src="docs/screenshots/nova-workbench-rust-crypto.jpg" alt="Nova Workbench Rust Crypto" width="100%" /> |
| *Red/Blue Team défensif : `16/16 pytest`, `7/7` attaques bloquées (PBKDF2, HMAC, anti-SSRF, anti-traversal).* | *SHA-256 FIPS 180-4, HMAC RFC 2104, Encrypt-then-MAC vérifiés en sandbox hors-ligne + rendu terminal live.* |

---

### Projets générés de bout en bout par Nova (captures Chromium réelles)

| Forest MTB Downhill 3D *(Score Vision 9.2/10)* | Extreme Motocross AI 3D *(Supercross + IA)* |
| :---: | :---: |
| <img src="docs/screenshots/showcase-forest-mtb-3d.jpg" alt="Forest MTB Downhill 3D généré par Nova" width="100%" /> | <img src="docs/screenshots/showcase-motocross-3d.jpg" alt="Extreme Motocross 3D généré par Nova" width="100%" /> |
| *Piste forestière 3D à berms relevés, 8 pilotes IA, figures acrobatiques (`1–4`), météo dynamique et minicarte.* | *Circuit Supercross procédural, sauts, 8 pilotes IA, classement live et figures aériennes en WebGL2 hors-ligne.* |

| Ferme 3D animée *(Personnages riggés + Cycle jour/nuit)* | NovaSOC — Dashboard Cybersécurité Temps Réel |
| :---: | :---: |
| <img src="docs/screenshots/showcase-farm-3d.jpg" alt="Ferme 3D générée par Nova" width="100%" /> | <img src="docs/screenshots/showcase-novasoc-dashboard.jpg" alt="NovaSOC Dashboard généré par Nova" width="100%" /> |
| *Moteur procédural `window.NOVA3D` : famille & villageois 3D animés, animaux, interactions `E` et garde-robe.* | *Interface SOC dark-mode complète : graphe trafic/anomalies temps réel, règles pare-feu, simulateur DDoS & export JSON.* |

---

## 🏗️ Architecture complète

Nova repose sur **9 micro-services Docker durcis** répartis sur 3 réseaux isolés (`ai-internal` sans accès Internet, `ai-local-ingress` sur `127.0.0.1` uniquement, et `ai-egress` contrôlé) + une application native **Windows Tauri v2** reliée par tunnel SSH chiffré.

```mermaid
flowchart TB
    subgraph Client["Poste Utilisateur"]
        Desktop["Nova Desktop v1.5 (Tauri v2 · Windows)<br/>Tunnel SSH · Navigateur WebView2 · Sync 3-Voies SHA-256"]
        Browser["Navigateur Web Local<br/>http://127.0.0.1:3000"]
    end

    subgraph Ingress["Réseau ai-local-ingress (127.0.0.1 uniquement)"]
        UI["rust-ui (Rust Axum)<br/>Workbench UI · SSE · Auth · Rate-Limit"]
    end

    subgraph Core["Cœur IA & Outillage (ai-internal + ai-egress)"]
        Orch["crew-orchestrator (Python FastAPI)<br/>Nova Lead · Universal Agent · CyberShield<br/>Site Cloner · Lightpanda V8 · Chromium QA"]
        Tools["rust-tools (Rust Axum)<br/>FS Workspace · Preview CSP Bundler<br/>Wasmtime Plugins · Safe-Ops SSH · Audit Log"]
        LLM["LiteLLM Proxy<br/>Routage Auto (0€ -> ZDR -> Frontier)"]
    end

    subgraph Offline["Zone 100% Hors-Ligne (ai-internal — Zéro Internet)"]
        Sandbox["dev-sandbox (Rust)<br/>read_only · cap_drop ALL<br/>Cargo · Python · Node · Bun · WASM"]
        PG["PostgreSQL + pgvector<br/>Historique Chat & Coûts"]
        Redis["Redis 7<br/>File Missions · SSE · Mémoire Leçons"]
        Qdrant["Qdrant<br/>Mémoire Sémantique Projets"]
        Ollama["Ollama Local<br/>Embeddings & Fallback Local"]
    end

    Desktop -- "Tunnel SSH Chiffré" --> UI
    Browser --> UI
    UI --> Orch
    UI --> Tools
    UI --> PG
    Orch --> Tools
    Orch --> LLM
    Orch --> Redis
    Orch --> Qdrant
    Tools --> Sandbox
    LLM --> Ollama
    LLM --> PG
```

---

## 🧠 Fonctionnalités clés

| Module | Capacités principales |
|---|---|
| **🤖 Agent Universel & Contexte Compact** (`crew-orchestrator/`, `nova_context.py`) | Boucle fermée multi-cycles, `write_file`, `patch_file`, `replace_lines`, `ast_outline`, `repo_map`, `search_code`, compactage contexte & schémas (**-32 % de tokens** sur la 1re requête Dev), détection monorepo, coupe-circuits anti-boucle & escalade adaptative. |
| **⚡ 10 Commandes Locales `0 €` & Recette Stricte** (`nova_support.py`, `nova_delivery.py`, `nova_quality.py`) | Commandes instantanées sans appel LLM (`/aide`, `/reseau`, `/journaux`, `/droits`, `/outils`, `/recette`, `/securite`, `/diagnostic`, `/details`, `/competences`), plafond strict `/budget <N>`, comptage réel de suites de tests (`pytest`, `unittest`, `cargo test`, `node --test`, `bun test`), consultation bornée de guides officiels & test parcours panier Chromium hors-ligne. |
| **🎨 Studio 3D & Rust/WASM** (`vendor/nova3d.min.js`) | Moteur procédural 3D intégré hors-ligne (textures PBR, humains/animaux articulés, pistes, bâtiments, ciels) + compilation `cargo build --target wasm32-unknown-unknown` avec injection automatique `{{NOVA_WASM:...}}`. |
| **🌐 Clonage & Refonte Multi-Pages** (`site_cloner.py`) | Capture Chromium réelle d'un site (styles, polices, images locales, méga-menus, sous-pages) et assemblage d'un miroir navigable 100 % compatible CSP sandbox. |
| **🛡️ CyberShield Défensif** (`cyber_shield.py`) | Scanner statique 21+ règles OWASP/CWE + AST Python, audit réseau passif anti-SSRF (DNS/SPF/DMARC/CAA, TLS 1.3, en-têtes HTTP/CSP/CORS), auto-apprentissage permanent des règles de sécurité. |
| **📡 Streaming SRE & Safe-Ops SSH** (`streaming_sre.py`, `ssh_ops.rs`) | Diagnostic lecteur HLS/DASH/HTML5 en Chromium + gestion SSH de serveurs distants (`RO` par défaut, commandes destructrices bloquées, sauvegarde automatique + rollback 1 clic, validation humaine obligatoire). |
| **👁️ Vision & Vidéo → Code** (`vision_engine.py`, `browser_qa.py`) | Analyse d'images de référence ou storyboards vidéo (extraction keyframes) + auto-évaluation visuelle Chromium Desktop & Mobile après chaque génération. |
| **🧩 Plugins WebAssembly** (`wasm-plugins/`) | Exécution de plugins `.wasm` via **Wasmtime** en mémoire pure (zéro WASI, zéro réseau, zéro FS, fuel plafonné) + lint automatique post-patch. |
| **🖥️ Application Desktop Windows v1.5** (`desktop/`) | Client natif **Tauri v2** Studio sombre avec tunnel SSH automatique, synchronisation 3-voies SHA-256 (`sync_guard.rs` : écritures atomiques, garde anti-jonctions, dialogue de conflit), Diffs paresseux, fenêtre Navigateur Nova dédiée et mises à jour signées. |

---

## 🚀 Démarrage rapide (3 minutes)

### Prérequis
- Un serveur Linux (ou WSL2 / macOS / Linux local) avec **Docker Engine** & **Docker Compose v2** (`8 Go RAM` recommandés, `16 Go` si vous activez Ollama local).
- Au moins **une clé API** : [Google Gemini (tier gratuit)](https://aistudio.google.com/) et/ou [OpenRouter](https://openrouter.ai/).

### 1. Cloner le dépôt et initialiser les secrets locaux

```bash
git clone https://github.com/LowtownRP/Nova.git
cd Nova
chmod +x scripts/setup.sh
./scripts/setup.sh
```

Le script `scripts/setup.sh` :
- crée les répertoires `data/` et `workspace/`,
- copie automatiquement les librairies 3D hors-ligne (`three.min.js` et `nova3d.min.js`) dans `data/vendor/`,
- génère votre fichier `.env` local (`chmod 600`) avec des tokens internes aléatoires robustes et affiche votre `UI_ACCESS_TOKEN`.

### 2. Ajouter vos clés LLM dans `.env`

Éditez `.env` et renseignez vos propres clés (aucune clé n'est fournie dans ce dépôt) :

```dotenv
GEMINI_API_KEY=votre_cle_gemini_gratuite
OPENROUTER_API_KEY=votre_cle_openrouter
```

### 3. Lancer la plateforme complète

```bash
docker compose up -d --build
```

Vérifiez que les 9 services sont actifs :

```bash
docker compose ps
```

Ouvrez ensuite **Nova Workbench** dans votre navigateur :
- **En local** : `http://127.0.0.1:3000`
- **Depuis votre PC vers un VPS distant (recommandé)** :
  ```bash
  ssh -L 3000:127.0.0.1:3000 user@VOTRE_SERVEUR
  ```
  puis ouvrez `http://127.0.0.1:3000` et connectez-vous avec le `UI_ACCESS_TOKEN` généré dans votre `.env`.

---

## 💻 Application Desktop Windows (Tauri v2)

Le code source complet de l'application desktop se trouve dans [`desktop/`](desktop/) (documentation complète dans [`desktop/INSTALL_WINDOWS.md`](desktop/INSTALL_WINDOWS.md)).

- **Compiler sous Windows** :
  ```powershell
  cd desktop
  .\build-windows.ps1
  ```
- **Installeur Windows pré-compilé** : disponible sur les Releases de [LowtownRP/nova-desktop](https://github.com/LowtownRP/nova-desktop/releases).

---

## 💰 Routage Multi-Modèles & Maîtrise des Coûts

Nova utilise [`config/litellm_config.yaml`](config/litellm_config.yaml) et [`config/model_tiers.json`](config/model_tiers.json) pour optimiser automatiquement chaque étape :

| Alias Nova | Rôle | Coût | Confidentialité |
|---|---|---|---|
| `nova-fast` / `gemini-free` | Chat rapide, planification, tâches légères | **`$0.00` (Gratuit)** | Standard |
| `coder-free` / `glm-free` / `audit-free` | Fallback gratuit & audit indépendant | **`$0.00` (Gratuit)** | ZDR / Standard |
| `nova-coder` / `glm-flash` | Codeur principal multi-fichiers & polyglotte | **Ultra-bas (`~$0.003–$0.015`/mission)** | **ZDR (`data_collection: deny`)** |
| `coder-open` / `nova-architect` | Précision chirurgicale, 3D, Rust/WASM, SRE | **Maîtrisé (`~$0.015–$0.05`/mission)** | **ZDR (`data_collection: deny`)** |
| `smart-cloud` / `gemini-4` / `gpt-6-pro` | Escalade Frontier ponctuelle (mode manuel ou 1ère passe créative) | Plafonné (`MAX_MISSION_COST_USD`) | **ZDR** |
| `fast-local` / `embed-local` / `vision-local` | Embeddings Qdrant & fallback 100 % local | **`$0.00` (Ollama local)** | **100 % Local** |

> Un **plancher dur OpenRouter** (`OPENROUTER_HARD_FLOOR_USD=0.10`) et un plafond par mission empêchent tout dépassement de budget involontaire.

---

## 📂 Structure complète du projet

```text
Nova/
├── compose.yaml                  # Stack complète Docker Compose (9 services durcis)
├── .env.example                  # Modèle de variables d'environnement (zéro secret)
├── config/
│   ├── litellm_config.yaml       # Routeur multi-modèles & chaînes de fallback ZDR
│   ├── model_tiers.json          # Tarifs, budgets et tiers de confidentialité
│   └── plugins.json              # Configuration des plugins Wasmtime & hooks lint
├── crew-orchestrator/            # Cerveau autonome Python (FastAPI + Playwright + Lightpanda)
│   ├── app.py                    # Orchestrateur missions, checklist dynamique, boucle d'audit
│   ├── universal_agent.py        # Agent natif multi-outils + coupe-circuits anti-boucle
│   ├── autonomous_loop.py        # Diff, contrat de vérité, escalade & formatage audit
│   ├── domain_skills.py          # Playbooks experts (3D/WASM, Web AAA, Sécu, SRE, DevOps)
│   ├── web_quality.py            # Validation statique + Node VM + Lightpanda V8
│   ├── browser_qa.py             # Playtest Chromium Desktop/Mobile + Vision Critic
│   ├── site_cloner.py            # Capture multi-pages Chromium & bundling sandbox
│   ├── cyber_shield.py           # Scanner OWASP/CWE + AST + Audit réseau anti-SSRF
│   ├── streaming_sre.py          # Sondes HLS/DASH & diagnostic lecteur Chromium
│   ├── self_learning.py          # Auto-apprentissage persistant (Redis)
│   ├── vision_engine.py          # Analyse d'images & vidéos de référence
│   ├── nova_support.py           # Commandes locales 0 €, rédaction secrets Chat & compactage schémas
│   ├── nova_context.py           # Compactage contexte Dev (-32 % tokens), racines monorepo & /competences
│   ├── nova_quality.py           # /recette, comptage réel suites de tests & consultation bornée guides officiels
│   ├── nova_delivery.py          # Cadrage Dev, résumés concis (/details) & recette panier Chromium
│   ├── test_web.py               # Suite principale de 152 tests automatisés
│   └── test_nova.py              # Suite de 61 tests (Chat, commandes locales, contexte, qualité & parcours)
├── rust-tools/                   # API outils haute performance & Sandbox hors-ligne (Rust)
│   └── src/                      # main.rs, bin/dev_sandbox.rs, preview.rs, plugins.rs, ssh_ops.rs, security.rs
├── rust-ui/                      # Interface Web Workbench + SSE + PostgreSQL (Rust Axum)
├── desktop/                      # Application Windows Tauri v2 (Nova Desktop v1.5.1)
├── wasm-plugins/                 # Plugin d'audit WebAssembly compilé (Wasmtime, zéro WASI)
├── vendor/                       # Librairies 3D hors-ligne (three.min.js + nova3d.min.js)
├── scripts/                      # setup.sh, nova-vps-target.sh (Safe-Ops SSH), nova-vps-cleanup.sh
└── docs/screenshots/             # Captures d'écran de l'application et des rendus Nova
```

---

## 🧪 Tests & Vérification

La suite automatisée couvre **213 tests Python** (`61` dans `test_nova.py` + `152` dans `test_web.py`), les tests unitaires Rust (`rust-tools`, `rust-ui`, `wasm-plugins`, `nova-client`, `nova-desktop` + `sync_guard.rs`) et les tests Playwright Desktop (`dev-chat.cjs`, `desktop-sync.cjs`) :

```bash
# Tests Python (zéro SyntaxWarning)
python3 -W error::SyntaxWarning -m py_compile crew-orchestrator/*.py

# Tests Rust
(cd rust-tools && cargo test)
(cd rust-ui && cargo test)
```

Consultez [`CONTRIBUTING.md`](CONTRIBUTING.md) pour la commande complète d'exécution des 213 tests et [`SECURITY.md`](SECURITY.md) pour le détail complet du modèle de sécurité.

---

## ⭐ Soutenir le projet

Si **Nova** vous inspire ou vous aide à bâtir votre propre plateforme IA autonome :
- Laissez une **étoile ⭐** en haut à droite du dépôt !
- Ouvrez une **Issue** ou une **Pull Request** pour partager vos idées, playbooks ou outils.

Distribué sous licence **[MIT](LICENSE)** — libre d'utilisation, de modification et d'auto-hébergement.
