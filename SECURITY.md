# Politique de Sécurité — Nova AI Platform

Nova est conçu dès l'origine avec une approche **Defense-in-Depth** pour exécuter un agent de développement autonome sans compromettre l'hôte ni exposer de secrets.

## Garanties d'isolation intégrées

| Couche | Mécanisme de sécurité |
|---|---|
| **Sandbox de compilation (`dev-sandbox`)** | Réseau 100 % hors-ligne (`ai-internal: internal: true`), système de fichiers `read_only: true`, `cap_drop: [ALL]`, `no-new-privileges`, `pids_limit: 256`, CPU/RAM plafonnés. |
| **Preview Web (Navigateur Nova)** | `iframe sandbox="allow-scripts"` avec origine opaque (`null`) et CSP stricte (`connect-src 'none'; form-action 'none'`). Aucune fuite réseau depuis le code généré. |
| **Plugins WebAssembly** | Exécutés via **Wasmtime** en mémoire pure : zéro WASI, zéro réseau, zéro système de fichiers, fuel & RAM strictement bornés. |
| **Protection Secrets & ZDR** | Rédaction automatique des clés API, tokens, mots de passe et clés privées avant tout appel LLM ; routage Zero-Data-Retention (`data_collection: deny`) et détection des fichiers sensibles (`.env`, `*.pem`, `*.key`). |
| **Safe-Ops SSH (VPS distants)** | Cibles déclarées explicitement en lecture seule (`ro`) par défaut, blocage des commandes destructrices et fichiers OS critiques (`/etc/shadow`, `/etc/ssh/sshd_config`, etc.), sauvegarde horodatée automatique + rollback 1 clic, et approbation humaine obligatoire avant toute écriture distante. |
| **Anti-SSRF** | Toutes les sondes réseau (`net_deep_audit`, `stream_probe_media`, `site_cloner`, `web_search`) bloquent strictement `localhost`, `127.0.0.0/8`, RFC1918 (`10/8`, `172.16/12`, `192.168/16`), link-local (`169.254.169.254`) et IPv6 privées. |
| **Interface Web (`rust-ui`)** | Écoute uniquement sur `127.0.0.1:3000` (accès distant via Tunnel SSH chiffré ou Tailscale), authentification par token, rate limiting par IP. |

## Bonnes pratiques de déploiement

1. **Ne publiez jamais votre fichier `.env`** ni le dossier `data/` (qui contient vos bases PostgreSQL/Redis/Qdrant et clés SSH cibles).
2. Utilisez `./scripts/setup.sh` pour générer automatiquement des tokens internes aléatoires robustes.
3. Ne mappez jamais le port `3000` sur `0.0.0.0` sans reverse-proxy HTTPS + authentification forte ; préférez le **Tunnel SSH intégré** dans Nova Desktop.

## Signaler une vulnérabilité

Si vous découvrez une faille de sécurité, merci d'ouvrir une **Security Advisory** privée sur GitHub (`Security → Advisories → Report a vulnerability`) plutôt qu'une issue publique.
