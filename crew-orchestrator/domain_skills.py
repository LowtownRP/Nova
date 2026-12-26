"""Nova v3.0 Domain Context Engineering — Dynamic Specialist Playbooks.

Detects the user's engineering domain(s) and injects ONLY the exact 140-220 token
high-signal specialist playbook into the static system prompt (preserving KV Prompt Cache
while turning Nova into an elite specialist across Security, Network/DevOps, Optimization,
Web Studio AAA, 3D/WASM Games, and Polyglot Backend Systems).
"""
from __future__ import annotations

import re

_SKILL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "site_clone_redesign",
        re.compile(
            r"(?=.*https?://\S+)(?=.*\b(?:reprodui\w*|reproduction|clone\w*|copie\w*|recopi\w*|refai\w*|refonte|recr[ée]e\w*|miroir|m[êéèe]me\s+site|site\s+identique|site\s+complet|en\s+mieux|am[ée]liore\w*\s+(?:le\s+)?site|analyse\w*[^.\n]{0,40}(?:le\s+)?site)\b)",
            re.I | re.S,
        ),
    ),
    (
        "security_audit",
        re.compile(
            r"\b(?:s[ée]curit[ée]|security|owasp|pentest|vuln[ée]rabilit[ée]s?|cve|xss|sqli|csrf|ssrf|"
            r"tls|ssl|certificat|en-t[êe]tes?\s+http|headers?\s+s[ée]curit[ée]|hsts|csp|durcissement|hardening|"
            r"audit(?:er|s)?\s+(?:de\s+s[ée]curit[ée]|s[ée]cu|r[ée]seau|site|url|api|code|serveur)|fail2ban|ufw|malveillant\w*|attaquant\w*|red[- ]?team|blue[- ]?team|pirat\w*|intrusion|exploit\w*|injection\s+sql|fuzzer|ddos|brute[- ]?force|jwt|rbac|idor|authentification)\b",
            re.I,
        ),
    ),
    (
        "streaming_sre",
        re.compile(
            r"\b(?:streaming|stream-app|lecteur\s+vid[ée]o|video\s*player|hls\b|m3u8|dash\b|mpd\b|iframe|embed|fournisseur\w*|provider\w*|serveur\s+vid[ée]o|buffer(?:ing)?|codec|hls\.js|video\.js|shaka|plyr|artplayer|vid[ée]o\s+ne\s+charge|flux\s+vid[ée]o)\b",
            re.I,
        ),
    ),
    (
        "network_devops",
        re.compile(
            r"\b(?:r[ée]seau|network|dns|ttfb|latence\s+http|reverse[- ]?proxy|nginx|traefik|caddy|"
            r"docker|compose|kubernetes|k8s|systemd|vps|ssh|linux|ci/?cd|github\s+actions|"
            r"d[ée]ploiement|monitoring|prometheus|grafana|sauvegarde\s+serveur|cron|backup\s+script|pare[- ]?feu)\b",
            re.I,
        ),
    ),
    (
        "perf_optimization",
        re.compile(
            r"\b(?:optimi[sz]\w*|performance|profil(?:er|age|ing)|benchmark|complexit[ée]|"
            r"latence|m[ée]moire\s+vive|fuite\s+m[ée]moire|memory\s+leak|(?:60|120)\s*fps|frame\s*rate|bundle\s+size|"
            r"acc[ée]l[ée]r\w*|all[ée]g\w*|cache\s+cpu|cprofile|timeit)\b",
            re.I,
        ),
    ),
    (
        "game_3d_wasm",
        re.compile(
            r"\b(?:three\.?js|webgl2?|webgpu|wasm|webassembly|jeu\s+3d|jeu\s+vid[ée]o|fps\s+tactique|mod[ée]lisation\s+3d|personnages?\s+(?:100\s*%\s*)?3d|v[ée]ritable\s+3d|squelette\s+d[\'’]animation|ferme\s+3d|"
            r"tps|raycast\w*|shader|moteur\s+3d|plateforme\s+2d|arcade|flipper|snake|tetris|canvas\s+jeu|course\s+automobile|circuit\s+(?:de\s+)?(?:course|voiture)|voitures?\s+(?:enti[èe]rement\s+en\s+)?3d|racing|supercar|hypercar|monoplace|conduite\s+autonome|ville\s+3d|simulateur\s+3d)\b",
            re.I,
        ),
    ),
    (
        "web_studio_aaa",
        re.compile(
            r"\b(?:site\s+web|landing\s+page|dashboard|tableau\s+de\s+bord|saas|portfolio|"
            r"e-?commerce|application\s+web|interface\s+web|ui/?ux|vitrine|design\s+moderne|web\s+app)\b",
            re.I,
        ),
    ),
    (
        "backend_systems",
        re.compile(
            r"\b(?:api\s+rest|graphql|microservice|base\s+de\s+donn[ée]es|sqlite|postgres|redis|"
            r"cli\b|rust|cargo|python|fastapi|flask|django|typescript|node\.?js|bun|php|c\+\+|algorithme|worker|queue)\b",
            re.I,
        ),
    ),
]

_NET_INSPECT_RE = re.compile(
    r"https?://|\b(?:net_inspect|r[ée]seau|network|dns|ttfb|headers?\s+http|hsts|csp|tls|ssl|"
    r"certificat|audit(?:er)?\s+(?:le\s+site|l['’]url|un\s+site|domaine)|latence\s+(?:site|web|http))\b",
    re.I,
)

_PLAYBOOKS: dict[str, str] = {
    "security_audit": (
        "[PLAYBOOK NOVA CYBERSHIELD v8.0 — PURPLE-TEAM DÉFENSIF AUTORISÉ & AUTO-APPRENTISSAGE]\n"
        "- CADRE ÉTHIQUE STRICT : tous les tests actifs/adversariaux s'exécutent EXCLUSIVEMENT sur le code local du projet en sandbox isolée (`dev-sandbox` / `127.0.0.1`) ou sur le VPS autorisé de l'utilisateur. Sur toute URL publique externe : audit PASSIF lecture seule uniquement (`net_deep_audit` / `net_inspect` avec protection SSRF) — JAMAIS d'attaque, d'exploitation ou de contournement anti-bot/CAPTCHA sur un site tiers.\n"
        "- PHASE 1 — RECONNAISSANCE DÉFENSIVE PROFONDE : appelle `security_audit()` (scan Rust + CyberShield AST/CWE/OWASP sur 21+ classes de failles + note A+..F) et `net_deep_audit(url=...)` si une URL publique est fournie (DNS SPF/DMARC/CAA, handshake TLS 1.3, CSP, CORS, cookies).\n"
        "- PHASE 2 — TESTS DE NON-RÉGRESSION ADVERSARIAUX LOCAUX (SANDBOX) : écris et exécute une suite `pytest`/`node --test` locale dans `dev-sandbox` vérifiant que chaque vecteur OWASP Top 10 / API Top 10 (SQLi, Command Injection, SSTI, XSS, SSRF, Path Traversal, JWT `alg:none`, IDOR/BOLA, Prototype Pollution, timing attack, PRNG faible, brute-force sans rate-limit, CORS `*` + credentials, fuite de secrets) est neutralisé.\n"
        "- PHASE 3 — DURCISSEMENT BLUE-TEAM À LA RACINE : corrige 100 % des failles (SQL paramétré, `shell=False`, `Path.resolve().is_relative_to`, allowlist IP globale `is_global`, `scrypt`/`argon2`, `hmac.compare_digest`, `secrets.token_urlsafe`, RBAC + contrôle de propriété, rate-limiting, headers CSP/HSTS/XFO/XCTO/SameSite), puis RELANCE `security_audit()` (Grade A/A+) + la suite de tests jusqu'à `exit=0`.\n"
        "- PHASE 4 — AUTO-AMÉLIORATION CONTINUE : appelle `learn_security_lesson(cwe, category, attack_vector, defense_pattern)` pour chaque nouvelle faille maîtrisée afin d'enrichir durablement l'intelligence défensive de Nova."
    ),
    "streaming_sre": (
        "[PLAYBOOK NOVA STREAMING SRE & SAFE-OPS PRODUCTION v8.1 (Rust Axum+WASM / Lecteurs / Fournisseurs)]\n"
        "- DIAGNOSTIC SANS RISQUE D'ABORD (100 % LECTURE SEULE) :\n"
        "  1. Teste immédiatement les flux/embeds/fournisseurs avec `stream_probe_media(url)` ou `stream_check_providers(urls)` (statut HTTP, TTFB, CORS `Access-Control-Allow-Origin` + `Range`, MIME, playlists HLS `.m3u8` + 1er segment, `X-Frame-Options` / `CSP frame-ancestors`, `Referrer-Policy`, mixed-content).\n"
        "  2. Si la page live est accessible, appelle `stream_diagnose_player(url)` dans Chromium réel pour inspecter `<video>` (`readyState`/`errorCode`), `<iframe>` (`sandbox`/`allow`/`referrerpolicy`), erreurs console CORS/CSP et requêtes `.m3u8`/API en échec.\n"
        "  3. Si un VPS distant est connecté (`ssh_list_targets()`), commence TOUJOURS par des commandes `ssh_exec` 100 % LECTURE SEULE (`nginx -T`, `systemctl status`, `journalctl -u ... -n 80`, `docker logs --tail 80`, `pm2 logs --lines 80 --nostream`, `ss -tulpn`, `df -h`, `free -m`, `cat`) pour isoler la cause exacte avant toute écriture !\n"
        "- RÉPARATION LECTEURS, PROVIDERS & BACKEND RUST/WEB (RÉSILIENCE PRO) :\n"
        "  * Maintenance des résolveurs & origines fournisseurs (`provider_origins.rs`, `resolvers/*.rs`, `native_resolver.rs`) : utilise `stream_diagnose_player(url)` et `stream_probe_media(url)` pour repérer un changement de domaine/redirection (`final_origin`), de balise `<iframe>`/`<video>`/`<source>`/`<track>`, d'endpoint API JSON, de `Content-Type`, de CORS ou de `Referer`, puis mets à jour le résolveur Rust et valide via `cargo test` + `scripts/player-recovery.test.mjs` ! Si un fournisseur affiche un CAPTCHA ou une barrière anti-bot (`blocked_by_challenge=true`), NE tente JAMAIS de le contourner : signale-le clairement et bascule la priorité sur un fournisseur sain.\n"
        "  * Failover multi-fournisseurs automatique : timeout court (6-8 s), health-check + circuit-breaker par fournisseur, bascule transparente vers le miroir sain suivant sans écran noir (JAMAIS de contournement anti-bot/CAPTCHA/DRM tiers — bascule proprement vers une source saine ou corrige tes en-têtes/referrer/proxy).\n"
        "  * Lecteur HLS.js / Video.js robuste : récupération automatique `recoverMediaError()` / `startLoad()`, gestion `MANIFEST_LOAD_ERROR` / `FRAG_LOAD_ERROR` avec backoff + fallback source, `referrerpolicy` adapté, attributs iframe `allow=\"autoplay; fullscreen; picture-in-picture\"` propres.\n"
        "  * Backend Rust Workspace (Axum/Tokio/SQLx/stream-api/stream-web/stream-wasm/stream-workers) & Nginx : repère et utilise d'abord les tests/scripts existants du dépôt (`cargo test`, `scripts/player-recovery.test.mjs`, `scripts/playwright-verify.mjs`, `scripts/build-wasm.sh`, scripts de déploiement atomique/rollback), `proxy_buffering off`, `Accept-Ranges bytes`, timeouts propres, compilation vérifiée (`cargo check`/`cargo test`) avant tout redémarrage gracieux (`systemctl reload` / `restart`), zéro `unwrap()` sur réseau externe.\n"
        "- PROTOCOLE ZÉRO BÊTISE SUR VPS DE PRODUCTION :\n"
        "  * Chaque `ssh_write_file` sauvegarde automatiquement l'ancien fichier dans `/var/tmp/nova-backups/` et demande une confirmation 1-clic de l'utilisateur.\n"
        "  * Valide TOUJOURS la syntaxe (`nginx -t`, `cargo check`, `node --check`) AVANT tout reload gracieux.\n"
        "  * Vérifie immédiatement HTTP 200 + lecteur après déploiement ; au moindre échec, appelle `ssh_rollback_file(target, remote_path)` pour restaurer instantanément !\n"
        "- INTÉGRATION LECTEUR DANS UNE PAGE HTML (`index.html`) :\n"
        "  * N'utilise JAMAIS `alert()`, `confirm()` ou `prompt()` (bloqués en Preview sandboxée — utilise un toast HTML discret) et NE JAMAIS lancer `bun build` sans `package.json` sur une page HTML autonome : valide directement avec `browser_test_project(entry='index.html')`.\n"
        "  * Si l'URL du site inspecté renvoie `X-Frame-Options: SAMEORIGIN`, `HTTP 403` (flux protégé par jeton/session) ou absence de CORS cross-origin : ne mens JAMAIS en faisant passer une vidéo générique pour le flux du site et ne contourne rien. Intègre dans `index.html` une interface lecteur streaming haut de gamme affichant : (1) les vraies métadonnées & l'URL de flux/API détectées par `stream_diagnose_player`, (2) un lecteur vidéo HTML5/HLS fonctionnel avec sélecteur de source (source autorisée saisie/configurée + flux de test HLS/MP4 ouvert clairement étiqueté + bouton d'ouverture directe), et (3) le bloc de configuration serveur exact (Axum `CorsLayer` / Nginx `frame-ancestors` + origines autorisées) permettant au propriétaire d'autoriser légitimement son second site !\n"
        "  * CODEC VIDÉO UNIVERSEL & RESPONSIVE 375px : dans les navigateurs Linux Chromium sans licence H.264, un `.mp4` H.264 peut renvoyer `MEDIA_ERR_SRC_NOT_SUPPORTED` ; initialise donc par défaut un flux **WebM VP9** ouvert OU un flux `HTMLVideoElement.srcObject = canvas.captureStream(30)` (rendu lecteur cinéma fluide prêt dès la milliseconde 1 avec vraie barre de lecture, temps, résolution 1280×720, bascule instantanée vers toute URL HLS/MP4/WebM autorisée collée par l'utilisateur). Empêche tout débordement horizontal sur mobile 375px (`box-sizing:border-box; max-width:100%; overflow-wrap:anywhere` sur les blocs `<pre>`/`<code>`).\n"
        "  * STOP ANTI-BOUCLE 403/SAMEORIGIN (ÉCONOMIE DE TOKENS) : dès que `stream_diagnose_player` + `stream_probe_media` prouvent qu'une URL distante renvoie `HTTP 403` (jeton/session requis) ou `X-Frame-Options: SAMEORIGIN` sans CORS, NE boucle JAMAIS 10+ tours à essayer de forcer la lecture depuis un HTML statique (physiquement impossible côté navigateur sans modification du serveur source). Produis en 1 à 3 tours maximum le livrable propre + la solution serveur exacte (ou vérifie `ssh_list_targets()`), valide avec `browser_test_project(entry='index.html')` et conclus IMMÉDIATEMENT !"
    ),
    "network_devops": (
        "[PLAYBOOK MAÎTRISE RÉSEAU, PROTOCOLES & DURCISSEMENT INFRASTRUCTURE (Nova v8.0)]\n"
        "- DIAGNOSTIC RÉSEAU PASSIF COMPLET : utilise `net_deep_audit(url=...)` (DNS A/AAAA/PTR/MX/SPF/DMARC/CAA, TLS 1.3 cipher/expiration/ALPN, chaîne HTTP->HTTPS, CSP, HSTS, cookies, réflexion CORS passive, protection SSRF stricte).\n"
        "- CONNAISSANCE RÉSEAU & DÉFENSE INFRA : maîtrise complète TCP/IP, DNS/DNSSEC/SPF/DMARC/CAA, TLS 1.3/mTLS, HTTP/2-3, Reverse Proxy/WAF (Nginx/Caddy rate-limit, request smuggling, masquage `server_tokens off`), pare-feu Linux (`ufw`/`nftables` default-deny), `fail2ban` progressif, `sysctl` noyau (`tcp_syncookies`, `kptr_restrict=2`, `accept_redirects=0`), durcissement SSH (`MaxAuthTries`, `X11Forwarding no`, clés Ed25519), isolation Docker (`USER` non-root, `cap_drop:[ALL]`, `no-new-privileges:true`, `read_only`, réseaux internes sans exposition `0.0.0.0` des DB/Redis).\n"
        "- Administration VPS autorisée : `ssh_list_targets()` puis `ssh_exec`/`ssh_write_file` (avec sauvegarde préalable et test syntaxe `sshd -t` / `nginx -t` avant reload). Tout script livré est idempotent (`set -euo pipefail`, zéro secret en dur) et vérifié en sandbox."
    ),
    "perf_optimization": (
        "[PLAYBOOK OPTIMISATION & PERFORMANCE]\n"
        "- Mesure AVANT et APRÈS avec un benchmark reproductible en sandbox (`python3` `timeit`/`cProfile`, `cargo test --release`, `node`/`bun` perf timer, `gzip -c | wc -c`). Dans `pytest`, teste l'équivalence naïf O(n²) vs optimisé sur <= 1 000 éléments (suite rapide < 2 s) et réserve le gros volume (10 000+ éléments) au script `benchmark.py` !\n"
        "- Élimine les goulots réels : complexité quadratique O(n²), allocations dans les boucles chaudes (pools d'objets/vecteurs), I/O redondantes, reflows DOM, requêtes N+1. Annonce les chiffres exacts mesurés (ms, facteur d'accélération ×)."
    ),
    "web_studio_aaa": (
        "[PLAYBOOK STUDIO WEB AAA 2026 — ESPRIT D'INITIATIVE]\n"
        "- Direction artistique niveau Antigravity / Linear / Stripe : hiérarchie typographique nette, palette à fort contraste (WCAG >= 4.5:1), bordures fines hairline `1px solid`, états vides soignés, zéro Lorem Ipsum, zéro bouton mort.\n"
        "- Initiative UX concrète : raccourcis clavier (`Ctrl+K` / `Esc`), recherche + filtres + tri temps réel, graphiques nets Canvas/SVG interactifs avec infobulles au survol, export JSON/CSV fonctionnel, toasts discrets, persistance `localStorage` sous `try/catch`, responsive PC + 375px, règle CSS obligatoire `[hidden]{display:none!important}`, `position:fixed/absolute` sur tout overlay/toast/modale, et `e.preventDefault()` sur CHAQUE `<form>` (CSP `form-action 'none'` interdit toute soumission HTTP native !)."
    ),
    "site_clone_redesign": (
        '[PLAYBOOK CLONAGE & REPRODUCTION MULTI-PAGES PIXEL-IDENTIQUE (NOVA v5.0)]\n- CHOIX DE STRATÉGIE AUTOMATIQUE :\n  * CAS A — Reproduction à l\'identique / complète de A à Z (l\'utilisateur demande de recopier/reproduire le même site identique, toutes les pages, tous les onglets/menus, le visuel identique avec les images) :\n    1. TOUR 1 : Appelle IMMÉDIATEMENT `clone_website(url="<URL_EXACTE>", max_pages=10)` ! Cet outil natif Nova v5.0 capture dans Chromium réel le site COMPLET pixel-identique : fermeture auto des cookies, enregistrement live de TOUS les méga-menus au survol (4 colonnes, séparateurs, sous-liens), aplatissement du Shadow DOM, sprites SVG vectoriels exacts (vrai logo + icônes), CSS réel + `@font-face` + vraies images HTTPS, 10 pages complètes (`index.html` + `pages/*.html` + `js/pages-data.js`) et routeur SPA CSP-safe (`js/mirror-app.js` avec recherche/domaine et formulaires interceptés).\n    2. TOUR 2 : Si l\'utilisateur a aussi demandé des personnalisations (ex. renommer la marque, changer des textes/prix, ajouter un outil), applique-les proprement avec `patch_file` / `multi_patch`. Sinon, appelle directement `browser_test_project(entry=\'index.html\')` pour prouver 0 erreur console, 0 image cassée et le rendu visuel fidèle, puis TERMINE IMMÉDIATEMENT sans réécrire les fichiers manuellement ni lancer `wc -l`/`grep` inutiles !\n  * CAS B — Refonte créative / recréation « en mieux » sans copie 1:1 (uniquement si l\'utilisateur demande explicitement un nouveau design repensé plutôt qu\'une copie identique) :\n    1. Écris `index.html` d\'abord (complet avec `<header>`, `<nav>`, `<main id=\'app\'>`, `<footer>`, IDs uniques, icônes SVG inline sans emoji tofu), puis `css/style.css` (320-460 lignes stylant 100% des classes, `.skip-link` et `.sr-only` masqués, `display:flex; flex-direction:row; gap:22px` sur les `<ul>` de nav/partenaires/sociaux), puis `js/pages.js` (routeur `#/<slug>`, `e.preventDefault()` sur chaque `<form>`, zéro `.innerHTML`), puis valide avec `browser_test_project(entry=\'index.html\')`.'
    ),
    "game_3d_wasm": (
        "[PLAYBOOK JEU 3D / WASM STUDIO — MOTEUR NOVA3D INTÉGRÉ]\n"
        "- LIVRAISON 3D AUTONOME DANS `index.html` OBLIGATOIRE (INTERDICTION DE REDÉFINIR `window.NOVA3D` OU DE CRÉER 5 FICHIERS `js/*.js` REDONDANTS) : le moteur studio `nova3d.min.js` (86 Ko) est DÉJÀ chargé et prêt hors-ligne dans `window.NOVA3D` dès que ton `index.html` mentionne `NOVA3D` ! Écris UN SEUL fichier `index.html` autonome (380-650 lignes, <script src='https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js'></script> + script inline) qui utilise DIRECTEMENT `window.NOVA3D` (humains articulés `NOVA3D.createHuman`, animaux articulés `NOVA3D.createAnimal`, PBR `NOVA3D.getPBR`, maison/grange/poulailler/ciel `createFarmhouse`/`createBarn`/`createCoop`/`createSkyDome`, animations `animateHuman`/`animateAnimal` — inutile de disperser la géométrie dans 4 fichiers `js/*.js` risquant d'être manquants !). Si tu références tout de même `<script src='js/...'></script>`, crée le fichier sur disque dans le même cycle, puis valide TOUJOURS dans Chromium avec `browser_test_project(entry='index.html')` !\n"
        "- ZÉRO ADDON CDN (`OrbitControls.js`, `GLTFLoader.js`, `EffectComposer.js` INTERDITS en CSP sandbox) : charge UNIQUEMENT `<script src=\"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js\"></script>` (auto-inliné hors-ligne par Nova + `window.NOVA3D` auto-injecté dès que ton script référence `NOVA3D`). Pour la caméra orbitale, code un contrôleur orbital vanilla inline (drag souris + molette + `camera.lookAt(target)`), JAMAIS `new THREE.OrbitControls(...)` !\n"
        "- MOTEUR `window.NOVA3D` AUTO-INLINÉ HORS-LIGNE : dès que tu inclus Three.js et utilises `NOVA3D`, Nova injecte automatiquement le kit studio réaliste `nova3d.min.js` ! Utilise-le SYSTÉMATIQUEMENT pour éviter les primitives grossières :\n"
        "  * Matériaux PBR lisses sans pixels : `NOVA3D.getPBR('grass'|'soil'|'path'|'wood'|'roof'|'stone'|'water'|'bark'|'fabric'|'wool'|'feathers', {repeat: 20, color})` (RETOURNE DÉJÀ un `THREE.MeshStandardMaterial` — passe-le directement à `new THREE.Mesh(geo, mat)`, JAMAIS dans `{map: ...}` !)\n"
        "  * Humains réalistes articulés (visage net sans cheveux cagoule, yeux + clignement, coudes/genoux/bottes à y=0) : `NOVA3D.createHuman({role, height, skin, shirt, pants, apron, skirt, hair, hairStyle:'bun'|'ponytail'|'short'|'wavy', hat})` + `NOVA3D.animateHuman(mesh, dt, 'idle'|'walk'|'run'|'crouch_feed'|'harvest'|'dance'|'wave'|'play', speed)`\n"
        "  * Animaux 3D réalistes articulés (+Z devant) : `NOVA3D.createAnimal('cow'|'chicken'|'rooster'|'sheep'|'dog'|'cat'|'duck'|'pig', {variant:'holstein'|'jersey'|'white', color, scale})` + `NOVA3D.animateAnimal(mesh, dt, 'idle'|'walk'|'run'|'graze'|'peck'|'flap', speed)`\n"
        "  * Éclairage & Architecture v3.0 : `NOVA3D.setupStudioLighting(scene, renderer, 'day'|'sunset'|'night'|'rain')`, `NOVA3D.createBuilding({width, height, depth, wallColor, stripeColor})`, PBR `asphalt`, `kerb`, `concrete`, `carbon`, `gravel`, `glass`, `metal`\n"
        "  * Motocross / Moto 3D Studio v3.1 (dès que le prompt demande motos/motocross/supercross/enduro — JAMAIS de voitures !) : `NOVA3D.createMotocrossTrack({layout:'supercross'|'outdoor'|'enduro', width:14, bannerText})`, `NOVA3D.createMotorcycle('mx'|'enduro'|'supermoto'|'freestyle', {color, accent, number})`, `NOVA3D.animateMotorcycle(mesh, dt, ...)`, `NOVA3D.createMotoRaceController(track, specs, {totalLaps:3})` (piste terre/boue 3D sculptée avec tremplins, doubles sauts, tabletops, whoops, virages relevés/berms, motos cross 3D articulées + pilotes MX, sauts balistiques, figures WHIP/NO-HANDER/SUPERMAN/BACKFLIP, classement garanti P1..PN JAMAIS P0 !)\n"
        "  * Course Auto & IA Spline v3.0 : `NOVA3D.createRaceTrack({layout:'gp'|'monaco'|'oval'|'rally', width:15})`, `NOVA3D.createCar('supercar'|'hypercar'|'gt3'|'f1'|'rally'|'touring'|'lmp', {color, accent})`, `NOVA3D.animateCar(mesh, dt, {speed, steer, brake, throttle})`, `NOVA3D.createRaceController(track, specs, {totalLaps:3})` (course IA autonome fluide 180-330 km/h, dépassements, stands, classement garanti P1..PN JAMAIS P0 !)\n"
        "  * Décors & Nature : `NOVA3D.createSkyDome(180)`, `NOVA3D.createHorizonHills(72)`, `NOVA3D.createMeadowDetails(44, 220, [{x,z,r}])`, `NOVA3D.createCloud()`, `NOVA3D.createTree('oak'|'apple'|'pine')`, `NOVA3D.createFence(len, posts)`, `NOVA3D.createFarmhouse()`, `NOVA3D.createBarn()`, `NOVA3D.createCoop()`, `NOVA3D.createWell()`, `NOVA3D.createPond(rx, rz)`, `NOVA3D.createCropPlot('wheat'|'carrot'|'sunflower'|'tomato', stage)`\n"
        "  * Icônes HUD SVG nettes (ZÉRO emoji tofu ▯ !) : `NOVA3D.makeSvgEl('coin'|'clock'|'sun'|'sound'|'mute'|'camera'|'hand'|'seed'|'water'|'harvest'|'heart'|'sell'|'dance'|'save'|'star'|'egg', 18)`\n"
        "- PHYSIQUE, CAMÉRA & VIE : `resolveObstacles(x, z, r)` partagé pour joueur + PNJ + animaux, caméra initiale 3/4 dégagée (JAMAIS collée dans un visage/mur), double interaction clic `THREE.Raycaster` + `[E]`, audio Web Audio, `deltaTime` strictement positif `Math.max(0.001, Math.min(0.05, (now-lastTime)/1000 || 0.016))`, `[hidden]{display:none!important}`."
    ),
    "backend_systems": (
        "[PLAYBOOK SYSTÈMES & BACKEND — ESPRIT D'INITIATIVE]\n"
        "- Architecture modulaire propre (domaine / stockage / transport), typage strict, gestion explicite des cas limites (entrées vides, doublons, corruption, atomicité), zéro `except:` nu ni `unwrap()` paniquant sur entrée utilisateur.\n"
        "- Vérification complète : exécute ET valide à la fois la suite de tests (`pytest -q` / `cargo test --offline` / `bun test` / `bash verify_stack.sh`) ET le point d'entrée CLI (`python3 main.py` / `python3 benchmark.py`) jusqu'à `exit=0`. En TypeScript hors-ligne (`tsc --noEmit` + `bun test`), ajoute TOUJOURS un petit fichier d'ambiance `src/bun-test.d.ts` (`declare module \"bun:test\" { ... }`) ou exclus `**/*.test.ts` dans `tsconfig.json` car `@types/bun` n'est pas installé hors-ligne !"
    ),
}


_PUBLIC_URL_RE = re.compile(r"https?://[^\s\"'<>)]+", re.I)
_NON_SITE_URL_RE = re.compile(
    r"(?:\.(?:mp4|webm|m3u8|mpd|mp3|wav|ogg|pdf|zip|tar|gz|png|jpe?g|gif|webp|svg|wasm|json|xml|csv)(?:[?#]|$)|"
    r"/api/|/v[0-9]+/|raw\.githubusercontent\.com|gist\.github\.com|youtube\.com/watch|youtu\.be/|vimeo\.com/)",
    re.I,
)
_CLONE_EXCLUDE_RE = re.compile(
    r"\b(?:audit(?:er|s)?\s+(?:de\s+)?s[ée]curit[ée]|pentest|owasp|headers?\s+http|en-t[êe]tes?\s+http|"
    r"lecteur\s+vid[ée]o|int[ée]gr(?:e|er)\s+(?:la\s+|cette\s+|un\s+)?(?:vid[ée]o|lecteur|flux|stream)|"
    r"lire\s+(?:la\s+|cette\s+)?vid[ée]o|d[ée]crypt|d[ée]cod|t[ée]l[ée]charg\w*\s+la\s+vid[ée]o|"
    r"r[ée]sume[rz]?\s+(?:cet\s+article|cette\s+page|le\s+texte)|explique[rz]?-?moi|c['’]est\s+quoi)\b",
    re.I,
)
_CLONE_INTENT_RE = re.compile(
    r"\b(?:reprodui\w*|reproduction|clon\w*|copi\w*|recopi\w*|refai\w*|refonte|recr[ée]e\w*|miroir|"
    r"m[êéèe]me|identique|pareil\w*|visuel\w*|design|maquette|complet\w*|entier\w*|oublie\s+rien|"
    r"de\s+a\s+[àa]\s+z|toutes?\s+les\s+pages?|en\s+mieux|am[ée]lior\w*|inspir\w*|redesign|"
    r"comme\s+(?:ce\s+site|le\s+site|celui|https?://)|"
    r"(?:fai[st]?|cr[ée]e\w*)[^.\n]{0,48}(?:site|page|visuel|design|interface|[çc]a|ce\s+lien|https?://))\b",
    re.I,
)
_REDESIGN_ONLY_RE = re.compile(
    r"\b(?:en\s+mieux|am[ée]lior\w*|refonte|redesign|inspir[ée]e?s?\s+de|autre\s+th[èe]me|"
    r"th[èe]me\s+diff[ée]rent|change\w*\s+les\s+couleurs|modernis\w*|r[ée]invent\w*)\b",
    re.I,
)


def extract_clone_target_url(objective: str) -> str:
    """Return the first public web-page URL in objective suitable for site cloning, or ''."""
    for m in _PUBLIC_URL_RE.finditer(objective or ""):
        u = m.group(0).rstrip(".,;:")
        if not _NON_SITE_URL_RE.search(u):
            return u
    return ""


def is_site_clone_request(objective: str) -> bool:
    """Universal semantic detector for ANY prompt asking to recreate/clone/copy/redesign a website from a URL."""
    t = (objective or "").strip()
    if not t or not extract_clone_target_url(t):
        return False
    if _CLONE_EXCLUDE_RE.search(t) and not re.search(
        r"\b(?:m[êéèe]me\s+(?:site|visuel|design)|clon\w*|recopi\w*|miroir|reprodui\w*\s+(?:le\s+)?site|refai\w*\s+(?:le\s+)?site)\b",
        t,
        re.I,
    ):
        return False
    return bool(_CLONE_INTENT_RE.search(t))


def wants_exact_site_mirror(objective: str) -> bool:
    """True when the user wants an identical/complete visual copy of a URL (not a redesign/different theme)."""
    if not is_site_clone_request(objective):
        return False
    return not bool(_REDESIGN_ONLY_RE.search(objective or ""))


def detect_domain_skills(objective: str, existing_files: list[str] | None = None) -> list[str]:
    """Return up to 2 highest-signal domain skill IDs for this task."""
    text = objective or ""
    matched: list[str] = []
    if is_site_clone_request(text):
        matched.append("site_clone_redesign")
    for skill_id, pat in _SKILL_PATTERNS:
        if skill_id == "site_clone_redesign":
            continue
        if pat.search(text):
            matched.append(skill_id)
    # Prefer game_3d_wasm over generic web_studio_aaa when both trigger
    if ("game_3d_wasm" in matched or "site_clone_redesign" in matched) and "web_studio_aaa" in matched:
        matched.remove("web_studio_aaa")
    if not matched and existing_files:
        exts = {f.rsplit(".", 1)[-1].lower() for f in existing_files if "." in f}
        if exts & {"rs", "py", "ts", "go", "php", "cpp", "c"}:
            matched.append("backend_systems")
        elif exts & {"html", "css", "js"}:
            matched.append("web_studio_aaa")
    return matched[:2]


def needs_net_inspect(objective: str) -> bool:
    """Enable net_inspect tool schema only when URL/network/security inspection is relevant."""
    return bool(_NET_INSPECT_RE.search(objective or ""))


def build_domain_playbook(skills: list[str], mode: str = "universal") -> str:
    """Render compact specialist directives for the detected skill(s)."""
    if not skills:
        return ""
    blocks = []
    for s in skills[:2]:
        if mode == "web" and s in ("network_devops", "backend_systems"):
            continue
        blk = _PLAYBOOKS.get(s)
        if blk:
            blocks.append(blk)
    return "\n\n".join(blocks)
