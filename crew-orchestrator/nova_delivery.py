"""Local Dev briefs, checks and progress. No model calls, filesystem or user-defined targets."""
from __future__ import annotations

from dataclasses import dataclass
import re
from nova_support import fold
import nova_quality as quality


SHOP = re.compile(r"\b(?:e[ -]?commerce|site (?:de |de e-)?commerce|boutique(?: en ligne)?|site marchand|magasin en ligne|online store|webshop|site de vente|site pour vendre)\b")
VISUAL = re.compile(r"\b(?:site|page web|siteweb|landing page|site vitrine|portfolio|site internet|web page)\b")
BUILD = re.compile(r"\b(?:fais|faite?s|cree[rz]?|concois|genere[rz]?|developpe[rz]?|fabrique|construi[st]|imagine|je (?:veux|voudrais|souhaite)|j.aimerais|build|create|make|conception|creation|nouve(?:au|lle)|il me faut)\b")
TARGETED = re.compile(r"\b(?:corrig\w*|debog\w*|erreur|regression|repar\w*|modifi\w*|ajout\w*|ameliore\w*|change\w*|remplace\w*|supprim\w*|optimis\w*|refactor\w*|debug|fix|continue|reprends?|garde|conserve|existant\w*)\b")
STACK = re.compile(r"\b(?:api|back[ -]?end|full[ -]?stack|serveur|sql\w*|php|django|flask|python|rust|node\w*|react|vue\.?js|angular|svelte|nuxt|next\w*|vite|express|docker|base de donnees|stripe|paypal|cms|wordpress|shopify|woocommerce|typescript|android|ios|flutter|authentification|comptes? clients?|paiements? reels?|production|deploiement)\b")
SCOPED = re.compile(r"\b(?:sauf|sans|seulement|juste|uniquement|limite\w*|aucun\w*|ne\s+\w+\s+pas|pas de|exclu\w*|no|only|without|maquette|vitrine|logo|banniere|modele de donnees|partie|module|composant|page d.accueil|landing|design seul|prototype|statique|catalogue seul|inspire|reprodui\w*|clone\w*)\b")
PROFILES = (
    ("shop", SHOP, "la boutique", "Découvrir les produits, filtrer, consulter le détail, modifier le panier et vérifier le total avant une commande de démonstration clairement signalée. Prévoir les résultats vides et le retour au catalogue."),
    ("booking", re.compile(r"\b(?:reservation\w*|booking|rendez[ -]?vous|creneaux?|agenda)\b"), "les réservations", "Choisir un service et un créneau disponible, saisir le strict nécessaire, vérifier puis confirmer ou annuler. Gérer les conflits et les dates passées."),
    ("food", re.compile(r"\b(?:restaurant|resto|pizzeria|cafe|boulangerie|traiteur)\b"), "le site de restauration", "Rendre la carte, les tarifs, les horaires et le contact faciles à trouver sur téléphone. Distinguer les données d’exemple et les informations fournies."),
    ("portfolio", re.compile(r"\b(?:portfolio|book photo|galerie|cv en ligne)\b"), "le portfolio", "Montrer les projets par leur résultat, avec vue détaillée et accès au contact. Ne pas inventer de clients ni de témoignages."),
    ("dashboard", re.compile(r"\b(?:tableau de bord|dashboard|statistiques|reporting|crm|gestion de\w*)\b"), "le tableau de bord", "Relier les indicateurs aux mêmes données que les détails. Filtres réversibles, état vide et vérification des agrégats."),
    ("api", re.compile(r"\b(?:api|back[ -]?end|microservice\w*|serveur|webhook)\b"), "le service", "Définir entrées, sorties et erreurs. Valider les données et les droits côté serveur. Tester succès, entrée invalide et accès refusé sur données fictives."),
    ("game", re.compile(r"\b(?:jeu|game|arcade|plateformer)\b"), "le jeu", "Une boucle jouable avec objectif lisible, commandes, progression, fin et redémarrage sans état résiduel. Retester la seconde partie."),
    ("cli", re.compile(r"\b(?:script|cli|csv|automatis\w*|converti\w*|extract\w*|import\w*|traitement de fichiers)\b"), "l’outil", "Entrées et sorties explicites, exemple minimal, diagnostic lisible. Vérifier un cas normal, un fichier vide ou invalide et la préservation des originaux."),
    ("web", VISUAL, "le site", "Organiser la découverte, la décision et l’action principale. Navigation utile, contenu concret propre au sujet, retour facile et liens testés."),
    ("app", re.compile(r"\b(?:appli\w*|app|logiciel|interface|outil)\b"), "l’application", "Construire le parcours principal complet. Prévoir premier démarrage, validation, retour et reprise sans perte de données."),
)
SHOP_FLOW = (
    "Pour la recette locale, ajoute data-nova=\"add\" sur chaque bouton d’ajout accessible depuis le catalogue, "
    "data-nova=\"count\" sur le compteur visible (nombre entier seul, 0 au départ), "
    "data-nova=\"cart\" sur le bouton d’ouverture, data-nova=\"total\" sur le montant visible, "
    "data-nova=\"remove\" sur le bouton de suppression de ligne. L’ajout ouvre le panier ou laisse le bouton disponible. "
    "Vider le panier remet le compteur à zéro. Aucun paiement, envoi ni donnée personnelle réels."
)


def new_web_request(text, files):
    s = fold(text or "")
    if len(s)>750 or TARGETED.search(s) or STACK.search(s) or re.search(r"https?://|\b(?:audit|analyse|plan|explique|conseille|aide|strategie|texte|article|schema|architecture|documentation|bilan|script|robot|extension|plugin|test\w*|logo|jeu|outil|compar\w*)\b",s):
        return False
    if any(p.lower().endswith((".html",".css",".js",".ts",".tsx",".jsx",".py",".php",".rs",".go",".vue",".java",".cs","package.json","cargo.toml")) for p in files):
        return False
    return bool((SHOP.search(s) or VISUAL.search(s)) and (BUILD.search(s) or re.match(r"^(?:(?:un|une|mon|ma) )?(?:site|boutique|e[ -]?commerce|portfolio)\b",s)))


@dataclass(frozen=True)
class Brief:
    prompt: str
    intro: str
    journey: str = ""
    creation: bool = False


def brief(text, files, kind, mode, history=()):
    s = fold(text or "")
    if mode=="plan" or kind=="plan_only":
        return Brief("Lecture seule. Distingue faits observés, hypothèses et propositions. Aucune écriture ni exécution modifiante.",
                     "Je vais examiner l’existant en lecture seule et te proposer les prochaines étapes.")
    if quality.FAIR.search(s):
        return Brief("Équité et règles du jeu côté serveur uniquement. Préserve les contraintes du projet, aucune surveillance du poste. "
                     "Utilise des événements de jeu fictifs et mesure les faux positifs avant toute conclusion.",
                     "Je vais vérifier les règles du jeu sur des cas simulés, y compris les retards réseau et les reconnexions.")
    if re.search(r"\b(?:audit|securite|cyber\w*|intrusion|durcissement|hacking|pentest|malveillant\w*)\b",s):
        return Brief("Défense uniquement. Vérifie les contrôles attendus à l’aide de tests locaux sur données fictives et de journaux anonymisés. N’introduis pas de faille. Distingue anomalies et preuves.",
                     "Je vais vérifier les protections attendues et distinguer les constats des points à confirmer.")
    if TARGETED.search(s) or ("http://" in s or "https://" in s) or (files and not BUILD.search(s)):
        return Brief("Priorité au changement demandé. Préserve le reste, le thème et les interfaces existantes. Reproduis le problème si possible et vérifie la correction ciblée.",
                     "Je vais repérer les éléments concernés, préserver le reste du projet et vérifier la modification.")
    key, label, flow = next(((k,l,f) for k,rx,l,f in PROFILES if rx.search(s)),
                           ("other","le projet","Identifie l’utilisateur, son objectif, les entrées, les sorties et le critère observable de réussite."))
    if key=="shop" and SCOPED.search(s) and not files and BUILD.search(s):
        return Brief("Boutique au périmètre défini. Respecte les exclusions. Privilégie une sélection cohérente, des détails utiles et une navigation mobile. Aucune action commerciale non demandée. Vérifie le parcours autorisé.",
                     "Je vais adapter la boutique à tes contraintes et vérifier les interactions que tu as demandées.")
    if (files and not new_web_request(text,files)) or SCOPED.search(s) or len(s)>1000 or not (BUILD.search(s) or new_web_request(text,files)):
        return Brief("Le cahier des charges prime. Respecte les exclusions, la pile et le périmètre. Complète uniquement les détails indispensables à la demande. Vérifie le comportement attendu et un cas limite.",
                     "Je vais reprendre tes contraintes et vérifier le comportement demandé sans élargir le périmètre.")
    web = kind in {"static_web","multi_file_web"}
    prompt = ("Choix par défaut subordonnés à la demande, au fil et au projet. Garde son thème et son vocabulaire. "
              "Tranche les détails réversibles, livre le parcours principal de bout en bout avant les options. "
              +flow+" Teste aussi un cas limite. Signale les hypothèses, simulations et limites. Pas d’engagement externe.")
    if web:
        prompt += " Identité visuelle liée au sujet, contenu crédible, hiérarchie, clavier, focus visible, contrastes, adaptation mobile. Pas de lien factice."
    intro = f"Je vais construire {label} autour de son usage principal, puis vérifier le résultat et un cas limite."
    # Do not impose a cart when the brief, conversation or existing project constrains it.
    recent = fold(" ".join(history[-4:]))
    if key=="shop" and web and new_web_request(text,files) and not SCOPED.search(recent) and not STACK.search(s):
        return Brief(prompt+" "+SHOP_FLOW,
                     "Je pars sur un catalogue filtrable, des fiches produit et un panier. Je testerai l’ajout et le retrait. La commande restera simulée.", "cart", True)
    if key=="shop" and SCOPED.search(recent):
        return Brief("Respecte les restrictions du fil. N’ajoute que les fonctions compatibles avec la demande actuelle. Vérifie le parcours principal.",
                     "Je vais reprendre les contraintes de la boutique et contrôler le parcours demandé.")
    return Brief(prompt,intro,creation=True)


def cart_check(page):
    """Local disposable Chromium context only. No submit, checkout or payment action."""
    def item(name):
        return page.locator('[data-nova="'+name+'"]:visible').first

    def count(n):
        return page.wait_for_function(
            """n => Array.from(document.querySelectorAll('[data-nova="count"]')).some(
                 el => el.getClientRects().length && el.textContent.trim()===String(n))""",
            arg=n,timeout=1600)
    step = "compteur initial à zéro"
    try:
        count(0)
        step = "ajout d’un produit et compteur à un"
        item("add").click(timeout=1800)
        count(1)
        step = "ouverture du panier"
        if not item("remove").is_visible():
            item("cart").click(timeout=1600)
        step = "montant du panier visible et positif"
        total = item("total").inner_text(timeout=1600)
        if not re.search(r"[1-9]",total) or "-" in total or re.search(r"nan|undefined",total,re.I):
            return False, step
        step = "retrait du produit et compteur à zéro"
        item("remove").click(timeout=1600)
        count(0)
        return True,"Ajout, compteur, montant affiché et retrait vérifiés dans Chromium."
    except Exception:
        return False,step


def check_issue(journey, outcome):
    if not journey or (outcome or {}).get("passed") is True:
        return None
    detail = (outcome or {}).get("detail")
    return {"severity":"CRITICAL","title":"Parcours du panier non validé","file":"index.html",
            "evidence":detail or "Le contrôle du panier n’a pas pu être exécuté.",
            "fix":("Vérifie le comportement et les repères des éléments visibles. "+SHOP_FLOW if detail
                   else "Vérifier la disponibilité de la Preview et de Chromium avant de relancer.")}


def review_outcome(checked, changed, verdict, reason, creation, journey, cart_result, limited):
    if verdict!="PASS":
        return verdict, reason
    if limited:
        return "FAIL","budget atteint avant la fin des vérifications"
    if journey and not (cart_result or {}).get("passed"):
        return "FAIL","parcours du panier non vérifié"
    if changed and not checked:
        return "FAIL","audit non terminé"
    if not changed and creation:
        return "FAIL","aucune modification vérifiable pour la création demandée"
    return verdict,reason


def progress_written(paths):
    n = len(set(paths))
    if not n:
        return ""
    return ("J’ai modifié un fichier." if n==1 else f"J’ai modifié {n} fichiers.")+" Je vérifie maintenant le résultat."


def clean_issue(items):
    for bug in items or []:
        if isinstance(bug,dict) and isinstance(bug.get("title"),str):
            return " ".join(bug["title"].split())[:155]
    return ""


def recap(*,verdict,summary,paths,reason,issues,checked,browser,cart,preview,exit_code,tokens,cost,read_only=False):
    """Keep the conversation short. Claims about checks come from observed results only."""
    n = len(set(paths))
    ok = verdict=="PASS"
    if not n and read_only and summary and ok:
        return summary
    if not ok:
        # Older Windows clients use this marker when painting their step list.
        lines = ["**⚠ Validation incomplète · FAIL**"]
        if issues:
            lines.append("Point à corriger · "+issues)
        if reason and reason!=issues:
            lines.append("Arrêt · "+reason[:210])
    else:
        lines = ["**Modifications validées**" if n and checked else "**Bilan de la demande**"]
        if summary:
            lines.append(summary)
    if n:
        lines.append("J’ai modifié un fichier." if n==1 else f"J’ai modifié {n} fichiers.")
    if cart.get("passed"):
        lines.append("J’ai vérifié l’ajout au panier, le compteur, la présence d’un montant et le retrait. Aucune transaction réelle.")
    if browser:
        lines.append("Les contrôles Chromium sur ordinateur et mobile ont réussi.")
    if exit_code is not None and exit_code!=0 and not ok:
        lines.append(f"La dernière commande a renvoyé le code {exit_code}.")
    if preview and ok:
        lines.append("Tu peux ouvrir le résultat dans **Preview**.")
    elif n and not ok:
        lines.append("Les changements restent à vérifier dans **Diffs**.")
    lines.append(f"{tokens:,} tokens · coût estimé {cost:.5f} $ · /details pour le rapport technique".replace(","," "))
    return "\n\n".join(lines)


def access_report(text):
    """Compare anonymized access expectations to already-observed HTTP outcomes, offline."""
    lines = text.splitlines()[1:]
    if not lines:
        return ("Colle les résultats anonymisés d’un test local après /droits. Une ligne par contrôle, par exemple "
                "« refus 403 » ou « accord 200 ». Retire toute identité, adresse et clé. Aucun appel réseau.")
    checked = 0
    issues, skipped = [], 0
    for i,line in enumerate(lines[:200],1):
        pair = re.fullmatch(r"\s*(accord|refus)\s+([1-5][0-9]{2})\s*",line,re.I)
        if not pair:
            skipped += 1
            continue
        allowed = pair[1].lower()=="accord"
        code = int(pair[2])
        if code not in (401,403) and not 200<=code<300:
            skipped += 1
            continue
        checked += 1
        if (200<=code<300)!=allowed:
            issues.append(str(i))
    rows=[f"**Contrôles d’accès** · {checked} interprétés · {len(issues)} {'écart' if len(issues)==1 else 'écarts'} · {skipped} non concluants"]
    if issues:
        rows.append("Lignes à revoir après la commande · "+", ".join(issues[:20]))
        rows.append("Compare les rôles attendus à la règle appliquée côté serveur. Corrige la règle puis rejoue ces tests sur les données fictives.")
    if len(lines)>200:
        rows.append("Seules les 200 premières lignes ont été prises en compte.")
    rows.append("Lecture des statuts fournis uniquement. Vérifie également les données retournées et les effets de chaque action.")
    return "\n".join(rows)
