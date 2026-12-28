# Contribuer à Nova

Les contributions, idées, améliorations de playbooks, nouveaux outils et corrections de bugs sont les bienvenues !

## Lancer la suite de tests en local

### Tests Python (`crew-orchestrator` — 213 tests)

```bash
cd crew-orchestrator
uv sync --no-dev
python -W error::SyntaxWarning -m unittest test_nova.py test_web.py
```

Pour exécuter également les tests autonomes (`test_*` hors classes `unittest`) :

```bash
python -W error::SyntaxWarning -c "
import inspect, unittest, test_web
res = unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromModule(test_web))
assert res.wasSuccessful()
for name, fn in inspect.getmembers(test_web, inspect.isfunction):
    if name.startswith('test_'):
        fn()
print('ALL TESTS PASSED')
"
```

### Tests Rust (`rust-tools`, `rust-ui`, `wasm-plugins`, `desktop`)

```bash
cd rust-tools && cargo test
cd ../rust-ui && cargo test
cd ../wasm-plugins/wasm_custom_auditor && cargo check
```

## Règles avant d'ouvrir une Pull Request

- **Zéro secret** : ne commitez jamais de `.env`, clés API, IPs privées ou données personnelles.
- **Zéro warning** : vérifiez `python -W error::SyntaxWarning` et `cargo check` sans erreur.
- **Tests** : ajoutez un test unitaire dans `crew-orchestrator/test_web.py` ou le crate Rust concerné pour tout correctif ou nouvelle fonctionnalité.
- **Sécurité** : respectez strictement l'isolation hors-ligne de `dev-sandbox`, la protection SSRF et le contrat d'approbation Safe-Ops SSH.
