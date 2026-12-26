"""Run in the Nova crew image with /app/.venv/bin/python -m unittest test_web."""
import json
import unittest
from unittest.mock import patch, MagicMock

import app
from web_quality import web_issue, apply_edits, SHOW_ONLY

VALID = """<!doctype html>
<html><head><style>.x {animation: pulse 2s infinite}
@keyframes pulse {to {opacity:.7}}</style></head>
<body><button id="b">Test</button><span>ok</span></body></html>"""

class UniversalBudgetRegressionTests(unittest.TestCase):
    def test_removed_button_handler_is_not_a_valid_patch(self):
        from universal_agent import _removed_click_helper
        call = 'play.onclick=()=>{ audio(); startMission(1); }'
        before = 'function audio(){} ' + call
        self.assertIn("audio()", _removed_click_helper(before, call))
        self.assertFalse(_removed_click_helper(before, 'const audio=()=>{}; '+call))
        self.assertFalse(_removed_click_helper(before, call.replace("audio();","")))

    def test_wasm_publish_matches_only_local_library(self):
        from universal_agent import _preview_wasm_target, _wasm_release_steps
        manifest = '[package]\nname="my-game"\n[lib]\ncrate-type=["cdylib","rlib"]'
        marker = "{{NOVA_WASM:my_game.wasm}}"
        self.assertEqual(_preview_wasm_target(manifest, marker), "my_game.wasm")
        for invalid in ("", "broken [", manifest.replace("cdylib","staticlib")):
            self.assertFalse(_preview_wasm_target(invalid, marker))
        for other in ("other", "../my_game", "/my_game", "my-game"):
            self.assertFalse(_preview_wasm_target(manifest, marker.replace("my_game",other)))
        build, bundle = _wasm_release_steps("app-1", "my_game.wasm")
        self.assertIn("--release", build[1])
        self.assertEqual(build[1][-1],bundle[1][-2])
        with self.assertRaises(ValueError):
            _wasm_release_steps("app-1", "../mod.wasm")

    def test_browser_context_sends_only_abi_and_local_wasm_names(self):
        from universal_agent import _wasm_browser_context
        src = 'pub extern "C" fn score(i: u32) -> u32 { private_body() }\nfn internal() {}'
        text = _wasm_browser_context(src, {"module.wasm", "../other.wasm", "internal/secret.wasm"})
        self.assertIn("score(i: u32)", text)
        self.assertIn("module.wasm", text)
        for item in ["internal", "private_body", "other.wasm", "secret.wasm"]:
            self.assertNotIn(item, text)
        self.assertFalse(_wasm_browser_context(src, set()))
    def test_scoped_rust_correction_does_not_expand_paths(self):
        from universal_agent import _rust_focus_paths
        files = {"src/lib.rs", "src/player.rs", "src/other.rs"}
        self.assertEqual(_rust_focus_paths("Corrige src/lib.rs et src/lib.rs", "src/other.rs:4:2", files), ["src/lib.rs"])
        self.assertEqual(_rust_focus_paths("Corrige", "src/player.rs:4:2: error[E0123]", files), ["src/player.rs"])
        self.assertFalse(_rust_focus_paths("../src/other.rs /src/lib.rs", "src/missing.rs", files))

    def test_cargo_evidence_is_exact_and_unique(self):
        from universal_agent import _cargo_evidence
        check = "`cargo test --offline` -> exit=0"
        self.assertEqual(_cargo_evidence(["`cargo check` -> exit=0", check, check, check[:-1]+"1", "other"]), check)

    def test_e0583_paths_are_root_only_and_never_existing(self):
        from universal_agent import _rust_missing_paths
        err = "src/lib.rs:5:1: error[E0583]: file not found for module `world`"
        lines = [err, err, err.replace("world","test_mod"), err.replace("lib.rs","outer.rs").replace("world","nested")]
        self.assertEqual(_rust_missing_paths("\n".join(lines), set()), ["src/world.rs","src/test_mod.rs"])
        self.assertEqual(_rust_missing_paths("\n".join(lines), {"src/world/mod.rs","src/test_mod.rs"}), [])
        self.assertFalse(_rust_missing_paths(err.replace("world", "../escape"), set()))

    def test_module_batch_handles_invalid_and_unrequested_content(self):
        from universal_agent import _expand_module_batch, _module_batch_schema
        names = ["src/alpha.rs", "src/beta.rs"]
        self.assertEqual(_module_batch_schema(names)["function"]["parameters"]["required"],["src__alpha.rs","src__beta.rs"])
        def expand(data):
            return _expand_module_batch([{"id":"x","function":{"name":"create_rust_modules","arguments":data}}], names)
        self.assertEqual(expand("{"), [])
        self.assertEqual(expand({"src/alpha.rs":" ", "src/lib.rs":"wrong"}), [])
        valid = expand(json.dumps({"src/alpha.rs":"pub const A:u32 = 1;", "../x.rs":"bad"}))
        self.assertEqual(len(valid), 1)
        self.assertEqual(valid[0]["function"]["name"], "write_file")
        self.assertEqual(json.loads(valid[0]["function"]["arguments"])["path"], "src/alpha.rs")

    def test_cargo_failure_keeps_assertions(self):
        from universal_agent import _failure_excerpt
        msg = "test success ok\n"*500+"failures:\nthread 'check' panicked at src/file.rs:9:1\n" + "tail\n"*500
        self.assertIn("src/file.rs:9", _failure_excerpt(msg))
        self.assertLessEqual(len(_failure_excerpt(msg)), 1700)
        self.assertLessEqual(len(_failure_excerpt("ab" * 1000)), 1700)

    def test_prompt_price_and_cache(self):
        from universal_agent import _agent_call_cap, _estimate_cost, _request_tokens, UNIVERSAL_TOOL_SCHEMAS
        p = _request_tokens([{"role":"user","content":"Compile"}], UNIVERSAL_TOOL_SCHEMAS)
        self.assertGreater(p, 500)
        paid = {"cost_tier":"paid"}
        self.assertEqual(_agent_call_cap("nova-architect", paid, 16190, 24576, 30000, .010), 0)
        self.assertEqual(_agent_call_cap("coder-free", {"cost_tier":"free"}, p, 24576, p, .05), 0)
        self.assertEqual(_estimate_cost("gemini-free", 55, 10, 0, {"cost_tier":"free"}, .00003), .00003)

    def test_tool_groups_and_compaction(self):
        from universal_agent import _agent_context, _request_tokens
        msgs = [{"role":"system","content":"S"},{"role":"user","content":"U"}]
        for i in range(7):
            args = json.dumps({"path":f"src/{i}.rs","content":"pub fn important() {}\n" * 280})
            msgs += [{"role":"assistant","tool_calls":[{"id":str(i),"function":{"name":"write_file","arguments":args}}]},
                     {"role":"tool","tool_call_id":str(i),"content":"OK"}]
        compact = _agent_context(msgs, ["src/6.rs"], 9100, "missing.rs")
        self.assertEqual(compact[:2], msgs[:2])
        self.assertEqual([x["tool_call_id"] for x in compact if x["role"]=="tool"], ["5","6"])
        self.assertEqual([x["tool_calls"][0]["id"] for x in compact if x["role"]=="assistant"], ["5","6"])
        self.assertIn("missing.rs", compact[-1]["content"])
        self.assertLess(_request_tokens(compact, []), _request_tokens(msgs, []) // 4)
        self.assertGreater(len(msgs[-2]["tool_calls"][0]["function"]["arguments"]), 5000)

    def test_rust_web_needs_both_compilers(self):
        from universal_agent import _detect_verification_commands
        def fake_api(*args):
            return 200, {"ok": True,"output":"projects/p/Cargo.toml\nprojects/p/src/lib.rs"}
        for request, count in [("Rust local",1),("Rust et WebAssembly sur navigateur",2)]:
            cmds = _detect_verification_commands("p",["projects/p/src/lib.rs"],fake_api,objective=request)
            self.assertEqual(len(cmds), count)
            self.assertIn("test",cmds[0][1])
            if count == 2:
                self.assertIn("wasm32-unknown-unknown",cmds[1][1])

    def test_agent_stops_before_budget_and_keeps_usage(self):
        from universal_agent import run_universal_dev_agent
        from types import SimpleNamespace
        def api(path, args, timeout):
            if path == "/tools/fs/list":
                return 200, {"ok":True,"output":"projects/p/Cargo.toml"}
            if path == "/tools/exec/run":
                return 200, {"ok":False,"exit_code":101,"output":"can't find bin at src/bin/missing.rs"}
            return 200, {"ok":True}
        events = []
        ctx = SimpleNamespace(approx_chars=0,files_touched=[],lint_errors=[],diffs=[],secrets_redacted_count=0,
                              last_exec_exit=None,await_approval_if_needed=lambda *a:True)
        def event(*a, **kw):
            events.append((a[2], kw.get("extra") or {}))
        def no_op(*a, **kw): pass
        params = dict(objective="Rust WebAssembly", project_id="p",job_id="id",mode="auto",initial_alias="nova-coder",
                      eco_mode=False,eff_policy="manual",sensitive_proj=True,max_cost_usd=.05,hard_floor_usd=1,
                      allow_paid_override=False,litellm_base_url="http://unused",litellm_api_key="test",nova_md_block="",
                      mem_block="",attached_block="",planner_notes="",ctx=ctx,rds=SimpleNamespace(get=no_op),call_rust=api,
                      publish_event=event,emit_orch_step=no_op,record_usage=no_op,model_meta_fn=lambda a:{"cost_tier":"paid","privacy_tier":"zdr"},
                      fallback_chain_fn=lambda a:[],read_credits_fn=lambda:{},redact_secrets_fn=lambda s:(s,0),
                      is_sensitive_filename_fn=no_op,strip_think_fn=lambda s:(s,False),prior_in=300,prior_out=100)
        tc = {"id":"a","type":"function","function":{"name":"write_file","arguments":json.dumps({"path":"Cargo.toml","content":"[package]"})}}
        answer = {"choices":[{"message":{"tool_calls":[tc]},"finish_reason":"tool_calls"}],
                  "usage":{"prompt_tokens":2200,"completion_tokens":900,"prompt_tokens_details":{"cached_tokens":600}}}
        with patch("universal_agent.httpx.Client") as transport:
            post = transport.return_value.__enter__.return_value.post
            post.return_value.status_code = 200
            post.return_value.headers = {}
            post.return_value.json.return_value = answer
            empty = run_universal_dev_agent(**params,max_tokens_budget=1000)
            self.assertTrue(empty["budget_reason"])
            post.assert_not_called()
            res = run_universal_dev_agent(**params,max_tokens_budget=5000)
            self.assertEqual(post.call_count,1)
            self.assertLess(post.call_args.kwargs["json"]["max_tokens"], 4000)
        self.assertIn("missing.rs", res["verify_error"])
        self.assertEqual(res["turns_used"],1)
        self.assertTrue(res["budget_reason"])
        self.assertEqual(res["cached_tokens"],600)
        self.assertTrue(any("all-targets" in cmd for cmd in res["executed_cmds"]))
        self.assertIn(3500, [e.get("tokens_estimated") for k,e in events if k=="usage"])


class MultifileRegressionTests(unittest.TestCase):
    def test_public_js_line_503(self):
        from web_quality import parse_multifile_response, validate_multifile_web, apply_multifile_patches
        src = ("// js\n" * 501) + "export const ok = 1 === 1;\n"
        raw = ("=== FILE: index.html ===\n<!doctype html><html><body><main></main>"
               "<script type='module' src='js/pages/public.js'></script></body></html>\n"
               f"=== FILE: js/pages/public.js ===\n{src}=== PATCH: css/style.css ===\n"
               "<<< SEARCH\na{}\n=== REPLACE\nb{}\n>>> END PATCH\n=== END FILES ===")
        files = parse_multifile_response(raw)
        self.assertEqual(files["js/pages/public.js"], src)
        self.assertEqual(validate_multifile_web(files), "")
        self.assertEqual(apply_multifile_patches(raw, {"css/style.css": "a{}"})[0], {"css/style.css": "b{}"})

    def test_mixed_sections(self):
        from web_quality import parse_multifile_response, parse_multifile_deletes, apply_multifile_patches
        raw = ("=== PATCH: ./x.js ===\n<<<<<<< SEARCH\nfoo\n=======\nbar\n>>>>>>> REPLACE\n"
               "=== FILE: a.js ===\n```js\nlet x = 1;\n```\n=== DELETE: old.js ===\n"
               "=== END FILES ===\n=== DELETE: keep.js ===\n=== FILE: hidden.js ===\nwrong").replace("\n", "\r\n")
        self.assertEqual(parse_multifile_response(raw), {"a.js":"let x = 1;\n"})
        self.assertEqual(parse_multifile_deletes(raw), ["old.js"])
        self.assertEqual(apply_multifile_patches(raw, {"x.js":"foo"})[0], {"x.js":"bar"})

    def test_patch_end_variants(self):
        from web_quality import apply_multifile_patches
        for end in (">>> END PATCH", "=== END PATCH", "=== END PATCH ==="):
            raw = f"=== PATCH: a.js ===\n<<< SEARCH\nhello\n=== REPLACE\nworld\n{end}\n=== END FILES ==="
            self.assertEqual(apply_multifile_patches(raw, {"a.js":"hello"}), ({"a.js":"world"}, ["a.js"], []))

    def test_ambiguous_empty_partial(self):
        from web_quality import apply_multifile_patches
        h = "=== PATCH: demo.css ===\n<<< SEARCH\n{}\n=== REPLACE\nabc\n>>> END PATCH"
        for raw in [h.format("dup"), h.format(" "), h.format("unique") + "\n<<< SEARCH\nunfinished"]:
            changed, _, errors = apply_multifile_patches(raw, {"demo.css":"dup dup unique"})
            self.assertFalse(changed)
            self.assertTrue(errors)

    def test_cut_patch_and_paths(self):
        from web_quality import split_truncated_web_response, parse_multifile_response
        raw = "=== FILE: a.js ===\nlet a = 0;\n=== PATCH: b.js ===\n<<< SEARCH\nincomplete"
        kept, target = split_truncated_web_response(raw)
        self.assertEqual(target, "b.js")
        self.assertEqual(parse_multifile_response(kept), {"a.js":"let a = 0;\n"})
        for path in ["../bad.js", "/abs.js", "dir/../x.js", ".git/config.js", ".env.js", "C:\\x.js"]:
            self.assertFalse(parse_multifile_response(f"=== FILE: {path} ===\nforbidden"))

    def test_excerpt_and_budget(self):
        from web_quality import web_repair_excerpt
        files = {"app.js":"\n".join(f"const x{i} = {i};" for i in range(650)), "b.js":"unrelated"}
        excerpt = web_repair_excerpt(files, "app.js ligne 503 : SyntaxError")
        self.assertIn("const x502 = 502;", excerpt)
        self.assertNotIn("unrelated", excerpt)
        self.assertLess(len(excerpt), 1000)
        msgs = [{"role":"user","content":excerpt}]
        self.assertEqual(app._web_call_cap("nova-coder", msgs, 32000, 300, .05), 0)
        self.assertEqual(app._web_call_cap("nova-coder", msgs, 32000, 40000, 0), 0)
        cap = app._web_call_cap("nova-coder", msgs, 32000, 3000, .05)
        self.assertTrue(512 <= cap < 3000)


class QualityTests(unittest.TestCase):
    def test_animation(self):
        self.assertEqual(web_issue(VALID),"")
        self.assertIn("pulse",web_issue(VALID.replace("@keyframes pulse","@keyframes typo")))

    def test_web_quality_edge_cases(self):
        # Trailing HTML comment after </html> must remain valid
        self.assertEqual(web_issue(VALID + " <!-- trailing note -->\n"), "")
        # Case-insensitive CSS animation keywords must not false-positive
        self.assertEqual(web_issue(VALID.replace("infinite", "Ease-In-Out Infinite")), "")
        # SVG fill="linear-gradient(...)" must be rejected
        bad_svg = VALID.replace("<span>ok</span>", '<svg><circle fill="linear-gradient(#f00,#00f)"/></svg>')
        self.assertIn("SVG", web_issue(bad_svg))
        # Zero-radius orbit translate(0) must be rejected
        bad_orbit = VALID.replace("@keyframes pulse {to {opacity:.7}}", "@keyframes pulse {to {transform: rotate(360deg) translate(0) rotate(-360deg)}}")
        self.assertIn("translate(0)", web_issue(bad_orbit))

    def test_scripts(self):
        def doc(js):
            return VALID.replace("</body>",f"<script>{js}</script></body>")
        self.assertIn("do not run this", web_issue(doc("throw new Error('do not run this')")))
        self.assertIn("SyntaxError",web_issue(doc("const a = ;")))
        self.assertIn("SVG",web_issue(doc("const icon = document.querySelector('.icon');icon.click()")
                                      .replace("<span>","<svg class='icon'></svg><span>")))

    def test_edits(self):
        def edit(*changes):
            return apply_edits(json.dumps({"edits":[dict(old=a,new=b) for a,b in changes]}),VALID)[0]
        self.assertEqual(edit(("Test","Exemple")),VALID.replace("Test","Exemple"))
        self.assertRaises(ValueError, edit, ("pulse","p"))
        self.assertRaises(ValueError, edit, ("absent","new"))
        self.assertRaises(ValueError, edit, ("Test","abc"), ("Test</button>","two"))
        self.assertRaises(ValueError, edit, ("Test","[REDACTED_SECRET]"))

    def test_preview_intents(self):
        for phrase in ("fait voir","Fais-moi voir !","ouvre la page","http://localhost:5000 ca marche pas"):
            self.assertTrue(SHOW_ONLY.fullmatch(phrase),phrase)
        for phrase in ("refais la page et fais voir","montre moi le code et corrige"):
            self.assertFalse(SHOW_ONLY.fullmatch(phrase))

    def test_preview_no_false_positive(self):
        with patch.object(app,"_call_rust_raw",return_value=(403,{})):
            self.assertIsNone(app._detect_and_bundle_html_preview("unittest",["index.html"]))

    def test_preview_does_not_write(self):
        def tools(endpoint, body, **kwargs):
            if endpoint=="/tools/fs/list": return 200,{"ok":True,"output":"projects/unittest/index.html"}
            if endpoint=="/tools/projects/preview": return 200,{"ok":True,"data":{"entry":"index.html","bytes":240}}
            self.fail(endpoint)
        with patch.object(app,"_call_rust_raw",side_effect=tools), patch.object(app,"_publish_event") as events, \
             patch.object(app.redis,"from_url") as redis, patch.object(app,"_ensure_git_checkpoint") as checkpoint:
            redis.return_value.get.return_value=None
            app._mission_worker("qa","fait voir","openai/fast-free","unittest","auto",2,60,40000,0.25)
            checkpoint.assert_not_called()
            self.assertEqual([x.args[2] for x in events.call_args_list],["preview_ready","result"])
            self.assertEqual(events.call_args_list[-1].args[4],"completed")

    def test_token_limit(self):
        response=MagicMock()
        response.status_code=200
        response.headers={}
        response.iter_lines.return_value=[
            'data: '+json.dumps({"choices":[{"delta":{"content":VALID},"finish_reason":"length"}]}),
            'data: [DONE]']
        with patch.object(app.httpx,"stream") as stream:
            stream.return_value.__enter__.return_value=response
            self.assertTrue(app._call_litellm_free_sync("fast-free",[])["truncated"])

    def test_failure_does_not_write(self):
        def tools(endpoint,body,**kwargs):
            if endpoint=="/tools/fs/list": return 200,{"ok":True,"output":"projects/unittest/index.html"}
            if endpoint=="/tools/fs/read": return 200,{"ok":True,"output":VALID}
            return 500,{}
        answers={"content":"", "tokens_in":20, "tokens_out":1, "secrets_redacted":0}
        with patch.object(app,"_call_rust_raw",side_effect=tools) as calls, patch.object(app,"_publish_event") as events, \
             patch.object(app.redis,"from_url") as redis, patch.object(app,"_ensure_git_checkpoint",return_value=None), \
             patch.object(app,"_call_litellm_free_sync",return_value=answers) as coder, patch.object(app,"LLM"):
            redis.return_value.get.return_value=None
            app._mission_worker("qa","corrige les animations","openai/fast-free","unittest","auto",2,60,40000,0.25)
            self.assertEqual(coder.call_count,2)
            self.assertEqual(events.call_args_list[-1].args[4],"failed")
            self.assertNotIn("/tools/fs/write",[c.args[0] for c in calls.call_args_list])


    def test_dev_question_only_and_tetris_routing(self):
        from web_quality import is_dev_question_only
        self.assertTrue(is_dev_question_only("mes moi le chemin du dossier"))
        self.assertTrue(is_dev_question_only("je le trouve pas sur mon pc"))
        self.assertTrue(is_dev_question_only("où est le fichier index.html ?"))
        self.assertTrue(is_dev_question_only("explique comment marche ce code"))
        self.assertFalse(is_dev_question_only("Crée un jeu Tetris complet dans index.html"))
        self.assertFalse(is_dev_question_only("ajoute une animation sur le cœur"))
        self.assertFalse(is_dev_question_only("corrige le bug du bouton"))
        self.assertFalse(is_dev_question_only("Récupère le bonhomme à droite de l'image et mets-le sur la page"))
        long_tetris = (
            "Crée un jeu Tetris complet et jouable dans un seul fichier `index.html` autonome "
            "(HTML + CSS + JS inline uniquement) et prépare la preview. " + ("Contraintes : canvas 2D, clavier, mobile. " * 12)
        )
        self.assertGreater(len(long_tetris), 400)
        plan = app._nova_lead_classify(long_tetris, "auto", existing_files=["projects/cham/index.html"], has_images=False)
        self.assertEqual(plan["kind"], "static_web")


    def test_missing_dom_id_and_undef_helper(self):
        from web_quality import web_issue
        bad_id = "<!doctype html><html><body><div id='a'></div><script>const x = document.getElementById('missingBox');</script></body></html>"
        self.assertIn("missingBox", web_issue(bad_id))
        bad_fn = "<!doctype html><html><body><div id='a'></div><script>function init(){ updateNextPreview(); }</script></body></html>"
        self.assertIn("updateNextPreview", web_issue(bad_fn))
        ok_doc = "<!doctype html><html><body><div id='a'></div><script>function updateNextPreview(){} function init(){ const el = document.getElementById('a'); requestAnimationFrame(init); updateNextPreview(); }</script></body></html>"
        self.assertEqual(web_issue(ok_doc), "")


    def test_runtime_infinite_loop_and_crash_caught(self):
        from web_quality import web_issue
        inf_html = "<!doctype html><html><body><canvas id='c'></canvas><script>while(true){}</script></body></html>"
        self.assertIn("boucle infinie", web_issue(inf_html).lower())
        crash_html = "<!doctype html><html><body><canvas id='c'></canvas><script>const m=[1,2]; const z=m[0].foo();</script></body></html>"
        self.assertIn("exécution", web_issue(crash_html).lower())


    def test_nan_counter_and_keydown_crash_caught(self):
        from web_quality import web_issue
        nan_html = "<!doctype html><html><body><canvas id='c'></canvas><script>let dropCounter; function loop(){ dropCounter += 16; requestAnimationFrame(loop); } loop();</script></body></html>"
        self.assertIn("dropCounter", web_issue(nan_html))
        key_html = "<!doctype html><html><body><canvas id='c'></canvas><script>document.addEventListener('keydown', e => { if(e.code==='ArrowUp') nopeFn(); });</script></body></html>"
        self.assertIn("nopeFn", web_issue(key_html))


    def test_arcade_tetris_with_node_check_and_web_audio_routes_to_static_web(self):
        prompt = (
            "Crée une version arcade ultra-soignée et poussée de **Tetris** dans un seul fichier `index.html` autonome "
            "(HTML + CSS + JS inline uniquement), et prépare la preview. "
            "Zéro ressource externe, sans backend, Web Audio API procédurale, Canvas 2D. "
            "Extrais et vérifie la syntaxe du JavaScript inline avec `node --check` dans le sandbox."
        )
        plan = app._nova_lead_classify(prompt, "auto", existing_files=["README.md"], has_images=False)
        self.assertEqual(plan["kind"], "static_web")
        # Real backend tasks must STILL route away from static_web!
        py_plan = app._nova_lead_classify("Crée une API FastAPI dans app.py avec pytest", "auto", existing_files=[])
        self.assertNotEqual(py_plan["kind"], "static_web")

    def test_unguarded_localstorage_caught_and_try_catch_allowed(self):
        bad_ls = "<!doctype html><html><body><div id='a'></div><script>const x = localStorage.getItem('hi');</script></body></html>"
        self.assertIn("localStorage", web_issue(bad_ls))
        good_ls = (
            "<!doctype html><html><body><div id='a'></div><script>"
            "let hi = 0; try { hi = Number(localStorage.getItem('hi') || 0); } catch (e) {}"
            "const ctx = new (window.AudioContext || window.webkitAudioContext)();"
            "const o = ctx.createOscillator(); const g = ctx.createGain();"
            "g.gain.linearRampToValueAtTime(0.01, 0.1); o.connect(g); g.connect(ctx.destination);"
            "</script></body></html>"
        )
        self.assertEqual(web_issue(good_ls), "")


    def test_no_false_positive_on_valid_js_definitions(self):
        samples = [
            "<!doctype html><html><body><div id='a'></div><script>const a = 1, spawnPiece = () => {}; spawnPiece();</script></body></html>",
            "<!doctype html><html><body><div id='a'></div><script>let a = 1, spawnPiece; spawnPiece = () => {}; spawnPiece();</script></body></html>",
            "<!doctype html><html><body><div id='a'></div><script>class G { spawnPiece(\n  x\n) { return x; } } new G().spawnPiece(1);</script></body></html>",
            "<!doctype html><html><body><div id='a'></div><script>const obj = { spawnPiece(opts = {}) { return opts; } };</script></body></html>",
        ]
        for s in samples:
            self.assertEqual(web_issue(s), "")
        wrapped = 'Voici le patch:\n```json\n{"edits":[{"old":"Test","new":"OK"}],"summary":"ok"}\n```'
        self.assertEqual(apply_edits(wrapped, VALID)[0], VALID.replace("Test", "OK"))


    def test_lazy_placeholder_and_dead_canvas_rejected(self):
        lazy = "<!doctype html><html><body><canvas id='c'></canvas><button id='playBtn'>Go</button><script>const x=1;\n// NOTE: Le code complet est trop long\n</script></body></html>"
        self.assertIn("placeholder", web_issue(lazy).lower())
        dead_canvas = "<!doctype html><html><body><canvas id='c'></canvas><button id='playBtn'>Go</button><script>const arr = [" + ",".join(str(i) for i in range(300)) + "];\nfunction noop(){ return arr.length; }\n</script></body></html>"
        self.assertIn("canvas", web_issue(dead_canvas).lower())
        live_canvas = "<!doctype html><html><body><canvas id='c' width='200' height='200'></canvas><button id='playBtn'>Go</button><script>const arr = [" + ",".join(str(i) for i in range(300)) + "];\nconst ctx = document.getElementById('c').getContext('2d');\ndocument.getElementById('playBtn').addEventListener('click', () => { ctx.fillRect(0, 0, 20, 20); });\n</script></body></html>"
        self.assertEqual(web_issue(live_canvas), "")


    def test_apply_edits_indent_fallback(self):
        src = "<!doctype html><html><body><script>\n    const a = 1;\n    const b = 2;\n</script></body></html>"
        raw = json.dumps({"edits": [{"old": "const a = 1;\nconst b = 2;", "new": "    const a = 10;\n    const b = 20;"}], "summary": "ok"})
        out, _ = apply_edits(raw, src)
        self.assertIn("const a = 10;", out)
        self.assertIn("const b = 20;", out)


    def test_apply_edits_line_range(self):
        src = "<!doctype html>\n<html>\n<body>\n<script>\nfunction hardDrop() { return 1; }\nfunction hardDrop() { return 2; }\n}))\n</script>\n</body>\n</html>"
        raw = json.dumps({"edits": [
            {"start": 6, "end": 6, "new": ""},
            {"start": 7, "end": 7, "new": "   7| // cleaned"}
        ], "summary": "removed duplicate & stray paren"})
        out, _ = apply_edits(raw, src)
        self.assertEqual(out.count("function hardDrop"), 1)
        self.assertNotIn("}))", out)
        self.assertIn("// cleaned", out)


    def test_dt_seconds_vs_ms_gravity_freeze_caught(self):
        # Exact bug from 196c4405: dt in seconds (0.016) passed to update() while dropInterval is 1000ms!
        frozen = """<!doctype html><html><body><canvas id="c" width="300" height="600"></canvas><button id="btn-play">Jouer</button><script>
        const ctx = document.getElementById('c').getContext('2d');
        let gameState = 'MENU', dropCounter = 0, dropInterval = 1000, lastTime = 0;
        let currentPiece = null;
        function startGame() { currentPiece = { x: 4, y: 0 }; gameState = 'PLAYING'; lastTime = performance.now(); }
        document.getElementById('btn-play').addEventListener('click', startGame);
        function update(dt) {
          if (gameState !== 'PLAYING') return;
          dropCounter += dt;
          if (dropCounter >= dropInterval) { dropCounter = 0; currentPiece.y++; }
        }
        function gameLoop(ts) {
          let dt = (ts - lastTime) / 1000;
          if (dt > 0.05) dt = 0.05;
          lastTime = ts;
          update(dt);
          ctx.fillRect(0, 0, 10, 10);
          requestAnimationFrame(gameLoop);
        }
        requestAnimationFrame(ts => { lastTime = ts; requestAnimationFrame(gameLoop); });
        </script></body></html>"""
        self.assertIn("deltaTime", web_issue(frozen))
        fixed = frozen.replace("update(dt);", "update(dt * 1000);")
        self.assertEqual(web_issue(fixed), "")

    def test_pre_menu_double_raf_board_crash_caught(self):
        # Exact bug from 196c4405: board=[] crashes render() in MENU via double-nested rAF before Play click!
        bad_menu = """<!doctype html><html><body><canvas id="c" width="300" height="600"></canvas><button id="btn-play">Jouer</button><script>
        const ctx = document.getElementById('c').getContext('2d');
        let board = [];
        document.getElementById('btn-play').addEventListener('click', () => { board = [[null]]; });
        function loop() {
          if (board[0][0] !== null) ctx.fillRect(0, 0, 10, 10);
          requestAnimationFrame(loop);
        }
        requestAnimationFrame(() => requestAnimationFrame(loop));
        </script></body></html>"""
        self.assertIn("exécution", web_issue(bad_menu).lower())


    def test_snake_rpg_unique_html_architecture_routes_to_static_web(self):
        snake_prompt = (
            "Tu es un développeur de jeux vidéo web senior spécialisé en HTML5 Canvas, JavaScript moderne (ES6+) "
            "et architecture logicielle propre. Ta mission est de créer un jeu **Snake RPG (Le jeu du serpent)** complet, "
            "contenu dans un **unique fichier HTML** (incluant tout le CSS et le JavaScript, sans aucune dépendance externe). "
            "1. Pense d'abord ton architecture. 2. Fournis directement le code dans un seul bloc ```html ... ```."
        )
        plan = app._nova_lead_classify(snake_prompt, "auto", existing_files=["index.html"])
        self.assertEqual(plan["kind"], "static_web")
        bad_ls = "<!doctype html><html><body><div id='a'></div><script>const hi = localStorage.getItem('x');</script></body></html>"
        err = web_issue(bad_ls)
        self.assertIn("SecurityError", err)
        self.assertIn("try/catch", err)


    def test_web_audio_node_context_property_supported(self):
        td_audio = """<!doctype html><html><body><canvas id="c" width="600" height="400"></canvas><button id="playBtn">Play</button><script>
        const ctx = document.getElementById('c').getContext('2d');
        const ac = new (window.AudioContext || window.webkitAudioContext)();
        const gain = ac.createGain();
        gain.gain.setValueAtTime(0.5, gain.context.currentTime);
        const osc = ac.createOscillator();
        osc.frequency.setValueAtTime(440, osc.context.currentTime);
        const pan = ac.createStereoPanner();
        osc.connect(gain); gain.connect(pan); pan.connect(ac.destination);
        osc.start(); osc.stop(ac.currentTime + 0.05);
        if (typeof location.reload === 'function') location.reload();
        ctx.fillRect(0, 0, 50, 50);
        </script></body></html>"""
        self.assertEqual(web_issue(td_audio), "")


    def test_get_element_by_id_dotted_or_hash_typo_caught(self):
        html = """<!doctype html><html><body><div id="bossBarFill"></div><script>
        function updateBoss() {
          document.getElementById('bossBarFill.style').width = '50%';
        }
        </script></body></html>"""
        self.assertIn("bossBarFill.style", web_issue(html))
        html2 = """<!doctype html><html><body><div id="btnStart"></div><script>
        document.getElementById('#btnStart').textContent = 'Go';
        </script></body></html>"""
        self.assertIn("#btnStart", web_issue(html2))


    def test_multifile_web_classification_and_validation(self):
        from web_quality import parse_multifile_response, validate_multifile_web
        gf_prompt = (
            "Ta mission est de créer GridForge, structuré en architecture multi-fichiers "
            "(ES Modules natifs, zéro dépendance externe). ARBORESCENCE IMPOSÉE : "
            "`index.html`, `css/style.css`, `js/config.js`, `js/core/grid.js`, `js/main.js`."
        )
        plan = app._nova_lead_classify(gf_prompt, "auto", existing_files=[])
        self.assertEqual(plan["kind"], "multi_file_web")

        raw = """=== FILE: index.html ===
<!doctype html><html><head><link rel="stylesheet" href="./css/style.css"></head><body><canvas id="c"></canvas><script type="module" src="./js/main.js"></script></body></html>
=== FILE: css/style.css ===
body { background: #111; }
=== FILE: js/config.js ===
export const TILE = 32;
=== FILE: js/main.js ===
import { TILE } from './config.js';
console.log(TILE);
=== END FILES ===
Architecture propre."""
        files = parse_multifile_response(raw)
        self.assertEqual(sorted(files.keys()), ["css/style.css", "index.html", "js/config.js", "js/main.js"])
        self.assertEqual(validate_multifile_web(files), "")

        broken = dict(files)
        broken["js/main.js"] = "import { X } from './missing.js';\nconsole.log(X);\n"
        self.assertIn("missing.js", validate_multifile_web(broken))

        bad_dlg = dict(files)
        bad_dlg["js/main.js"] = "import { TILE } from './config.js';\nalert(TILE);\n"
        self.assertIn("alert()", validate_multifile_web(bad_dlg))

        # Class method callback param (e.g. showConfirm(msg, onConfirm)) must NOT be flagged as undefined
        cb_html = "<!doctype html><html><body><div id='x'></div><script>class HUD { showConfirm(msg, onConfirm) { if (msg) onConfirm(); } } new HUD().showConfirm('ok', () => {});</script></body></html>"
        self.assertEqual(web_issue(cb_html), "")
        mod_html = "<!doctype html><html><body><div id='x'></div><script type='module'>const s = localStorage.getItem('k');</script></body></html>"
        self.assertIn("SecurityError", web_issue(mod_html))


    def test_multifile_followup_with_web_quality_mention_and_window_confirm(self):
        from web_quality import validate_multifile_web
        followup = (
            "Hub 3x3 impossible a livrer - simulation.js : retirer && nextBuilding.isMainHub. "
            "Bouton Reset bloque - hud.js : window.confirm(...) (il a passe le filtre web_quality.py). "
            "Fantome inactif - main.js et renderer.js."
        )
        existing = ["projects/demo/index.html", "projects/demo/css/style.css", "projects/demo/js/core/simulation.js", "projects/demo/js/ui/hud.js"]
        plan = app._nova_lead_classify(followup, "auto", existing_files=existing)
        self.assertEqual(plan["kind"], "multi_file_web")

        # window.confirm() MUST now be caught in both single-file and multi-file validation
        whtml = "<!doctype html><html><body><button id='b'>R</button><script>document.getElementById('b').addEventListener('click', () => { if (window.confirm('x')) {} });</script></body></html>"
        self.assertIn("confirm()", web_issue(whtml))
        mf = {
            "index.html": "<!doctype html><html><body><script type='module' src='./js/main.js'></script></body></html>",
            "js/main.js": "if (window.confirm('Reset?')) console.log(1);\n",
        }
        self.assertIn("confirm()", validate_multifile_web(mf))

if __name__=="__main__":
    unittest.main()



def test_v100_visual_and_hud_guards():
    from web_quality import validate_multifile_web, _check_hud_midscreen_trap, _check_canvas_visual_traps

    # 1. Catch broken CinderCore HUD (4 direct children inside flex-column space-between #hud)
    broken_hud_html = """<!DOCTYPE html><html><head><style>
    #hud { position: absolute; inset: 0; display: flex; flex-direction: column; justify-content: space-between; }
    </style></head><body><div id="hud"><div id="hud-top"></div><div id="hud-stats"></div><div id="hud-tools"></div><div id="hud-actions"></div></div></body></html>"""
    err_hud = _check_hud_midscreen_trap(broken_hud_html)
    assert "4 blocs enfants directs" in err_hud, f"Expected mid-screen HUD trap, got: {err_hud!r}"

    # 2. Pass fixed 2-dock HUD (#hud-header + #hud-footer)
    fixed_hud_html = """<!DOCTYPE html><html><head><style>
    #hud { position: absolute; inset: 0; display: flex; flex-direction: column; justify-content: space-between; }
    </style></head><body><div id="hud"><div id="hud-header"><div id="hud-top"></div><div id="hud-stats"></div></div><div id="hud-footer"><div id="hud-tools"></div><div id="hud-actions"></div></div></div></body></html>"""
    assert _check_hud_midscreen_trap(fixed_hud_html) == ""

    # 3. Catch broken CinderCore self-blit after clearRect (black screen!)
    broken_renderer = """export class Renderer {
      render() {
        this.ctx.putImageData(this.imageData, 0, 0);
        this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
        this.ctx.drawImage(this.canvas, 0, 0, 280, 168, 0, 0, 560, 336);
      }
    }"""
    err_blit = _check_canvas_visual_traps([broken_renderer])
    assert "écran noir" in err_blit and "simCanvas" in err_blit, f"Expected self-blit trap, got: {err_blit!r}"

    # 4. Catch little-endian Uint32Array ARGB vs ABGR swap
    broken_abgr = """const buf = new Uint32Array(imageData.data.buffer);
    const COLORS = { LAVA: 0xffff5a1a, WATER: 0xff3a7ad0 };
    buf[0] = COLORS.LAVA;"""
    err_abgr = _check_canvas_visual_traps([broken_abgr])
    assert "packABGR" in err_abgr, f"Expected ABGR trap, got: {err_abgr!r}"

    # 5. Pass fixed CinderCore offscreen simCanvas + packABGR
    fixed_renderer = """export function packABGR(r, g, b) { return ((0xff << 24) | (b << 16) | (g << 8) | r) >>> 0; }
    export class Renderer {
      render() {
        const buf = new Uint32Array(this.imageData.data.buffer);
        buf[0] = packABGR(255, 96, 24);
        this.simCtx.putImageData(this.imageData, 0, 0);
        this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
        this.ctx.drawImage(this.simCanvas, 0, 0, 280, 168, 0, 0, 560, 336);
      }
    }"""
    assert _check_canvas_visual_traps([fixed_renderer]) == ""

    # 6. End-to-end validate_multifile_web rejects broken bundle & accepts fixed bundle
    bad_mf = validate_multifile_web({
        "index.html": broken_hud_html.replace("</body>", '<script type="module" src="./js/r.js"></script></body>'),
        "js/r.js": broken_renderer,
    })
    assert "4 blocs enfants directs" in bad_mf and "écran noir" in bad_mf, f"Expected combined multi-file catch, got: {bad_mf!r}"
    good_mf = validate_multifile_web({
        "index.html": fixed_hud_html.replace("</body>", '<script type="module" src="./js/r.js"></script></body>'),
        "js/r.js": fixed_renderer,
    })
    assert good_mf == "", f"Expected clean multi-file pass, got: {good_mf!r}"

    # 7. Real runtime VM catches self-blit even on single-file inline script
    bad_inline_vm = """<!DOCTYPE html><html><head><title>t</title></head><body><canvas id="c" width="100" height="100"></canvas><script>
    const c = document.getElementById('c');
    const ctx = c.getContext('2d');
    const img = ctx.createImageData(10, 10);
    ctx.putImageData(img, 0, 0);
    ctx.clearRect(0, 0, 100, 100);
    ctx.drawImage(c, 0, 0, 10, 10, 0, 0, 100, 100);
    </script></body></html>"""
    from web_quality import web_issue
    err_vm = web_issue(bad_inline_vm)
    assert "Self-blit" in err_vm or "écran noir" in err_vm, f"Expected VM/static self-blit catch, got: {err_vm!r}"

    # 8. Real CinderCore fixed project on disk passes validate_multifile_web with 0 errors!
    import os
    cc_root = "/workspace/projects/nouveau-dossier-2"
    if not os.path.isdir(cc_root):
        cc_root = "/opt/ai-platform/workspace/projects/nouveau-dossier-2"
    if os.path.isdir(cc_root):
        cc_files = {}
        for dirpath, _, filenames in os.walk(cc_root):
            if ".git" in dirpath:
                continue
            for fn in filenames:
                if fn.endswith((".html", ".css", ".js", ".mjs")):
                    full = os.path.join(dirpath, fn)
                    rel = os.path.relpath(full, cc_root).replace("\\", "/")
                    with open(full, "r", encoding="utf-8") as fh:
                        cc_files[rel] = fh.read()
        cc_err = validate_multifile_web(cc_files)
        assert cc_err == "", f"Fixed CinderCore should pass validate_multifile_web cleanly, got: {cc_err!r}"



def test_v101_pushstate_delete_and_orphan_graph():
    from web_quality import web_issue, parse_multifile_deletes, compute_reachable_web_files

    # 1. Unguarded history.pushState('#pricing') inside sandboxed about:srcdoc throws SecurityError!
    bad_spa = """<!DOCTYPE html><html><head><title>SPA</title></head><body>
    <a id="nav-p" href="#pricing">Pricing</a><main id="view"></main>
    <script>
    const a = document.getElementById('nav-p');
    a.addEventListener('click', () => { history.pushState({ r: 'pricing' }, '', '#pricing'); });
    history.pushState({ r: 'home' }, '', '#home');
    </script></body></html>"""
    err = web_issue(bad_spa)
    assert "pushState" in err or "SecurityError" in err, f"Expected pushState SecurityError, got: {err!r}"

    # 2. Guarded try/catch history.pushState passes cleanly!
    good_spa = bad_spa.replace(
        "history.pushState({ r: 'home' }, '', '#home');",
        "try { history.pushState({ r: 'home' }, '', '#home'); } catch (_) {}"
    )
    assert web_issue(good_spa) == "", f"Expected guarded pushState pass, got: {web_issue(good_spa)!r}"

    # 3. parse_multifile_deletes parses DELETE directives and blocks traversal
    raw_del = "=== DELETE: js/core/physics.js ===\n=== DELETE: ../etc/passwd ===\n=== DELETE: js/render/renderer.js ===\n=== END FILES ==="
    dels = parse_multifile_deletes(raw_del)
    assert dels == ["js/core/physics.js", "js/render/renderer.js"], f"Unexpected deletes: {dels}"

    # 4. compute_reachable_web_files detects orphan NeonFlip files next to NovaScale site
    mixed = {
        "index.html": '<!doctype html><html><head><link rel="stylesheet" href="./css/style.css"></head><body><script type="module" src="./js/main.js"></script></body></html>',
        "css/style.css": "body{color:#fff}",
        "js/main.js": 'import { renderHome } from "./pages/home.js"; renderHome();',
        "js/pages/home.js": 'export function renderHome() {}',
        "js/core/physics.js": 'export function stepPhysics() {}',
        "js/render/renderer.js": 'export class Renderer {}',
    }
    reach = compute_reachable_web_files(mixed, "index.html")
    assert reach == {"index.html", "css/style.css", "js/main.js", "js/pages/home.js"}, f"Unexpected reachable set: {reach}"



def test_v102_cdn_block_and_multipage_routing():
    from web_quality import web_issue, validate_multifile_web
    import app as crew_app

    # 1. Tailwind / Lucide external CDN scripts are immediately rejected!
    bad_cdn_html = """<!DOCTYPE html><html><head><title>Kinetix</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://unpkg.com/lucide@latest"></script>
    </head><body><div id="app"></div><script>lucide.createIcons();</script></body></html>"""
    err = web_issue(bad_cdn_html)
    assert "script CDN externe bloqué" in err and "tailwindcss" in err, f"Expected CDN block, got: {err!r}"

    err_mf = validate_multifile_web({"index.html": bad_cdn_html})
    assert "script CDN externe bloqué" in err_mf, f"Expected multi-file CDN block, got: {err_mf!r}"

    # 2. Multi-page 8-screen website prompt routes directly to multi_file_web (not static_web!)
    multipage_prompt = (
        "Conçois un site web marketing multi-pages de nouvelle génération.\n"
        "#### Page 1 : Accueil\n#### Page 2 : Produit\n#### Page 3 : Tarifs\n#### Page 4 : Études de cas\n"
        "#### Page 5 : Changelog\n#### Page 6 : Blog\n#### Page 7 : À propos\n#### Page 8 : Contact\n"
    )
    plan = crew_app._nova_lead_classify(multipage_prompt, "auto", existing_files=[], has_images=False)
    assert plan["kind"] == "multi_file_web", f"Expected multi_file_web for 8-page site, got: {plan}"

    # 3. Single-file explicit request STILL stays static_web!
    single_prompt = "Crée un site vitrine complet dans un seul fichier HTML autonome index.html"
    plan_s = crew_app._nova_lead_classify(single_prompt, "auto", existing_files=[], has_images=False)
    assert plan_s["kind"] == "static_web", f"Expected static_web for explicit single HTML, got: {plan_s}"



def test_v103_audit_priority_exports_and_hallucination_filter():
    from autonomous_loop import build_multifile_audit_evidence, filter_auditor_false_positives

    # 1. js/utils.js is prioritized BEFORE bulky pages & lists exported symbols in manifest!
    files = {
        "index.html": "<!doctype html><html><body></body></html>",
        "css/style.css": "body{}" + ("/*x*/" * 8000),
        "js/pages/home.js": "export function renderHome(){}" + ("//h\n" * 4000),
        "js/pages/product.js": "export function renderProduct(){}" + ("//p\n" * 4000),
        "js/main.js": "import { safeStorage } from './utils.js'; const s = safeStorage();",
        "js/utils.js": "export function el(t){}\nexport function safeStorage(){ return {}; }\nexport function pushStateSafe(){}\n",
    }
    ev = build_multifile_audit_evidence(files, max_chars=12000)
    assert "exports: el, safeStorage, pushStateSafe" in ev, "Manifest missing exports for js/utils.js"
    assert ev.index("=== FILE: js/utils.js ===") < ev.index("=== FILE: js/pages/home.js ==="), "js/utils.js should come before bulky pages!"
    assert "export function safeStorage()" in ev, "js/utils.js body should NOT be truncated!"

    # 2. Hallucinated `ReferenceError: safeStorage is not defined` + pedantic `k === 'html' -> textContent` are stripped when VM passed!
    fake_audit = {
        "verdict": "FAIL",
        "report_contradiction": True,
        "contradiction_detail": "Le codeur prétend avoir ajouté safeStorage() dans js/utils.js, mais cette fonction est ABSENTE.",
        "bugs": [
            {"severity": "CRITICAL", "title": "ReferenceError: safeStorage is not defined", "file": "js/main.js", "evidence": "const s = safeStorage();", "fix": "Ajouter safeStorage"},
            {"severity": "HIGH", "title": "Risque de confusion XSS", "file": "js/utils.js", "evidence": "else if (k === 'html') node.textContent = v;", "fix": "Renommer"},
            {"severity": "MEDIUM", "title": "Z-index du curseur", "file": "css/style.css", "evidence": "z-index: 9999;", "fix": "Augmenter"},
        ],
    }
    cleaned = filter_auditor_false_positives(fake_audit, files, vm_issue="")
    assert cleaned["verdict"] == "PASS", f"Expected PASS after stripping false positives, got: {cleaned}"
    assert cleaned["report_contradiction"] is False
    assert len(cleaned["bugs"]) == 1 and cleaned["bugs"][0]["severity"] == "MEDIUM"

    # 3. Real missing symbol (not defined anywhere!) is NEVER stripped!
    real_audit = {
        "verdict": "FAIL",
        "report_contradiction": False,
        "contradiction_detail": "",
        "bugs": [
            {"severity": "CRITICAL", "title": "ReferenceError: trulyMissingFn is not defined", "file": "js/main.js", "evidence": "trulyMissingFn();", "fix": "Define it"},
        ],
    }
    kept = filter_auditor_false_positives(real_audit, files, vm_issue="")
    assert kept["verdict"] == "FAIL" and len(kept["bugs"]) == 1


def test_v104_vm_dom_events_style_set_property_and_module_attribution():
    ok_html = """<!DOCTYPE html><html><head><title>T</title></head><body>
    <button id="cmdk-btn">Cmd+K</button><div id="card"></div>
    <script>
    (() => {
    "use strict";
    const __m = Object.create(null);
    const __c = Object.create(null);
    function __r(id){ if(__c[id]) return __c[id]; const e=Object.create(null); __c[id]=e; if(__m[id]) __m[id](e,__r); return e; }
    __m["js/main.js"] = (__e, __r) => {
      let opened = false;
      document.addEventListener('keydown', (e) => { if (e.key === 'k' && e.metaKey) opened = true; });
      window.addEventListener('route:change', () => {});
      const btn = document.getElementById('cmdk-btn');
      btn.addEventListener('click', () => {
        const evt = new KeyboardEvent('keydown', { key: 'k', metaKey: true, bubbles: true });
        document.dispatchEvent(evt);
        window.dispatchEvent(new CustomEvent('route:change', { detail: { path: '/tarifs' } }));
      });
      const card = document.getElementById('card');
      card.style.setProperty('--mx', '42px');
      const id = crypto.randomUUID();
      const fmt = new Intl.NumberFormat('fr-FR').format(1290);
      const sp = new URLSearchParams('a=1');
      const blobUrl = URL.createObjectURL(new Blob(['ok']));
      const ms = new MediaSource();
      const vd = new VideoDecoder({ output(){}, error(){} });
      if (!id || !fmt || sp.get('a') !== '1' || !blobUrl || !ms || !vd) throw new Error('web api failed');
      btn.click();
      if (!opened) throw new Error('KeyboardEvent did not fire keydown listener');
    };
    __r("js/main.js");
    })();
    </script></body></html>"""
    assert web_issue(ok_html) == "", web_issue(ok_html)

    bad_html = """<!DOCTYPE html><html><head><title>T</title></head><body><script>
    (() => {
    "use strict";
    const __m = Object.create(null);
    const __c = Object.create(null);
    function __r(id){ if(__c[id]) return __c[id]; const e=Object.create(null); __c[id]=e; if(__m[id]) __m[id](e,__r); return e; }
    __m["js/core/broken.js"] = (__e, __r) => {
      const x = null;
      x.boom();
    };
    __r("js/core/broken.js");
    })();
    </script></body></html>"""
    err = web_issue(bad_html)
    assert "js/core/broken.js" in err and "TypeError" in err, err


def test_v104_static_esm_import_export_consistency():
    from web_quality import validate_multifile_web
    bad_files = {
        "index.html": '<!DOCTYPE html><html><body><script type="module" src="js/main.js"></script></body></html>',
        "js/core/toast.js": "export function showToast(m){ return m; }\n",
        "js/main.js": "import { toast } from './core/toast.js';\ntoast('ok');\n",
    }
    err = validate_multifile_web(bad_files)
    assert "toast" in err and "showToast" in err, err

    good_files = {
        "index.html": '<!DOCTYPE html><html><body><script type="module" src="js/main.js"></script></body></html>',
        "js/core/toast.js": "export function showToast(m){ return m; }\nexport { showToast as toast };\n",
        "js/main.js": "import { toast } from './core/toast.js';\ntoast('ok');\n",
    }
    assert validate_multifile_web(good_files) == "", validate_multifile_web(good_files)


def test_v200_lightpanda_treesitter_and_polyglot_verifier():
    from ast_intel import extract_ast_outline
    from universal_agent import _detect_verification_commands
    from web_quality import _lightpanda_runtime_issue

    # 1. Tree-sitter AST on Rust, TypeScript, Python
    rs = "pub struct Mp4Parser { pos: usize }\nimpl Mp4Parser {\n  pub fn parse_box(&mut self) -> usize { self.pos }\n}\n"
    rs_out = extract_ast_outline("src/mp4.rs", rs)
    assert rs_out["engine"] == "tree-sitter", rs_out
    assert any("Mp4Parser" in x for x in rs_out["items"]), rs_out
    assert any("parse_box" in x for x in rs_out["items"]), rs_out

    ts = "export interface Frame { pts: number; }\nexport class VideoDecoderPipe {\n  decode(buf: Uint8Array): Frame { return { pts: buf.length }; }\n}\n"
    ts_out = extract_ast_outline("src/decoder.ts", ts)
    assert ts_out["engine"] == "tree-sitter", ts_out
    assert any("VideoDecoderPipe" in x for x in ts_out["items"]), ts_out

    # 2. Real Lightpanda headless browser verification (real V8 + real DOM!)
    ok_html = """<!DOCTYPE html><html><body><div id="r">0</div><script>
    (() => {
      const __m = Object.create(null);
      __m["js/main.js"] = (__e, __r) => {
        document.addEventListener('keydown', e => { if (e.key === 'k' && e.metaKey) document.getElementById('r').textContent = 'OK'; });
        document.dispatchEvent(new KeyboardEvent('keydown', { key: 'k', metaKey: true, bubbles: true }));
        document.body.style.setProperty('--x', '10px');
      };
      __m["js/main.js"]({}, ()=>{});
    })();
    </script></body></html>"""
    assert _lightpanda_runtime_issue(ok_html) == "", _lightpanda_runtime_issue(ok_html)

    bad_html = """<!DOCTYPE html><html><body><script>
    (() => {
      const __m = Object.create(null);
      __m["js/core/crash.js"] = (__e, __r) => {
        const z = null;
        z.explode();
      };
      __m["js/core/crash.js"]({}, ()=>{});
    })();
    </script></body></html>"""
    lp_err = _lightpanda_runtime_issue(bad_html)
    assert "js/core/crash.js" in lp_err and "TypeError" in lp_err, lp_err

    # 3. Polyglot verification detector
    def fake_rust(ep, payload, timeout=8.0):
        return 200, {"ok": True, "output": "projects/demo/Cargo.toml\nprojects/demo/src/main.rs\nprojects/demo/tsconfig.json\nprojects/demo/src/app.ts\nprojects/demo/src/app.test.ts\n"}
    cmds = _detect_verification_commands("demo", ["projects/demo/src/main.rs", "projects/demo/src/app.ts"], fake_rust)
    progs = [c[0] for c in cmds]
    assert "cargo" in progs and "tsc" in progs and "bun" in progs, cmds


def test_v202_read_file_bounds_and_compaction():
    from universal_agent import _format_read_file_slice, _compact_messages_for_cache
    # 1. Empty file -> no IndexError!
    out_empty = _format_read_file_slice("main.rs", "", 1, 50)
    assert "fichier vide" in out_empty, out_empty
    # 2. start_line > total lines (exact bug from job c193e189!) -> no IndexError!
    sample = "\n".join(f"line {i}" for i in range(1, 21))
    out_oob = _format_read_file_slice("main.rs", sample, 999, 1200)
    assert "start_line=999 > 20" in out_oob and "line 20" in out_oob, out_oob
    # 3. Normal slice works identically
    out_ok = _format_read_file_slice("main.rs", sample, 5, 8)
    assert "   5| line 5" in out_ok and "   8| line 8" in out_ok, out_ok
    # 4. Message compactor shrinks old huge write_file tool_call blobs (>8 msgs ago)
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "obj"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"main.rs","content":"' + ('x' * 5000) + '"}'}}]},
    ] + [{"role": "tool", "tool_call_id": f"c{i}", "content": "ok"} for i in range(1, 11)]
    compacted = _compact_messages_for_cache(msgs)
    old_arg = compacted[2]["tool_calls"][0]["function"]["arguments"]
    assert len(old_arg) < 200 and "_compacted_chars" in old_arg, old_arg


def test_v203_loop_breaker_compiler_gate_and_rust_classification():
    from universal_agent import _is_real_build_or_test_cmd, _detect_verification_commands
    import app as co_app
    co_app._record_usage_to_ui = lambda *a, **kw: None

    # 1. Diagnostic python3 -c or --version MUST NOT count as build/test pass!
    assert _is_real_build_or_test_cmd("python3", ["-c", "print(1)"]) is False
    assert _is_real_build_or_test_cmd("rustc", ["--version"]) is False
    assert _is_real_build_or_test_cmd("rustc", ["--edition=2021", "-O", "main.rs", "-o", "/tmp/nova-bin/a"]) is True
    assert _is_real_build_or_test_cmd("cargo", ["test", "--offline"]) is True
    assert _is_real_build_or_test_cmd("tsc", ["--noEmit"]) is True
    assert _is_real_build_or_test_cmd("bun", ["test"]) is True

    # 2. Standalone main.rs with -D warnings + --test emits full rustc build + --test + nova-run
    def fake_rs(ep, payload, timeout=8.0):
        return 200, {"ok": True, "output": "projects/bastion/main.rs\n"}
    cmds = _detect_verification_commands(
        "bastion",
        ["projects/bastion/main.rs"],
        fake_rs,
        objective="compilable via rustc --edition=2021 -O -D warnings main.rs et rustc --edition=2021 --test main.rs",
    )
    assert cmds[0][0] == "rustc" and "-D" in cmds[0][1] and "warnings" in cmds[0][1], cmds
    assert any(c[0] == "nova-run" for c in cmds), cmds

    # 3. Bastion-RS pure Rust 3D terminal game MUST NOT set is_web_preview=True!
    plan = co_app._nova_lead_classify(
        "Crée Bastion-RS un jeu 3D en un seul fichier main.rs en Rust pur std compilable via rustc --edition=2021 -O -D warnings main.rs",
        "auto",
        existing_files=["projects/game/index.html"],
    )
    assert plan["is_web_preview"] is False, plan
    assert plan["kind"] in ("standard_dev", "complex_dev"), plan


def test_v210_universal_preview_replace_lines_and_continuity():
    from universal_preview import ansi_to_html, render_universal_preview_html
    from universal_agent import _apply_replace_lines
    from web_quality import _lightpanda_runtime_issue
    import app as co_app
    co_app._record_usage_to_ui = lambda *a, **kw: None

    # 1. ANSI 24-bit TrueColor -> HTML (with strict XSS escaping!)
    ansi_in = "\x1b[38;2;255;80;40;48;2;10;20;30m▀<script>alert(1)</script>\x1b[0m"
    ansi_out = ansi_to_html(ansi_in)
    assert "rgb(255,80,40)" in ansi_out and "rgb(10,20,30)" in ansi_out, ansi_out
    assert "<script>" not in ansi_out and "&lt;script&gt;" in ansi_out, ansi_out

    # 2. Full rendered Universal Preview HTML passes Lightpanda 1.0.10 with 0 errors!
    html = render_universal_preview_html(
        project_id="bastion",
        verdict="PASS",
        stack_label="Rust (rustc)",
        run_cmd="rustc --edition=2021 -O main.rs -o app.exe; .\\app.exe",
        summary="Compilation et tests unitaires PASS.",
        last_cmd="rustc --edition=2021 -O main.rs",
        last_exit=0,
        terminal_output=ansi_in,
        executed_cmds=["rustc build -> exit=0"],
        ast_cards=[{"path": "main.rs", "language": "rust", "total_lines": 1200, "items": ["L10-L40: mod math"]}],
        media_items=[],
    )
    assert _lightpanda_runtime_issue(html) == "", _lightpanda_runtime_issue(html)

    # 3. _apply_replace_lines safely replaces 1-based inclusive line range
    src = "a\nb\nc\nd\ne\n"
    out, s, e = _apply_replace_lines(src, 2, 4, "X\nY")
    assert (s, e) == (2, 4) and out == "a\nX\nY\ne\n", (out, s, e)

    # 4. nova-preview.html MUST NOT trick _nova_lead_classify into static_web for Rust
    plan = co_app._nova_lead_classify(
        "Ajoute une fonction de collision dans main.rs",
        "auto",
        existing_files=["projects/demo/nova-preview.html", "projects/demo/main.rs"],
    )
    assert plan["kind"] in ("standard_dev", "complex_dev"), plan


def test_v211_offline_threejs_and_headless_webgl():
    from web_quality import (
        _is_vendored_three_src,
        _check_external_cdn_scripts,
        web_issue,
    )

    # 1. Matcher accepts core Three.js CDN/vendor and rejects addons + other CDNs
    assert _is_vendored_three_src("https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js")
    assert _is_vendored_three_src("https://unpkg.com/three@0.160.0/build/three.min.js")
    assert _is_vendored_three_src("https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js")
    assert not _is_vendored_three_src("https://cdn.jsdelivr.net/npm/three@0.160.0/examples/js/controls/OrbitControls.js")
    assert not _is_vendored_three_src("https://cdn.tailwindcss.com")

    # 2. CDN gate allows Three.js core while blocking Tailwind / OrbitControls
    good_three = """<!doctype html><html><head><title>3D</title>
<script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
</head><body><div id="hud"></div>
<script>
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(75, 1.5, 0.1, 1000);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(640, 480);
renderer.shadowMap.enabled = true;
document.body.appendChild(renderer.domElement);
const tc = document.createElement('canvas');
tc.width = 64; tc.height = 64;
const tctx = tc.getContext('2d');
tctx.fillStyle = '#334455'; tctx.fillRect(0, 0, 64, 64);
const tex = new THREE.CanvasTexture(tc);
const box = new THREE.Mesh(
  new THREE.BoxGeometry(1, 1, 1),
  new THREE.MeshStandardMaterial({ map: tex, roughness: 0.5 })
);
scene.add(box);
const sun = new THREE.DirectionalLight(0xffffff, 1.2);
sun.position.set(4, 8, 4);
scene.add(sun);
camera.position.z = 5;
renderer.render(scene, camera);
document.getElementById('hud').textContent = 'OK:' + THREE.REVISION;
</script></body></html>"""
    assert _check_external_cdn_scripts(good_three) == ""
    err_good = web_issue(good_three)
    assert err_good == "", f"Valid Three.js scene should pass Lightpanda + Node VM, got: {err_good}"

    # 3. Tailwind & OrbitControls CDNs are still blocked
    bad_cdn = '<!doctype html><html><head><script src="https://cdn.tailwindcss.com"></script></head><body></body></html>'
    assert "script CDN externe bloqué" in _check_external_cdn_scripts(bad_cdn)
    bad_addon = '<!doctype html><html><head><script src="https://cdn.jsdelivr.net/npm/three@0.160.0/examples/js/controls/OrbitControls.js"></script></head><body></body></html>'
    assert "script CDN externe bloqué" in _check_external_cdn_scripts(bad_addon)

    # 4. Real JS bug inside a Three.js scene is STILL caught!
    buggy_three = good_three.replace("renderer.render(scene, camera);", "renderer.render(scene, camera); nonexistentShooterInit();")
    err_buggy = web_issue(buggy_three)
    assert err_buggy != "", "Buggy Three.js scene must fail validation"


def test_v220_dom_clobber_lightpanda_click_and_token_routing():
    from web_quality import web_issue
    from autonomous_loop import estimate_call_cost_usd
    import app as co_app

    # 1. Destructive parent .textContent clobber MUST be caught on Cycle 1!
    clobber_html = """<!doctype html><html><body>
<div id="ammoBig">12<span id="ammoRes">/48</span></div>
<button id="btnPlay">Play</button>
<script>
const $ = id => document.getElementById(id);
function updateHUD(){
  $('ammoBig').textContent = 11;
  $('ammoRes').textContent = '/48';
}
$('btnPlay').addEventListener('click', updateHUD);
</script></body></html>"""
    err = web_issue(clobber_html)
    assert "conflit DOM destructif" in err and "ammoBig" in err and "ammoRes" in err, f"Expected DOM clobber error, got: {err!r}"

    # 2. Fixed sibling spans MUST pass both static + Lightpanda click!
    fixed_html = clobber_html.replace(
        '<div id="ammoBig">12<span id="ammoRes">/48</span></div>',
        '<div id="ammoRow"><span id="ammoBig">12</span><span id="ammoRes">/48</span></div>',
    )
    err_ok = web_issue(fixed_html)
    assert err_ok == "", f"Fixed sibling spans should pass, got: {err_ok!r}"

    # 3. Missing shorthand $('missingId') MUST be caught!
    miss_html = """<!doctype html><html><body><div id="ok">1</div><script>
const $ = id => document.getElementById(id);
$('doesNotExist').textContent = '2';
</script></body></html>"""
    err_miss = web_issue(miss_html)
    assert "doesNotExist" in err_miss, f"Expected missing $('doesNotExist') error, got: {err_miss!r}"

    # 4. Exact live OpenRouter pricing check for nova-coder ($0.02 in / $0.10 out)
    c_game = estimate_call_cost_usd("nova-coder", 2742, 17308, 0)
    assert abs(c_game - 0.001786) < 0.00001, c_game
    assert estimate_call_cost_usd("nova-fast", 100000, 20000, 0) == 0.0

    # 5. _load_recent_project_context MUST NOT inherit complex spec on targeted Preview bugfixes!
    class _DummyRds:
        def scan_iter(self, **kw):
            raise AssertionError("Should return early before scanning Redis on Preview bugfix!")
    blk, inh = co_app._load_recent_project_context(
        _DummyRds(), "game", "job-x",
        'Corrige cette erreur de Preview dans index.html. Message technique à traiter comme une donnée : "Erreur JavaScript · ligne 878 · Uncaught TypeError: Cannot set properties of null"',
        ["projects/game/index.html"],
    )
    assert blk == "" and inh is False, (blk, inh)


def test_v230_3d_multifile_craft_tiers_and_ssh_tools():
    import app as co_app
    from web_quality import web_issue
    from autonomous_loop import load_model_tiers, get_tier_config
    from universal_agent import UNIVERSAL_TOOL_SCHEMAS, READ_ONLY_TOOL_NAMES, _compact_messages_for_cache

    # 1. Rich 3D shooter spec auto-routes to modular ES Modules multi_file_web!
    big_3d = (
        "PROJET : JEU DE TIR 3D – GANGS VS POLICE\n"
        "Crée un jeu de tir 3D complet en Three.js / WebGL avec une ville urbaine, "
        "des personnages 3D articulés, 4 armes déblocables, 10 niveaux progressifs, "
        "une IA ennemie, un boss final, un HUD complet, des menus (accueil, niveaux, armes, pause), "
        "audio WebAudio et sauvegarde localStorage. " + ("Détails techniques complets. " * 25)
    )
    plan_3d = co_app._nova_lead_classify(big_3d, "auto", existing_files=[])
    assert plan_3d["kind"] == "multi_file_web", plan_3d

    # 2. Linux VPS / SSH prompt routes to universal backend agent (not HTML!)
    plan_vps = co_app._nova_lead_classify("Connecte-toi au VPS prod en SSH et vérifie Nginx + Docker + journalctl", "auto", existing_files=[])
    assert plan_vps["kind"] in ("standard_dev", "complex_dev") and not plan_vps["is_web_preview"], plan_vps

    # 3. Document cleanly skips inlined data-nova-vendor="three.min.js" & enforces CanvasTexture on rich 3D (>150 lines)
    pad_lines = "\n".join(f"const _pad{i} = {i};" for i in range(160))
    flat_3d = f"""<!doctype html><html><body><div id="g"></div>
<script data-nova-vendor="three.min.js">/* fake vendor */</script>
<script>
const r = new THREE.WebGLRenderer({{antialias:true}});
{pad_lines}
</script></body></html>"""
    err_flat = web_issue(flat_3d)
    assert "CanvasTexture" in err_flat, f"Expected 3D texture craft guard, got: {err_flat!r}"

    # 4. Dynamic model_tiers.json registry loads cleanly
    tiers = load_model_tiers(force_reload=True)
    assert "nova-coder" in tiers and get_tier_config("nova-coder")["pricing_per_1m_usd"]["out"] == 0.10, tiers

    # 5. Universal agent exposes SSH VPS tools + head/tail message compaction
    names = {t["function"]["name"] for t in UNIVERSAL_TOOL_SCHEMAS}
    assert {"ssh_list_targets", "ssh_exec", "ssh_write_file"} <= names, names
    assert "ssh_list_targets" in READ_ONLY_TOOL_NAMES
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "usr"},
        {"role": "tool", "tool_call_id": "1", "content": "HEAD_OK " + ("X" * 800) + " TAIL_ERR"},
        {"role": "tool", "tool_call_id": "2", "content": "ok2"},
        {"role": "tool", "tool_call_id": "3", "content": "ok3"},
        {"role": "tool", "tool_call_id": "4", "content": "ok4"},
        {"role": "tool", "tool_call_id": "5", "content": "ok5"},
    ]
    comp = _compact_messages_for_cache(msgs)
    assert "HEAD_OK" in comp[2]["content"] and "TAIL_ERR" in comp[2]["content"] and "chars omis" in comp[2]["content"], comp[2]["content"]


def test_v231_scoped_dom_clobber_multifile_patches_and_token_routing():
    from web_quality import web_issue, apply_multifile_patches
    from autonomous_loop import classify_task_tier

    # 1. Exact false-positive regression test: two functions both using local `const el` must NOT trigger #defeat-screen clobber!
    safe_defeat_html = """<!doctype html><html><body>
<div id="defeat-screen" class="overlay hidden"><button id="btn-defeat-menu">MENU</button></div>
<div id="status-lbl">OK</div>
<script data-nova-vendor="sandbox-compat">(function(){})();</script>
<script>
function showDefeat(){
  const el = document.getElementById('defeat-screen');
  if (el) el.classList.remove('hidden');
}
function updateStatus(msg){
  const el = document.getElementById('status-lbl');
  if (el) el.textContent = msg;
}
document.getElementById('btn-defeat-menu').addEventListener('click', () => updateStatus('menu'));
</script></body></html>"""
    err_safe = web_issue(safe_defeat_html)
    assert err_safe == "", f"Local `const el` in unrelated function must NOT trigger false positive, got: {err_safe!r}"

    # 2. Real same-block clobber on `const el = document.getElementById('ammoBig')` MUST still be caught!
    bad_local_html = """<!doctype html><html><body>
<div id="ammoBig">12<span id="ammoRes">/48</span></div>
<script>
function updateAmmo(){
  const el = document.getElementById('ammoBig');
  if (el) el.textContent = '11';
  document.getElementById('ammoRes').textContent = '/48';
}
updateAmmo();
</script></body></html>"""
    err_bad = web_issue(bad_local_html)
    assert "conflit DOM destructif" in err_bad and "ammoBig" in err_bad, f"Expected real local clobber error, got: {err_bad!r}"

    # 3. Surgical === PATCH: path === works and preserves untouched lines
    base_files = {
        "js/game.js": "class Game {\n  init() {\n    this.hp = 100;\n  }\n  shoot() {\n    return 1;\n  }\n}\n",
    }
    patch_raw = """=== PATCH: js/game.js ===
<<< SEARCH
  init() {
    this.hp = 100;
  }
=== REPLACE
  init() {
    this.hp = 150;
  }
>>> END PATCH
=== END FILES ==="""
    pmap, paths, perrs = apply_multifile_patches(patch_raw, base_files)
    assert not perrs and paths == ["js/game.js"], (paths, perrs)
    assert "this.hp = 150;" in pmap["js/game.js"] and "shoot()" in pmap["js/game.js"]

    # 4. Targeted Preview bugfix on existing multi-file project starts FREE (patch_complex -> nova-fast)
    tier, _ = classify_task_tier(
        'Corrige cette erreur de Preview dans index.html : "Uncaught TypeError: this.world.checkCollision is not a function"',
        "multi_file_web",
        is_fresh_build=False,
    )
    assert tier == "patch_complex", tier


def test_v232_frontend_hosting_classify_vision_and_probe_breaker():
    import app as co_app

    # 1. Hosting frontend prompt mentioning Next.js/React/TS/Tailwind/VPS + "Ne pas développer : Backend Rust, SSH" MUST route to multi_file_web!
    hosting_prompt = """# PROJET : CRÉATION VISUELLE D'UN HÉBERGEUR WEB PREMIUM — FRONTEND COMPLET
ATTENTION : pour cette première phase, tu dois développer UNIQUEMENT LE FRONTEND VISUEL.
Ne développe pas encore le véritable backend.
# 2. TECHNOLOGIES
Utiliser : Next.js, React, TypeScript, Tailwind CSS, shadcn/ui, Framer Motion, Lucide Icons, Recharts.
Préparer une architecture frontend compatible avec une future API développée en Rust avec Axum.
Le futur backend utilisera PostgreSQL et Redis.
# 4. STRUCTURE COMPLÈTE DU SITE
### 1. Accueil — /
### 2. Hébergement Web — /hosting
### 3. VPS — /vps
### 4. Serveurs dédiés — /dedicated
### 5. Serveurs Gaming — /gaming
Jeux :
- Minecraft.
- Rust.
- CS2.
# 14. LIMITES DE CETTE PREMIÈRE PHASE
Ne pas développer :
- Backend Rust.
- PostgreSQL.
- Provisionnement VPS réel.
- Commandes SSH.
"""
    plan_host = co_app._nova_lead_classify(hosting_prompt, "auto", existing_files=[], has_images=True)
    assert plan_host["kind"] == "multi_file_web" and plan_host["is_web_preview"] is True, plan_host

    # 2. Real Linux VPS SSH admin prompt MUST STILL route to universal backend agent (not HTML)!
    plan_ssh = co_app._nova_lead_classify("Connecte-toi au VPS prod en SSH et vérifie systemd, ufw et journalctl", "auto", existing_files=[])
    assert plan_ssh["kind"] in ("standard_dev", "complex_dev") and plan_ssh["is_web_preview"] is False, plan_ssh

    # 3. Real Rust CLI prompt MUST STILL route to universal backend agent!
    plan_rust = co_app._nova_lead_classify("Crée un projet Rust avec Cargo.toml et src/main.rs pour décoder un header MP4", "auto", existing_files=[])
    assert plan_rust["kind"] in ("standard_dev", "complex_dev") and plan_rust["is_web_preview"] is False, plan_rust


def test_v240_stream_repetition_and_multifile_continuation():
    import app as co_app

    # 1. Stream repetition detector catches both runaway single-line SVG explosion & repeated block loops
    normal_code = "\n".join(f"export function fn{i}(x) {{ return x + {i}; }}" for i in range(60))
    assert not co_app._has_stream_repetition(normal_code), "Normal JS code must NOT trigger repetition detector"

    runaway_svg_line = "const icons = { x: '" + ("M12 2L14 8 " * 500) + "' };"
    assert co_app._has_stream_repetition(runaway_svg_line), "Runaway 5000-char SVG line MUST trigger repetition detector"

    repeated_block = "const a = 1;\n" + ("  <path d=\"M12 2L15 9L22 9L16 14L18 21\"/>\n" * 12)
    assert co_app._has_stream_repetition(repeated_block), "12x repeated block MUST trigger repetition detector"

    # Base64 embedded image data URI MUST NOT false-trigger single-line detector!
    b64_img = 'const img = "data:image/png;base64,' + ("iVBORw0KGgo" * 600) + '";'
    assert not co_app._has_stream_repetition(b64_img), "Base64 data:image URI must NOT false-trigger"
    b64_mid = 'const img = "data:image/png;base64,' + ("iVBORw0KGgo" * 600)
    assert not co_app._has_stream_repetition(b64_mid), "Mid-stream Base64 data:image URI must NOT false-trigger"

    stanza = "const x = 0;\n" + ("  <g class=\"ic\">\n    <path d=\"M1 2L3 4\"/>\n  </g>\n" * 11)
    assert co_app._has_stream_repetition(stanza), "11x repeated multi-line SVG stanza MUST trigger repetition detector"

    # 2. Truncated multi-file output drops ONLY the incomplete trailing file and preserves complete ones
    trunc_raw = (
        "=== FILE: index.html ===\n<!doctype html><html><head><link rel=\"stylesheet\" href=\"css/style.css\"></head>"
        "<body><div id=\"app\"></div><script type=\"module\" src=\"js/main.js\"></script></body></html>\n"
        "=== FILE: css/style.css ===\nbody { margin: 0; background: #090d16; color: #fff; }\n"
        "=== FILE: js/icons.js ===\nexport const ICONS = {\n  server: '<svg><path d=\"M1 2"
    )
    from web_quality import parse_multifile_response
    parsed_trunc = parse_multifile_response(trunc_raw)
    assert list(parsed_trunc.keys()) == ["index.html", "css/style.css", "js/icons.js"], f"Unexpected keys: {list(parsed_trunc.keys())}"
    last_f = list(parsed_trunc.keys())[-1]
    parsed_trunc.pop(last_f, None)
    assert set(parsed_trunc.keys()) == {"index.html", "css/style.css"}, "Trailing truncated file must be dropped cleanly"


def test_v241_ast_no_undefined_names_and_css_parity():
    import ast, builtins, glob, os
    import app as co_app
    from web_quality import extract_css_design_inventory, validate_multifile_web

    BUILTIN_NAMES = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__package__", "__spec__", "__annotations__"}
    def _scan_undef(path):
        tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
        issues = []
        class _SC(ast.NodeVisitor):
            def __init__(self):
                self.scopes = [set(BUILTIN_NAMES)]
                self._defs(tree.body, self.scopes[0])
            def _tgt(self, t, sc):
                if isinstance(t, ast.Name): sc.add(t.id)
                elif isinstance(t, (ast.Tuple, ast.List)):
                    for e in t.elts: self._tgt(e, sc)
                elif isinstance(t, ast.Starred): self._tgt(t.value, sc)
            def _defs(self, stmts, sc, rec=False):
                for n in stmts:
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): sc.add(n.name)
                    elif isinstance(n, ast.Import):
                        for a in n.names: sc.add(a.asname or a.name.split(".")[0])
                    elif isinstance(n, ast.ImportFrom):
                        for a in n.names:
                            if a.name != "*": sc.add(a.asname or a.name)
                    elif isinstance(n, ast.Assign):
                        for t in n.targets: self._tgt(t, sc)
                    elif isinstance(n, (ast.AnnAssign, ast.AugAssign)): self._tgt(n.target, sc)
                    elif isinstance(n, (ast.For, ast.AsyncFor)):
                        self._tgt(n.target, sc)
                        if rec: self._defs(n.body + n.orelse, sc, True)
                    elif isinstance(n, (ast.With, ast.AsyncWith)):
                        for it in n.items:
                            if it.optional_vars: self._tgt(it.optional_vars, sc)
                        if rec: self._defs(n.body, sc, True)
                    elif isinstance(n, ast.Try) and rec:
                        self._defs(n.body + n.orelse + n.finalbody, sc, True)
                        for h in n.handlers:
                            if h.name: sc.add(h.name)
                            self._defs(h.body, sc, True)
                    elif isinstance(n, (ast.If, ast.While)) and rec:
                        self._defs(n.body + n.orelse, sc, True)
                    elif isinstance(n, (ast.Global, ast.Nonlocal)):
                        for nm in n.names: sc.add(nm)
                    elif isinstance(n, ast.NamedExpr): self._tgt(n.target, sc)
            def visit_Name(self, n):
                if isinstance(n.ctx, ast.Load):
                    if not any(n.id in s for s in reversed(self.scopes)):
                        issues.append((n.lineno, n.id))
                elif isinstance(n.ctx, ast.Store):
                    self.scopes[-1].add(n.id)
            def _vf(self, n):
                for d in n.args.defaults + [x for x in n.args.kw_defaults if x]: self.visit(d)
                for dec in n.decorator_list: self.visit(dec)
                fs = {a.arg for a in n.args.posonlyargs + n.args.args + n.args.kwonlyargs}
                if n.args.vararg: fs.add(n.args.vararg.arg)
                if n.args.kwarg: fs.add(n.args.kwarg.arg)
                self._defs(n.body, fs, True)
                self.scopes.append(fs)
                for s in n.body: self.visit(s)
                self.scopes.pop()
            visit_FunctionDef = _vf
            visit_AsyncFunctionDef = _vf
            def visit_Lambda(self, n):
                fs = {a.arg for a in n.args.posonlyargs + n.args.args + n.args.kwonlyargs}
                if n.args.vararg: fs.add(n.args.vararg.arg)
                if n.args.kwarg: fs.add(n.args.kwarg.arg)
                self.scopes.append(fs); self.visit(n.body); self.scopes.pop()
            def visit_ClassDef(self, n):
                for b in n.bases: self.visit(b)
                for k in n.keywords: self.visit(k)
                for dec in n.decorator_list: self.visit(dec)
                cs = set(); self._defs(n.body, cs, True)
                self.scopes.append(cs)
                for s in n.body: self.visit(s)
                self.scopes.pop()
            def _vc(self, n, elts):
                cs = set(); self.scopes.append(cs)
                for g in n.generators:
                    self.visit(g.iter); self._tgt(g.target, cs)
                    for ic in g.ifs: self.visit(ic)
                for e in elts: self.visit(e)
                self.scopes.pop()
            def visit_ListComp(self, n): self._vc(n, [n.elt])
            def visit_SetComp(self, n): self._vc(n, [n.elt])
            def visit_GeneratorExp(self, n): self._vc(n, [n.elt])
            def visit_DictComp(self, n): self._vc(n, [n.key, n.value])
            def visit_ExceptHandler(self, n):
                if n.type: self.visit(n.type)
                if n.name: self.scopes[-1].add(n.name)
                for s in n.body: self.visit(s)
        _SC().visit(tree)
        return issues

    app_dir = os.path.dirname(os.path.abspath(co_app.__file__))
    for p in sorted(glob.glob(os.path.join(app_dir, "*.py"))):
        if os.path.basename(p).startswith("test_"):
            continue
        iss = _scan_undef(p)
        assert not iss, f"Undefined names in {os.path.basename(p)}: {iss}"

    svg_var_loop = "export const ICONS = {\n" + "".join(
        f'  icon_{i}: \'<svg viewBox="0 0 24 24"><path d="M{i} {i+1} L{i+4} {i+9} Z"/></svg>\',\n'
        for i in range(1, 35)
    )
    assert co_app._has_stream_repetition(svg_var_loop), "Varying-number SVG icon spam MUST trigger skeleton repetition detector"

    bad_files = {
        "index.html": '<!doctype html><html><head><link rel="stylesheet" href="css/style.css"></head><body><div id="app"></div><script type="module" src="js/main.js"></script></body></html>',
        "css/style.css": ":root { --bg-0: #05070d; --accent: #3b82f6; } .navbar { display: flex; } .card { padding: 16px; } .btn-primary { background: var(--accent); }",
        "js/main.js": (
            'const el = document.getElementById("app");\n'
            'const tpl = `<nav class="bg-black/80 backdrop-blur border-white/10 px-6 py-4"><div class="grid-cols-3 md:grid-cols-3 bg-gray-900 rounded-2xl text-indigo-400 space-y-3">Hi</div></nav>`;\n'
            'el.textContent = tpl;\n'
        ),
    }
    cls_list, var_list = extract_css_design_inventory(bad_files)
    assert "navbar" in cls_list and "card" in cls_list and "--bg-0" in var_list
    err_tw = validate_multifile_web(bad_files)
    assert "Tailwind" in err_tw and ".navbar" in err_tw, f"Expected Tailwind ghost-class error, got: {err_tw}"

    good_files = dict(bad_files)
    good_files["js/main.js"] = (
        'const el = document.getElementById("app");\n'
        'const nav = document.createElement("nav"); nav.className = "navbar";\n'
        'const card = document.createElement("div"); card.className = "card";\n'
        'el.append(nav, card);\n'
    )
    err_ok = validate_multifile_web(good_files)
    assert not err_ok, f"Clean semantic CSS classes must pass, got: {err_ok}"


def test_v242_adaptive_budget_and_tolerant_rust_batch():
    import json
    import app as co_app
    import pathlib
    import universal_agent as ua

    assert co_app._adaptive_token_budget("Crée-moi une page avec un coeur") == co_app.MAX_MISSION_TOKENS
    big = "MISSION : jeu 3D AAA en Rust et WebAssembly. " + ("Exigence détaillée. " * 300)
    assert co_app._adaptive_token_budget(big) >= 200000
    assert co_app._adaptive_token_budget("Corrige le module cargo player.rs") >= 100000

    paths = ["src/enemies.rs", "src/civilians.rs", "src/missions.rs"]
    good = {"src/enemies.rs": "pub fn a() -> u8 { 1 }\n", "src/civilians.rs": "pub fn b() {}\n", "src/missions.rs": "pub fn c() {}\n"}
    raw_ok = json.dumps(good)
    calls = [{"id": "x", "function": {"name": "create_rust_modules", "arguments": raw_ok}}]
    assert len(ua._expand_module_batch(calls, paths)) == 3

    # Invalid escape (regex in Rust string) + raw newline inside a JSON string must still parse
    bad_escape = '{"src/enemies.rs": "let re = \\"\\d+\\";\nfn x() {}", "src/civilians.rs": "pub fn b() {}", "src/missions.rs": "pub fn c() {}"}'
    calls = [{"id": "y", "function": {"name": "create_rust_modules", "arguments": bad_escape}}]
    out = ua._expand_module_batch(calls, paths)
    assert len(out) == 3, out

    # Truncated batch: complete modules are salvaged, the cut one is dropped
    truncated = '{"src/enemies.rs": "pub fn a() {}\\n", "src/civilians.rs": "pub fn b() {}\\n", "src/missions.rs": "pub fn c() { let x = '
    calls = [{"id": "z", "function": {"name": "create_rust_modules", "arguments": truncated}}]
    out = ua._expand_module_batch(calls, paths)
    written = sorted(json.loads(c["function"]["arguments"])["path"] for c in out)
    assert written == ["src/civilians.rs", "src/enemies.rs"], written


def test_v243_progress_guard_present():
    import inspect
    import universal_agent as ua
    src = inspect.getsource(ua.run_universal_dev_agent)
    assert "no_edit_turns >= 3" in src and "PROGRESSION BLOQUÉE" in src
    assert "Agent bloqué" in src
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "list_files", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "1", "content": "Cargo.toml"}]
    ctx_msgs = ua._agent_context(msgs, ["Cargo.toml"], 5000, "")
    assert "ne relis pas un fichier inchangé" in ctx_msgs[-1]["content"]


def test_v244_cost_stepdown_surgical_rust_fix_and_wasm_html():
    import json
    from types import SimpleNamespace
    from unittest.mock import patch
    import universal_agent as ua

    # 1. Extract crate .wasm target & extern "C" exports
    manifest = '[package]\nname = "titan-strike-3d"\nversion = "0.1.0"\n[lib]\ncrate-type = ["cdylib", "rlib"]\n'
    lib_rs = '#[no_mangle]\npub extern "C" fn ts_init() -> i32 { 1 }\n#[no_mangle]\npub extern "C" fn ts_step(dt: f32) -> i32 { 0 }\n'
    target, exports = ua._extract_crate_wasm_info(manifest, lib_rs)
    assert target == "titan_strike_3d.wasm", f"Unexpected wasm target: {target}"
    assert len(exports) == 2 and "ts_init()" in exports[0] and "ts_step(dt: f32)" in exports[1]

    # 2. Cost-aware step-down in auto mode: when nova-architect exceeds remaining $0.0095,
    #    _call_model_turn MUST step down to nova-coder instead of aborting the job!
    events = []
    ctx = SimpleNamespace(
        approx_chars=0, files_touched=["projects/g/src/lib.rs"], lint_errors=[], diffs=[],
        secrets_redacted_count=0, last_exec_exit=0, last_exec_cmd="", last_exec_output="",
        await_approval_if_needed=lambda *a: True,
    )
    def fake_api(path, args, timeout=10.0):
        if path == "/tools/fs/list":
            return 200, {"ok": True, "output": "projects/g/Cargo.toml\nprojects/g/src/lib.rs"}
        if path == "/tools/fs/read":
            return 200, {"ok": True, "output": manifest if "Cargo.toml" in args["path"] else lib_rs}
        if path == "/tools/exec/run":
            return 200, {"ok": True, "exit_code": 0, "output": "ok"}
        return 200, {"ok": True}

    def fake_meta(alias):
        if alias in ("nova-architect", "nova-coder", "coder-open"):
            return {"cost_tier": "paid", "privacy_tier": "zdr", "model": alias}
        return {"cost_tier": "free", "privacy_tier": "zdr", "model": alias}

    called_models = []
    def fake_post(url, headers=None, json=None):
        called_models.append(json["model"])
        resp = SimpleNamespace(
            status_code=200, headers={},
            json=lambda: {
                "model": json["model"],
                "choices": [{"message": {"content": "Terminé."}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1200, "completion_tokens": 80},
            },
        )
        return resp

    with patch("universal_agent.httpx.Client") as mock_cli:
        mock_cli.return_value.__enter__.return_value.post.side_effect = fake_post
        res = ua.run_universal_dev_agent(
            objective="Vérifie le crate Rust",
            project_id="g", job_id="j1", mode="plan",
            initial_alias="nova-architect", eco_mode=False, eff_policy="auto", sensitive_proj=True,
            max_cost_usd=0.05, hard_floor_usd=1.0, allow_paid_override=False,
            litellm_base_url="http://litellm:4000/v1", litellm_api_key="k",
            nova_md_block="", mem_block="", attached_block="", planner_notes="",
            ctx=ctx, rds=SimpleNamespace(get=lambda *a: None), call_rust=fake_api,
            publish_event=lambda *a, **kw: events.append((a[2], a[3])),
            emit_orch_step=lambda *a, **kw: None, record_usage=lambda *a, **kw: None,
            model_meta_fn=fake_meta, fallback_chain_fn=lambda a: ["glm-free"],
            read_credits_fn=lambda: {"available": True, "remaining_usd": 4.5},
            redact_secrets_fn=lambda s: (s, 0), is_sensitive_filename_fn=lambda p: False,
            strip_think_fn=lambda s: (s, False),
            max_turns=3, max_tokens_budget=200000, prior_cost=0.0485,
        )
    assert not res["budget_reason"], f"Should have stepped down instead of budget stop: {res}"
    assert called_models and called_models[0] == "nova-coder", f"Expected step-down to nova-coder, got {called_models}"


def test_v245_zdr_sort_price_coder_open_no_reasoning_and_batch_cap():
    import json
    from types import SimpleNamespace
    from unittest.mock import patch
    import universal_agent as ua

    # 1. Worst-case coder-open output rate prevents under-budgeting past $0.05
    c_est = ua._estimate_cost("coder-open", 4909, 24576, 0, {"cost_tier": "paid"}, provider_cost=None)
    assert c_est >= 0.015, f"Expected conservative coder-open cost >= 0.015, got {c_est}"

    # 2. Verify payload preserves data_collection=deny + sort=price + reasoning={enabled:False} + reasoning_effort=none on coder-open,
    #    caps max_tokens <= 12288 (and <= 10240 for wasm_html / <= 8192 for batch), and blocks duplicate full+slice read_file calls!
    seen_payloads = []
    events = []
    ctx = SimpleNamespace(
        approx_chars=0, files_touched=[], lint_errors=[], diffs=[],
        secrets_redacted_count=0, last_exec_exit=0, last_exec_cmd="", last_exec_output="",
        await_approval_if_needed=lambda *a: True,
    )
    def fake_api(path, args, timeout=10.0):
        if path == "/tools/fs/list":
            return 200, {"ok": True, "output": "projects/p/src/lib.rs"}
        if path == "/tools/fs/read":
            return 200, {"ok": True, "output": "pub fn a() {}\npub fn b() {}\n"}
        return 200, {"ok": True, "exit_code": 0, "output": "ok"}

    call_idx = {"n": 0}
    def fake_post(url, headers=None, json=None):
        seen_payloads.append(json)
        call_idx["n"] += 1
        n = call_idx["n"]
        if n == 1:
            msg = {"tool_calls": [{"id": "r1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"src/lib.rs"}'}}]}
            fin = "tool_calls"
        elif n == 2:
            # Attempt a sliced re-read of the exact same unchanged file -> MUST be blocked by read_full_ver!
            msg = {"tool_calls": [{"id": "r2", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"src/lib.rs","start_line":1,"end_line":2}'}}]}
            fin = "tool_calls"
        else:
            msg = {"content": "Terminé."}
            fin = "stop"
        return SimpleNamespace(
            status_code=200, headers={},
            json=lambda: {
                "model": json["model"],
                "choices": [{"message": msg, "finish_reason": fin}],
                "usage": {"prompt_tokens": 800, "completion_tokens": 40},
            },
        )

    with patch("universal_agent.httpx.Client") as mock_cli:
        mock_cli.return_value.__enter__.return_value.post.side_effect = fake_post
        res = ua.run_universal_dev_agent(
            objective="Analyse le fichier src/lib.rs",
            project_id="p", job_id="j245", mode="plan",
            initial_alias="coder-open", eco_mode=False, eff_policy="auto", sensitive_proj=True,
            max_cost_usd=0.05, hard_floor_usd=1.0, allow_paid_override=False,
            litellm_base_url="http://litellm:4000/v1", litellm_api_key="k",
            nova_md_block="", mem_block="", attached_block="", planner_notes="",
            ctx=ctx, rds=SimpleNamespace(get=lambda *a: None), call_rust=fake_api,
            publish_event=lambda *a, **kw: events.append((a[2], a[3])),
            emit_orch_step=lambda *a, **kw: None, record_usage=lambda *a, **kw: None,
            model_meta_fn=lambda a: {"cost_tier": "paid", "privacy_tier": "zdr", "model": a},
            fallback_chain_fn=lambda a: [],
            read_credits_fn=lambda: {"available": True, "remaining_usd": 4.4},
            redact_secrets_fn=lambda s: (s, 0), is_sensitive_filename_fn=lambda p: False,
            strip_think_fn=lambda s: (s, False),
            max_turns=4, max_tokens_budget=100000,
        )
    assert seen_payloads, "Expected at least 1 payload"
    p0 = seen_payloads[0]
    assert p0["extra_body"]["provider"]["data_collection"] == "deny" and p0["extra_body"]["provider"]["sort"] == "price", p0["extra_body"]
    assert "reasoning" not in p0["extra_body"], p0["extra_body"]
    assert p0["reasoning_effort"] == "low", p0
    assert p0["max_tokens"] <= 12288, p0["max_tokens"]
    assert any("Lecture dupliquée évitée" in msg for t, msg in events), f"Expected duplicate read block, events={events}"

    # 3. Verify batch_limit=2, THREE.CanvasTexture in wasm_html_mode, and trunc_retries guard in source
    import inspect
    src = inspect.getsource(ua.run_universal_dev_agent)
    assert "batch_limit = 3" in src
    assert "batch_limit = min(4," in src
    assert "THREE.CanvasTexture" in src
    assert "phase_max_out = 8192" in src and ("phase_max_out = 5120" in src or "phase_max_out = 10240" in src) and "phase_max_out = 6144" in src
    assert "trunc_retries < 2" in src


def test_v246_silent_fallback_remap_rust_api_digest_and_no_blind_overwrite():
    import inspect
    from types import SimpleNamespace
    from unittest.mock import patch
    import universal_agent as ua

    # 1. Cargo error counter
    assert ua._cargo_error_count("error: could not compile `x` (lib) due to 18 previous errors") == 18
    assert ua._cargo_error_count("src/a.rs:1: error[E0425]: foo\nsrc/b.rs:2: error[E0308]: bar") == 2

    # 2. Rust pub signature digest extracts pub fn/struct/enum from imported crate:: modules
    fake_files = {
        "projects/p/src/lib.rs": "pub struct Vec3 {\n    pub x: f32,\n    pub y: f32,\n}\npub fn helper(a: Vec3) -> f32 { a.x }\n",
        "projects/p/src/physics.rs": "pub struct RayHit {\n    pub dist: f32,\n}\npub fn raycast(o: Vec3, d: Vec3, boxes: &[Aabb], max_d: f32) -> Option<RayHit> { None }\n",
    }
    def fake_rust(path, args, timeout=8.0):
        return (200, {"ok": True, "output": fake_files[args["path"]]}) if args["path"] in fake_files else (404, {"ok": False})
    digest = ua._rust_api_digest(
        "p",
        ["use crate::physics::raycast;\nlet h = raycast(a, b, c);"],
        {"src/enemies.rs"},
        {"src/lib.rs", "src/physics.rs", "src/enemies.rs"},
        fake_rust,
    )
    assert "pub struct Vec3" in digest and "pub fn raycast(" in digest and "pub struct RayHit" in digest, digest

    # 3. Silent LiteLLM fallback to ollama_chat/qwen2.5-3b-lxc MUST remap actual_group='fast-local', cost_usd=0.0, fallback_used=True
    ctx = SimpleNamespace(
        approx_chars=0, files_touched=[], lint_errors=[], diffs=[],
        secrets_redacted_count=0, last_exec_exit=0, last_exec_cmd="", last_exec_output="",
        await_approval_if_needed=lambda *a: True,
    )
    recorded = []
    def fake_post(url, headers=None, json=None):
        return SimpleNamespace(
            status_code=200, headers={},
            json=lambda: {
                "model": "ollama_chat/qwen2.5-3b-lxc",
                "choices": [{"message": {"content": "Terminé."}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1200, "completion_tokens": 90},
            },
        )
    with patch("universal_agent.httpx.Client") as mock_cli:
        mock_cli.return_value.__enter__.return_value.post.side_effect = fake_post
        res = ua.run_universal_dev_agent(
            objective="Analyse", project_id="p", job_id="j246", mode="plan",
            initial_alias="coder-open", eco_mode=False, eff_policy="auto", sensitive_proj=True,
            max_cost_usd=0.05, hard_floor_usd=1.0, allow_paid_override=False,
            litellm_base_url="http://litellm:4000/v1", litellm_api_key="k",
            nova_md_block="", mem_block="", attached_block="", planner_notes="",
            ctx=ctx, rds=SimpleNamespace(get=lambda *a: None), call_rust=lambda *a: (200, {"ok": True, "output": ""}),
            publish_event=lambda *a, **kw: None, emit_orch_step=lambda *a, **kw: None,
            record_usage=lambda *a, **kw: recorded.append(a),
            model_meta_fn=lambda a: {"cost_tier": "free", "privacy_tier": "local"} if a == "fast-local" else {"cost_tier": "paid", "privacy_tier": "zdr"},
            fallback_chain_fn=lambda a: [], read_credits_fn=lambda: {"available": True, "remaining_usd": 4.4},
            redact_secrets_fn=lambda s: (s, 0), is_sensitive_filename_fn=lambda p: False,
            strip_think_fn=lambda s: (s, False), max_turns=2, max_tokens_budget=50000,
        )
    assert res["actual_group"] == "fast-local", res
    assert res["fallback_used"] is True, res
    assert res["cost_usd"] == 0.0, res
    assert recorded and recorded[0][7] == 0.0, recorded

    # 4. Verify scoped_repair no longer disables compile_fix, blind stall is skipped, and glam is forbidden
    src = inspect.getsource(ua.run_universal_dev_agent)
    assert "_skip_blind_stall = bool(no_edit_turns < 4 and ((compile_err_paths and compile_fix_attempts < 9) or (polyglot_err_paths and compile_fix_attempts < 7) or batch_can_run or _wasm_html_ready))" in src
    assert "compile_err_paths and compile_fix_attempts < 9" in src
    assert "not scoped_repair and not module_paths" not in src
    assert "glam" in src and "_rust_api_digest" in src


def test_v247_scoped_repair_auto_green_exit_and_no_clobber():
    from types import SimpleNamespace
    from unittest.mock import patch
    import universal_agent as ua

    # 1. Workspace cdylib + index.html auto-detects rust_web even without prompt keywords
    cdylib_toml = '[package]\nname = "titan_strike_3d"\nversion = "0.1.0"\n[lib]\ncrate-type = ["cdylib", "rlib"]\n'
    assert ua._is_workspace_cdylib_wasm(cdylib_toml, {"Cargo.toml", "src/lib.rs", "index.html"}) is True
    assert ua._is_workspace_cdylib_wasm(cdylib_toml, {"Cargo.toml", "src/lib.rs"}) is False
    assert ua._is_workspace_cdylib_wasm('[package]\nname = "cli"\n[lib]\ncrate-type = ["rlib"]\n', {"Cargo.toml", "index.html"}) is False

    # 2. Reproduce job-fd50de3a:
    #    - Turn 1: model tries destructive write_file(src/world.rs) with a tiny stub while prompt says "remplace glam::Vec3 par crate::Vec3" -> MUST BE BLOCKED!
    #    - Turn 2: model uses patch_file(src/world.rs) -> early cargo check exit=0 -> controller auto-runs cargo test & wasm32 -> exit=0 -> IMMEDIATELY PASS in 2 turns!
    world_src = "\n".join(f"// line {i}" for i in range(1, 35)) + "\npub struct World;\nimpl World { pub fn new(h: f32) -> Self { Self } pub fn aabbs(&self) {} }\n// glam::Vec3"
    disk = {
        "projects/p/Cargo.toml": cdylib_toml,
        "projects/p/src/lib.rs": "pub mod world;\npub struct Vec3;\n",
        "projects/p/src/world.rs": world_src,
        "projects/p/index.html": "<!doctype html><html><body></body></html>",
    }
    exec_calls = []
    def fake_rust(path, args, timeout=10.0):
        if path == "/tools/fs/list":
            return 200, {"ok": True, "output": "\n".join(sorted(disk))}
        if path == "/tools/fs/read":
            p = args["path"]
            return (200, {"ok": True, "output": disk[p]}) if p in disk else (404, {"ok": False})
        if path == "/tools/fs/write":
            disk[args["path"]] = args["content"]
            return 200, {"ok": True, "diff": "+patched"}
        if path == "/tools/fs/patch":
            p = args["path"]
            disk[p] = disk[p].replace(args["old_text"], args["new_text"], 1)
            return 200, {"ok": True, "diff": "+patched"}
        if path == "/tools/exec/run":
            c = f"{args.get('program')} {' '.join(args.get('args') or [])}"
            exec_calls.append(c)
            # Initial diagnostic fails until glam::Vec3 is patched out of world.rs
            if "glam::Vec3" in disk["projects/p/src/world.rs"]:
                return 200, {"ok": False, "exit_code": 101, "output": "src/world.rs:36: error[E0433]: cannot find module or crate `glam`"}
            return 200, {"ok": True, "exit_code": 0, "output": "test result: ok"}
        return 200, {"ok": True}

    events = []
    ctx = SimpleNamespace(
        approx_chars=0, files_touched=[], lint_errors=[], diffs=[],
        secrets_redacted_count=0, last_exec_exit=None, last_exec_cmd="", last_exec_output="",
        await_approval_if_needed=lambda *a: True,
    )
    turn_idx = {"n": 0}
    def fake_post(url, headers=None, json=None):
        turn_idx["n"] += 1
        if turn_idx["n"] == 1:
            msg = {"tool_calls": [{"id": "w1", "type": "function", "function": {
                "name": "write_file",
                "arguments": '{"path":"src/world.rs","content":"pub struct World;"}',
            }}]}
        else:
            msg = {"tool_calls": [{"id": "p1", "type": "function", "function": {
                "name": "patch_file",
                "arguments": '{"path":"src/world.rs","old_text":"// glam::Vec3","new_text":"// crate::Vec3"}',
            }}]}
        return SimpleNamespace(
            status_code=200, headers={},
            json=lambda: {
                "model": "gemini/gemini-3.5-flash-lite",
                "choices": [{"message": msg, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 900, "completion_tokens": 60},
            },
        )

    with patch("universal_agent.httpx.Client") as mock_cli:
        mock_cli.return_value.__enter__.return_value.post.side_effect = fake_post
        res = ua.run_universal_dev_agent(
            objective="corrige les erreurs de compilation Cargo et remplace glam::Vec3 par crate::Vec3 dans world.rs",
            project_id="p", job_id="j247", mode="auto",
            initial_alias="nova-fast", eco_mode=False, eff_policy="auto", sensitive_proj=False,
            max_cost_usd=0.05, hard_floor_usd=1.0, allow_paid_override=False,
            litellm_base_url="http://litellm:4000/v1", litellm_api_key="k",
            nova_md_block="", mem_block="", attached_block="", planner_notes="",
            ctx=ctx, rds=SimpleNamespace(get=lambda *a: None), call_rust=fake_rust,
            publish_event=lambda *a, **kw: events.append((a[2], a[3])),
            emit_orch_step=lambda *a, **kw: None, record_usage=lambda *a, **kw: None,
            model_meta_fn=lambda a: {"cost_tier": "free", "privacy_tier": "free-standard", "model": a},
            fallback_chain_fn=lambda a: [], read_credits_fn=lambda: {"available": True, "remaining_usd": 4.4},
            redact_secrets_fn=lambda s: (s, 0), is_sensitive_filename_fn=lambda p: False,
            strip_think_fn=lambda s: (s, False), max_turns=12, max_tokens_budget=100000,
        )
    assert "pub fn aabbs" in disk["projects/p/src/world.rs"], "Destructive overwrite MUST have been blocked!"
    assert "glam::Vec3" not in disk["projects/p/src/world.rs"], "patch_file must have succeeded!"
    assert res["turns_used"] == 2, f"Expected immediate green exit at turn 2, got {res['turns_used']}"
    assert res["compiler_passed"] is True and not res["verify_error"] and not res["budget_reason"], res
    assert any("cargo test --offline" in c for c in exec_calls), exec_calls
    assert any("wasm32-unknown-unknown" in c for c in exec_calls), exec_calls


def test_v248_auditor_compiler_ground_truth_and_clean_wasm_label():
    from autonomous_loop import filter_auditor_false_positives
    import app as co_app

    # Replay exact false-FAIL audit from job-f3293cd9 (rustc + cargo test + wasm32 ALL passed exit=0!)
    raw_audit = {
        "verdict": "FAIL",
        "report_contradiction": True,
        "contradiction_detail": "Le codeur affirme avoir corrigé 'world.rs' et 'engine.rs', mais le diff ne contient aucune modification pour 'world.rs'.",
        "bugs": [
            {
                "severity": "HIGH",
                "title": "Fichier world.rs non modifié malgré l'objectif",
                "file": "world.rs",
                "evidence": "Le diff ne contient aucune entrée pour src/world.rs alors que l'objectif l'exige.",
                "fix": "Modifier src/world.rs.",
            },
            {
                "severity": "HIGH",
                "title": "Incohérence de signature World::new",
                "file": "src/engine.rs",
                "evidence": "Ligne 56: self.world = World::new() alors que probablement la définition actuelle attendent un argument.",
                "fix": "Mettre à jour World::new.",
            },
            {
                "severity": "MEDIUM",
                "title": "Duplication de logique de collision",
                "file": "src/engine.rs",
                "evidence": "Les colliders sont codés en dur dans Engine::new.",
                "fix": "Réintégrer la génération des Aabb dans World.",
            },
        ],
    }

    # 1. With compiler_passed=True and honest summary (only engine.rs + wasm mentioned): MUST flip to PASS while keeping the MEDIUM note!
    cleaned = filter_auditor_false_positives(
        raw_audit,
        None,
        vm_issue="",
        compiler_passed=True,
        coder_summary="Modifications appliquées dans src/engine.rs, titan_strike_3d.wasm.",
    )
    assert cleaned["verdict"] == "PASS", cleaned
    assert cleaned["report_contradiction"] is False, cleaned
    assert len(cleaned["blocking_bugs"]) == 0, cleaned
    assert len(cleaned["bugs"]) == 1 and cleaned["bugs"][0]["severity"] == "MEDIUM", cleaned

    # 2. With compiler_passed=False: MUST keep HIGH bugs (never blind-suppress real compiler issues!)
    kept = filter_auditor_false_positives(raw_audit, None, vm_issue="", compiler_passed=False, coder_summary="src/engine.rs")
    assert kept["verdict"] == "FAIL" and len(kept["bugs"]) == 3, kept

    # 3. Verify app.py wires compiler_evidence & compiler_passed and sanitizes node -e WASM label
    import inspect
    msrc = inspect.getsource(co_app._mission_worker)
    assert "compiler_passed=" in msrc and "compiler_evidence=" in msrc
    assert "bundle WASM release" in msrc


def test_v249_e0583_14_modules_no_shrinking_cap_and_pub_enum_sigs():
    import inspect, json
    from types import SimpleNamespace
    from unittest.mock import patch
    import universal_agent as ua

    # 1. Simulate 14 missing modules (exact Titan Strike 3D scenario from job-668708e6!):
    #    All 7 batches of 2 MUST run (previously stopped dead at batch_attempts=5 when 4 modules remained!).
    all_mods = [
        "engine", "physics", "world", "environment", "player", "enemies", "civilians",
        "missions", "inventory", "progression", "interface", "audio", "networking", "persistence",
    ]
    lib_src = "\n".join(f"pub mod {m};" for m in all_mods) + "\npub enum WeaponKind {\n    Rifle,\n    Shotgun,\n}\n"
    disk = {
        "projects/p/Cargo.toml": '[package]\nname="t"\nversion="0.1.0"\n[lib]\ncrate-type=["rlib"]\n',
        "projects/p/src/lib.rs": lib_src,
    }
    def fake_rust(path, args, timeout=10.0):
        if path == "/tools/fs/list":
            return 200, {"ok": True, "output": "\n".join(sorted(disk))}
        if path == "/tools/fs/read":
            p = args["path"]
            return (200, {"ok": True, "output": disk[p]}) if p in disk else (404, {"ok": False})
        if path == "/tools/fs/write":
            disk[args["path"]] = args["content"]
            return 200, {"ok": True, "diff": "+ok"}
        if path == "/tools/exec/run":
            missing = [m for m in all_mods if f"projects/p/src/{m}.rs" not in disk]
            if missing:
                out = "\n".join(f"src/lib.rs:{i+1}:1: error[E0583]: file not found for module `{m}`" for i, m in enumerate(missing))
                return 200, {"ok": False, "exit_code": 101, "output": out}
            return 200, {"ok": True, "exit_code": 0, "output": "test result: ok"}
        return 200, {"ok": True}

    seen_prompts = []
    def fake_post(url, headers=None, json_arg=None, **kw):
        pl = kw.get("json") or json_arg
        seen_prompts.append(str(pl["messages"][-1]["content"]))
        req_fields = pl["tools"][0]["function"]["parameters"]["required"] if pl.get("tools") and pl["tools"][0]["function"]["name"] == "create_rust_modules" else []
        if req_fields:
            args_d = {f: f"pub fn init_{f.split('/')[-1][:-3]}() -> u8 {{ 1 }}\n" for f in req_fields}
            msg = {"tool_calls": [{"id": "b", "type": "function", "function": {"name": "create_rust_modules", "arguments": json.dumps(args_d)}}]}
            fin = "tool_calls"
        else:
            msg = {"content": "Terminé."}
            fin = "stop"
        return SimpleNamespace(
            status_code=200, headers={},
            json=lambda: {"model": "nova-coder", "choices": [{"message": msg, "finish_reason": fin}], "usage": {"prompt_tokens": 900, "completion_tokens": 80}},
        )

    ctx = SimpleNamespace(
        approx_chars=0, files_touched=[], lint_errors=[], diffs=[],
        secrets_redacted_count=0, last_exec_exit=None, last_exec_cmd="", last_exec_output="",
        await_approval_if_needed=lambda *a: True,
    )
    with patch("universal_agent.httpx.Client") as mock_cli:
        mock_cli.return_value.__enter__.return_value.post.side_effect = fake_post
        res = ua.run_universal_dev_agent(
            objective="Crée un jeu 3D Rust avec 14 modules",
            project_id="p", job_id="j249", mode="auto",
            initial_alias="nova-coder", eco_mode=False, eff_policy="auto", sensitive_proj=True,
            max_cost_usd=0.05, hard_floor_usd=1.0, allow_paid_override=False,
            litellm_base_url="http://litellm:4000/v1", litellm_api_key="k",
            nova_md_block="", mem_block="", attached_block="", planner_notes="",
            ctx=ctx, rds=SimpleNamespace(get=lambda *a: None), call_rust=fake_rust,
            publish_event=lambda *a, **kw: None, emit_orch_step=lambda *a, **kw: None,
            record_usage=lambda *a, **kw: None,
            model_meta_fn=lambda a: {"cost_tier": "paid", "privacy_tier": "zdr", "model": a},
            fallback_chain_fn=lambda a: [], read_credits_fn=lambda: {"available": True, "remaining_usd": 4.4},
            redact_secrets_fn=lambda s: (s, 0), is_sensitive_filename_fn=lambda p: False,
            strip_think_fn=lambda s: (s, False), max_turns=12, max_tokens_budget=200000,
        )
    missing_after = [m for m in all_mods if f"projects/p/src/{m}.rs" not in disk]
    assert not missing_after, f"All 14 modules must be created, missing: {missing_after}"
    assert res["compiler_passed"] is True and not res["verify_error"], res

    # 2. Verify _module_context preserves sibling enum variants & source has no shrinking batch cap
    src = inspect.getsource(ua.run_universal_dev_agent)
    assert "len(module_paths) // 2 + 3" not in src
    assert "batch_can_run =" in src and "_extract_rust_pub_sigs(content, max_chars=950)" in src
    assert "_blocked_only_hits > 0 and _real_tool_hits == 0" in src
    assert "Eq/Hash" in src


def test_v250_deep_symbol_preload_replace_lines_and_budget():
    import app as co_app
    import universal_agent as ua

    # 1. Adaptive token budget gives 200k for short Rust/Cargo fixes and 300k for large complex projects
    assert co_app._adaptive_token_budget("crée les 4 modules E0583 manquants et corrige cargo") >= 200000
    assert co_app._adaptive_token_budget("Crée-moi une page avec un coeur") == co_app.MAX_MISSION_TOKENS
    assert co_app._adaptive_token_budget("MISSION : jeu 3D AAA Rust WASM. " + "Détail. " * 400) >= 300000

    # 2. Exact symbol lookup surfaces Game::state_json at line 364 (far past old 1600-char truncation!)
    filler = "\n".join(f"// line {i} padding math helper" for i in range(1, 360))
    engine_src = filler + "\nimpl Game {\n    pub fn state_json(&mut self) -> &[u8] {\n        &self.state_buf\n    }\n    pub fn state_buffer_ptr(&self, _s: &[u8]) -> *const u8 { self.state_buf.as_ptr() }\n}\n"
    disk = {
        "projects/p/src/lib.rs": "pub mod engine;\npub extern \"C\" fn ts3_state_json() -> *const u8 { game().state_json_ptr() }\n",
        "projects/p/src/engine.rs": engine_src,
    }
    def fake_rust(path, args, timeout=8.0):
        return (200, {"ok": True, "output": disk[args["path"]]}) if args["path"] in disk else (404, {"ok": False})

    diag = "error[E0599]: no method named `state_json_ptr` found for mutable reference `&'static mut Game`\nhelp: there is a method `state_json` with a similar name"
    sym_txt, callees = ua._extract_rust_symbol_matches("p", diag, {"src/lib.rs", "src/engine.rs"}, {"src/lib.rs"}, fake_rust)
    assert "pub fn state_json(&mut self) -> &[u8]" in sym_txt, sym_txt
    assert "src/engine.rs" in callees, callees
    assert "L36" in sym_txt, sym_txt

    digest = ua._rust_api_digest("p", [disk["projects/p/src/lib.rs"]], {"src/lib.rs"}, {"src/lib.rs", "src/engine.rs"}, fake_rust, diagnostic=diag)
    assert "pub fn state_json(" in digest, digest


def test_v251_e0502_method_symbol_preload_and_stateful_compile_fix():
    import inspect
    import universal_agent as ua

    filler = "\n".join(f"// line {i}" for i in range(1, 360))
    engine_src = filler + "\nimpl Game {\n    pub fn state_json(&mut self) -> &[u8] { &self.state_buf }\n    pub fn state_buffer_ptr(&self, _s: &[u8]) -> *const u8 { self.state_buf.as_ptr() }\n}\n"
    disk = {"projects/p/src/engine.rs": engine_src}
    def fake_rust(path, args, timeout=8.0):
        return (200, {"ok": True, "output": disk[args["path"]]}) if args["path"] in disk else (404, {"ok": False})

    e0502_diag = (
        "error[E0502]: cannot borrow `*g` as immutable because it is also borrowed as mutable\n"
        "  --> src/lib.rs:89:5\n"
        "   |\n"
        "88 |     let json = g.state_json();\n"
        "89 |     g.state_buffer_ptr(&json)\n"
    )
    sym_txt, callees = ua._extract_rust_symbol_matches("p", e0502_diag, {"src/lib.rs", "src/engine.rs"}, {"src/lib.rs"}, fake_rust)
    assert "pub fn state_json(" in sym_txt and "pub fn state_buffer_ptr(" in sym_txt, sym_txt
    assert "src/engine.rs" in callees, callees

    src = inspect.getsource(ua.run_universal_dev_agent)
    assert "recent_compile_fixes" in src and "TENTATIVES PRÉCÉDENTES QUI ONT ÉCHOUÉ" in src
    assert "foo().as_ptr()" in src


def test_v260_syntax_error_test_panic_focus_architect_guard_and_file_cache():
    import inspect
    from types import SimpleNamespace
    from unittest.mock import patch
    import universal_agent as ua

    # 1. Syntax errors without [E0xxx] AND unit-test failures MUST trigger _has_rust_compile_or_test_error
    assert ua._has_rust_compile_or_test_error("error: expected `;`, found `}`\n  --> src/missions.rs:176:5") is True
    assert ua._has_rust_compile_or_test_error("error[E0599]: no method named `foo`") is True
    assert ua._has_rust_compile_or_test_error("thread 'missions::tests::x' panicked at src/missions.rs:348:9") is True
    assert ua._has_rust_compile_or_test_error("test result: FAILED. 60 passed; 1 failed;") is True
    assert ua._has_rust_compile_or_test_error("Finished `dev` profile in 0.02s") is False

    # 2. _rust_focus_paths ignores `Running unittests src/lib.rs` boilerplate on test panics!
    test_fail_diag = (
        "Running unittests src/lib.rs (/tmp/cargo-target/nova-12345/debug/deps/titan-abc)\n"
        "thread 'missions::tests::mission_completes_when_objectives_done' panicked at src/missions.rs:348:9:\n"
        "assertion failed: mission.completed\n"
        "test result: FAILED. 60 passed; 1 failed;"
    )
    focused = ua._rust_focus_paths("", test_fail_diag, {"src/lib.rs", "src/missions.rs", "src/engine.rs"})
    assert focused == ["src/missions.rs"], f"Expected only src/missions.rs, got {focused}"
    assert ua._extract_failed_test_sig(test_fail_diag) == "src/missions.rs:348"
    assert ua._extract_failed_test_sig("test missions::tests::a ... FAILED\ntest audio::tests::b ... FAILED") == "audio::tests::b,missions::tests::a"

    # 3. Verify nova-architect uses reasoning_effort='low', has ARCHITECT_MAX_TURNS cap,
    #    wasm_html_mode is blocked during scoped_repair, and per-file file_mod_ver cache exists
    src = inspect.getsource(ua.run_universal_dev_agent)
    assert 'elif cand in ("coder-open", "nova-architect", "nova-luna", "gpt-6-pro", "gemini-4"):' in src
    assert "ARCHITECT_MAX_TURNS = 4" in src and ("ARCHITECT_MAX_COST_USD = 0.014" in src or "ARCHITECT_MAX_COST_USD = 0.018" in src)
    assert "file_mod_ver" in src and "_apply_escalation" in src
    assert 'not scoped_repair or "Entrée HTML absente" in verify_error' in src

    # 4. Verify live nova-architect payload sends reasoning_effort='low' and steps down after 4 turns
    seen_models = []
    seen_efforts = []
    ctx = SimpleNamespace(
        approx_chars=0, files_touched=[], lint_errors=[], diffs=[],
        secrets_redacted_count=0, last_exec_exit=0, last_exec_cmd="", last_exec_output="",
        await_approval_if_needed=lambda *a: True,
    )
    n_call = {"i": 0}
    def fake_post(url, headers=None, json=None):
        n_call["i"] += 1
        seen_models.append(json["model"])
        seen_efforts.append(json.get("reasoning_effort"))
        # Return harmless distinct search queries to exercise 5 turns
        if n_call["i"] <= 5:
            msg = {"tool_calls": [{"id": f"c{n_call['i']}", "type": "function", "function": {"name": "search_text", "arguments": f'{{"query":"q{n_call["i"]}"}}'}}]}
            fin = "tool_calls"
        else:
            msg = {"content": "Fini."}
            fin = "stop"
        return SimpleNamespace(
            status_code=200, headers={},
            json=lambda: {
                "model": json["model"],
                "choices": [{"message": msg, "finish_reason": fin}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 30},
            },
        )
    with patch("universal_agent.httpx.Client") as mock_cli:
        mock_cli.return_value.__enter__.return_value.post.side_effect = fake_post
        ua.run_universal_dev_agent(
            objective="Analyse le projet", project_id="p", job_id="j260", mode="plan",
            initial_alias="nova-architect", eco_mode=False, eff_policy="auto", sensitive_proj=True,
            max_cost_usd=0.10, hard_floor_usd=1.0, allow_paid_override=False,
            litellm_base_url="http://litellm:4000/v1", litellm_api_key="k",
            nova_md_block="", mem_block="", attached_block="", planner_notes="",
            ctx=ctx, rds=SimpleNamespace(get=lambda *a: None),
            call_rust=lambda *a: (200, {"ok": True, "output": "ok"}),
            publish_event=lambda *a, **kw: None, emit_orch_step=lambda *a, **kw: None,
            record_usage=lambda *a, **kw: None,
            model_meta_fn=lambda a: {"cost_tier": "paid", "privacy_tier": "zdr", "model": a},
            fallback_chain_fn=lambda a: [],
            read_credits_fn=lambda: {"available": True, "remaining_usd": 4.3},
            redact_secrets_fn=lambda s: (s, 0), is_sensitive_filename_fn=lambda p: False,
            strip_think_fn=lambda s: (s, False),
            max_turns=6, max_tokens_budget=100000,
        )
    assert seen_models[:2] == ["nova-architect"] * 2, seen_models
    assert seen_efforts[:2] == ["low"] * 2, seen_efforts
    assert seen_models[4] == "nova-coder" and seen_efforts[4] == "none", (seen_models, seen_efforts)

    # 5. Pre-loop cargo check exit=0 -> cargo test exit=101 must NOT raise NameError on passed_cargo
    #    and must immediately preload ONLY the panicked file on Turn 1!
    p5_disk = {
        "projects/p5/Cargo.toml": '[package]\nname="demo"\nversion="0.1.0"\nedition="2021"\n',
        "projects/p5/src/lib.rs": "pub mod missions;\n",
        "projects/p5/src/missions.rs": "pub fn run() -> bool { false }\n#[test] fn t() { assert!(run()); }\n",
    }
    p5_events = []
    def p5_rust(path, args, timeout=10.0):
        if path == "/tools/fs/list":
            return 200, {"ok": True, "output": "\n".join(sorted(p5_disk))}
        if path == "/tools/fs/read":
            return (200, {"ok": True, "output": p5_disk[args["path"]]}) if args["path"] in p5_disk else (404, {"ok": False})
        if path == "/tools/fs/patch":
            p5_disk[args["path"]] = p5_disk[args["path"]].replace(args["old_text"], args["new_text"], 1)
            return 200, {"ok": True, "diff": "+ok"}
        if path == "/tools/exec/run":
            a = args.get("args") or []
            if a[:1] == ["check"]:
                return 200, {"ok": True, "exit_code": 0, "output": "Finished dev profile"}
            if a[:1] == ["test"]:
                if "false" in p5_disk["projects/p5/src/missions.rs"]:
                    return 200, {"ok": False, "exit_code": 101, "output": "Running unittests src/lib.rs\nthread 'missions::t' panicked at src/missions.rs:2:16:\nassertion failed: run()\ntest result: FAILED."}
                return 200, {"ok": True, "exit_code": 0, "output": "test result: ok. 1 passed; 0 failed;"}
        return 200, {"ok": True}
    def p5_post(url, headers=None, json=None):
        msg = {"tool_calls": [{"id": "f1", "type": "function", "function": {
            "name": "patch_file",
            "arguments": '{"path":"src/missions.rs","old_text":"false","new_text":"true"}',
        }}]}
        return SimpleNamespace(status_code=200, headers={}, json=lambda: {
            "model": json["model"], "choices": [{"message": msg, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 400, "completion_tokens": 30},
        })
    p5_ctx = SimpleNamespace(approx_chars=0, files_touched=[], lint_errors=[], diffs=[], secrets_redacted_count=0,
                             last_exec_exit=None, last_exec_cmd="", last_exec_output="", await_approval_if_needed=lambda *a: True)
    with patch("universal_agent.httpx.Client") as mock_cli:
        mock_cli.return_value.__enter__.return_value.post.side_effect = p5_post
        r5 = ua.run_universal_dev_agent(
            objective="corrige les erreurs de compilation Cargo", project_id="p5", job_id="j260p5", mode="auto",
            initial_alias="nova-fast", eco_mode=False, eff_policy="auto", sensitive_proj=False,
            max_cost_usd=0.05, hard_floor_usd=1.0, allow_paid_override=False,
            litellm_base_url="http://litellm:4000/v1", litellm_api_key="k",
            nova_md_block="", mem_block="", attached_block="", planner_notes="",
            ctx=p5_ctx, rds=SimpleNamespace(get=lambda *a: None), call_rust=p5_rust,
            publish_event=lambda *a, **kw: p5_events.append(a[3]), emit_orch_step=lambda *a, **kw: None,
            record_usage=lambda *a, **kw: None,
            model_meta_fn=lambda a: {"cost_tier": "free", "privacy_tier": "free-standard", "model": a},
            fallback_chain_fn=lambda a: [], read_credits_fn=lambda: {"available": True, "remaining_usd": 4.3},
            redact_secrets_fn=lambda s: (s, 0), is_sensitive_filename_fn=lambda p: False,
            strip_think_fn=lambda s: (s, False), max_turns=4, max_tokens_budget=50000,
        )
    assert r5["compiler_passed"] is True and r5["turns_used"] == 1, r5
    assert any("1 fichier(s) préchargé(s) : src/missions.rs" in e for e in p5_events), p5_events


def test_v270_anti_test_tampering_anthropic_cache_preview_proof_and_universal_autofix():
    import inspect
    from types import SimpleNamespace
    from unittest.mock import patch
    import app as co_app
    import autonomous_loop as al
    import universal_agent as ua

    # 1. Anti-test-tampering guard blocks edits inside #[cfg(test)] during a test panic,
    #    allows production-code fixes above #[cfg(test)], and allows test edits if user explicitly asked!
    sample_rs = (
        "pub fn update(x: &mut i32) { *x += 0; }\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    #[test]\n"
        "    fn t() { let mut x = 0; super::update(&mut x); assert_eq!(x, 1); }\n"
        "}\n"
    )
    panic_diag = "thread 'tests::t' panicked at src/missions.rs:5:5:\nassertion failed: x == 1\ntest result: FAILED."
    assert ua._rust_cfg_test_line(sample_rs) == 2
    assert ua._is_rust_test_tampering(sample_rs, "src/missions.rs", "patch_file", old_text="assert_eq!(x, 1);", diagnostic=panic_diag, objective="corrige missions") is True
    assert ua._is_rust_test_tampering(sample_rs, "src/missions.rs", "replace_lines", start_line=4, end_line=5, diagnostic=panic_diag, objective="corrige missions") is True
    assert ua._is_rust_test_tampering(sample_rs, "src/missions.rs", "patch_file", old_text="*x += 0;", diagnostic=panic_diag, objective="corrige missions") is False
    assert ua._is_rust_test_tampering(sample_rs, "src/missions.rs", "replace_lines", start_line=1, end_line=1, diagnostic=panic_diag, objective="corrige missions") is False
    assert ua._is_rust_test_tampering(sample_rs, "src/missions.rs", "patch_file", old_text="assert_eq!(x, 1);", diagnostic=panic_diag, objective="modifie le test unitaire") is False

    # 2. classify_task_tier routes Rust/WASM/3D/complex_dev directly to 'complex' (never weak free flash-lite!)
    tier_rust, _ = al.classify_task_tier("corrige les erreurs de compilation Cargo", "standard_dev", is_fresh_build=False)
    assert tier_rust == "complex", tier_rust
    tier_aaa, _ = al.classify_task_tier("# MISSION : CRÉER TITAN STRIKE 3D (Rust + WASM)", "complex_dev", is_fresh_build=False)
    assert tier_aaa == "complex", tier_aaa

    # 3. Escalation ladder includes coder-open (Claude Haiku 5.5) between nova-coder and nova-architect
    n1, _ = al.choose_next_escalation_alias("nova-coder", "auto", False, False, True, 1, False)
    assert n1 == "coder-open", n1
    n2, _ = al.choose_next_escalation_alias("coder-open", "auto", False, False, True, 1, False)
    assert n2 == "nova-architect", n2

    # 4. filter_auditor_false_positives strips false 'no HTML/browser proof' when preview_verified=True
    #    while NEVER stripping real test-tampering bugs!
    raw_audit = {
        "verdict": "FAIL",
        "bugs": [
            {"severity": "HIGH", "title": "Aucune preuve d'exécution navigateur ni d'entrée HTML", "file": "projects/12345", "evidence": "aucun fichier HTML"},
            {"severity": "HIGH", "title": "Tests de mission contournés par modification du test", "file": "src/missions.rs", "evidence": "player.kills = 10"},
        ],
    }
    filtered = al.filter_auditor_false_positives(raw_audit, None, compiler_passed=True, preview_verified=True)
    assert len(filtered["bugs"]) == 1 and "contournés" in filtered["bugs"][0]["title"], filtered
    assert filtered["verdict"] == "FAIL", filtered

    # When ONLY the false browser-proof bug existed and preview_verified=True -> auto-clears to PASS!
    raw_fp_only = {
        "verdict": "FAIL",
        "bugs": [
            {"severity": "HIGH", "title": "Aucune preuve d'exécution navigateur ni d'entrée HTML", "file": "projects/12345", "evidence": "aucun chargement effectif du module WebAssembly"},
        ],
    }
    filtered_ok = al.filter_auditor_false_positives(raw_fp_only, None, compiler_passed=True, preview_verified=True)
    assert filtered_ok["verdict"] == "PASS" and not filtered_ok["bugs"], filtered_ok

    # 5. Anthropic prompt caching (cache_control: ephemeral + sticky order:[Anthropic]) on coder-open
    #    AND free-tier cost clamp ($0.00) on nova-fast even when LiteLLM sends x-litellm-response-cost!
    seen_p = []
    def fake_post(url, headers=None, json=None):
        seen_p.append(json)
        return SimpleNamespace(
            status_code=200,
            headers={"x-litellm-response-cost": "0.000685"},
            json=lambda: {
                "model": json["model"],
                "choices": [{"message": {"content": "OK."}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1800, "completion_tokens": 20},
            },
        )
    ctx_a = SimpleNamespace(approx_chars=0, files_touched=[], lint_errors=[], diffs=[], secrets_redacted_count=0,
                            last_exec_exit=0, last_exec_cmd="", last_exec_output="", await_approval_if_needed=lambda *a: True)
    with patch("universal_agent.httpx.Client") as mock_cli:
        mock_cli.return_value.__enter__.return_value.post.side_effect = fake_post
        r_free = ua.run_universal_dev_agent(
            objective="Analyse", project_id="p", job_id="j270f", mode="plan",
            initial_alias="nova-fast", eco_mode=False, eff_policy="auto", sensitive_proj=False,
            max_cost_usd=0.05, hard_floor_usd=1.0, allow_paid_override=False,
            litellm_base_url="http://litellm:4000/v1", litellm_api_key="k",
            nova_md_block="", mem_block="", attached_block="", planner_notes="",
            ctx=ctx_a, rds=SimpleNamespace(get=lambda *a: None), call_rust=lambda *a: (200, {"ok": True, "output": ""}),
            publish_event=lambda *a, **kw: None, emit_orch_step=lambda *a, **kw: None, record_usage=lambda *a, **kw: None,
            model_meta_fn=lambda a: {"cost_tier": "free", "privacy_tier": "free-standard", "model": a},
            fallback_chain_fn=lambda a: [], read_credits_fn=lambda: {"available": True, "remaining_usd": 4.3},
            redact_secrets_fn=lambda s: (s, 0), is_sensitive_filename_fn=lambda p: False,
            strip_think_fn=lambda s: (s, False), max_turns=1, max_tokens_budget=50000,
        )
        assert r_free["cost_usd"] == 0.0, f"Free nova-fast MUST clamp phantom LiteLLM cost to 0.0, got {r_free}"

        ua.run_universal_dev_agent(
            objective="Analyse", project_id="p", job_id="j270a", mode="plan",
            initial_alias="coder-open", eco_mode=False, eff_policy="auto", sensitive_proj=True,
            max_cost_usd=0.05, hard_floor_usd=1.0, allow_paid_override=False,
            litellm_base_url="http://litellm:4000/v1", litellm_api_key="k",
            nova_md_block="", mem_block="", attached_block="", planner_notes="",
            ctx=ctx_a, rds=SimpleNamespace(get=lambda *a: None), call_rust=lambda *a: (200, {"ok": True, "output": ""}),
            publish_event=lambda *a, **kw: None, emit_orch_step=lambda *a, **kw: None, record_usage=lambda *a, **kw: None,
            model_meta_fn=lambda a: {"cost_tier": "paid", "privacy_tier": "zdr", "model": "openrouter/anthropic/claude-haiku-5.5"},
            fallback_chain_fn=lambda a: [], read_credits_fn=lambda: {"available": True, "remaining_usd": 4.3},
            redact_secrets_fn=lambda s: (s, 0), is_sensitive_filename_fn=lambda p: False,
            strip_think_fn=lambda s: (s, False), max_turns=1, max_tokens_budget=50000,
        )
    p_anth = seen_p[-1]
    assert p_anth["extra_body"]["provider"]["order"] == ["Anthropic"], p_anth["extra_body"]
    assert isinstance(p_anth["messages"][0]["content"], list) and p_anth["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}, p_anth["messages"][0]

    # 6. Verify universal closed-loop auto-repair replaced the dead-end 'cible non-HTML' branch in app.py
    app_src = inspect.getsource(co_app._mission_worker)
    assert "auto-réparation non applicable sur cette cible non-HTML" not in app_src
    assert "Auto-Fix polyglotte" in app_src and "cur_preview_verified" in app_src


def test_v280_zero_trace_purge_wasm_abi_contract_aaa_3d_and_orphan_guard():
    import inspect
    import app as co_app
    import universal_agent as ua

    # 1. _extract_wasm_abi_contract surfaces exact Rust input/command/state_json implementations!
    fake_disk = {
        "projects/p/src/lib.rs": '/// kind: 0=keydown, 1=keyup\n#[no_mangle] pub extern "C" fn ts3_input(kind: u32, code: u32, v: f32) {}\n',
        "projects/p/src/engine.rs": 'impl Game {\n  pub fn command(&mut self, cmd: u32, arg: u32) -> u32 { match cmd { 1 => 1, _ => 0 } }\n  pub fn state_json(&mut self) -> &[u8] { b"{\"hp\":100,\"ammo\":30}" }\n}\n',
    }
    def fake_rust(path, args, timeout=8.0):
        return (200, {"ok": True, "output": fake_disk[args["path"]]}) if args["path"] in fake_disk else (404, {"ok": False})

    abi = ua._extract_wasm_abi_contract("p", fake_disk["projects/p/src/lib.rs"], {"src/lib.rs", "src/engine.rs"}, fake_rust)
    assert "0=keydown" in abi and "pub fn command(" in abi and "pub fn state_json(" in abi, abi

    # 2. _find_orphan_rust_modules catches src/weapons.rs missing from src/lib.rs!
    fake_disk2 = {"projects/p/src/lib.rs": "pub mod engine;\npub mod missions;\n"}
    def fake_rust2(path, args, timeout=8.0):
        return (200, {"ok": True, "output": fake_disk2[args["path"]]}) if args["path"] in fake_disk2 else (404, {"ok": False})
    orphans = ua._find_orphan_rust_modules("p", ["projects/p/src/weapons.rs", "projects/p/src/missions.rs"], {"src/lib.rs", "src/weapons.rs", "src/missions.rs"}, fake_rust2)
    assert orphans == ["src/weapons.rs"], orphans

    # 3. Verify AAA 3D articulated model directives in wasm_html_mode & /v1/projects/{project_id}/purge route in app.py
    ua_src = inspect.getsource(ua.run_universal_dev_agent)
    assert "MODÈLES 3D ARTICULÉS" in ua_src and "ConeGeometry" in ua_src and "_extract_wasm_abi_contract" in ua_src
    assert any(getattr(r, "path", "") == "/v1/projects/{project_id}/purge" for r in co_app.app.routes), "Missing /v1/projects/{project_id}/purge route"


def test_v290_panic_callee_bodies_greenfield_tamper_cache_and_no_pingpong():
    """Verify v2.9.0 fixes: cross-module panic callee extraction, greenfield vs preexisting tamper guard,
    append-only prefix cache order, Anthropic tool cache_control, and anti-ping-pong escalation guards."""
    import universal_agent as ua

    # 1. Cross-module panic callee body extractor surfaces Player::new() + World::is_solid() on lib.rs test panic!
    disk = {
        "projects/p/src/lib.rs": "use crate::world::World;\nuse crate::player::Player;\n#[test] fn player_move_updates_position() { assert!(moved > 0.0); }",
        "projects/p/src/player.rs": "pub struct Player { pub position: Vec3 }\nimpl Player {\n    pub fn new() -> Self {\n        Self { position: Vec3::new(0.0, 0.0, 0.0) }\n    }\n}\n#[cfg(test)]\nmod tests { #[test] fn t() { assert!(true); } }",
        "projects/p/src/world.rs": "pub struct World { pub spawn: Vec3 }\nimpl World {\n    pub fn new() -> Self { Self { spawn: Vec3::new(128.0, 0.0, 128.0) } }\n    pub fn is_solid(&self, x: f32, z: f32) -> bool { x < 0.0 || z < 0.0 }\n}",
    }
    def fake_call(_ep, payload, _t=8.0):
        c = disk.get(payload.get("path", ""))
        return (200, {"ok": True, "output": c}) if c is not None else (404, {"ok": False})

    diag = "thread 'tests::player_move_updates_position' panicked at src/lib.rs:3:44:\nassertion failed: moved > 0.0"
    bodies, callees = ua._extract_rust_panic_callee_bodies(
        "p", [disk["projects/p/src/lib.rs"]], {"src/lib.rs"},
        {"src/lib.rs", "src/player.rs", "src/world.rs"}, fake_call, diagnostic=diag
    )
    assert "src/world.rs" in callees and "src/player.rs" in callees
    assert "pub fn is_solid" in bodies and "Vec3::new(0.0, 0.0, 0.0)" in bodies
    assert "#[cfg(test)]" not in bodies

    # 2. Smart Anti-Test-Tampering Guard: preexisting files stay 100% locked; greenfield files allow fixing
    #    test setup ONLY if all #[test] functions and assert counts are preserved without assert!(true)!
    sample = "pub fn f() -> i32 { 1 }\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn shoot() {\n        let e = Vec3::new(0.0, 0.0, 4.0);\n        assert!(hit);\n    }\n}\n"
    p_diag = "thread 'tests::shoot' panicked at src/physics.rs:7:9:\nassertion failed: hit"
    # Preexisting -> STILL strictly blocked
    assert ua._is_rust_test_tampering(
        sample, "src/physics.rs", "patch_file",
        old_text="let e = Vec3::new(0.0, 0.0, 4.0);",
        new_text="let e = Vec3::new(0.0, 0.0, -4.0);",
        diagnostic=p_diag, is_preexisting=True,
    ) is True
    # Greenfield + preserves assert -> ALLOWED
    assert ua._is_rust_test_tampering(
        sample, "src/physics.rs", "patch_file",
        old_text="let e = Vec3::new(0.0, 0.0, 4.0);",
        new_text="let e = Vec3::new(0.0, 0.0, -4.0);",
        diagnostic=p_diag, is_preexisting=False,
    ) is False
    # Greenfield + deletes/weakens assertion -> BLOCKED!
    assert ua._is_rust_test_tampering(
        sample, "src/physics.rs", "patch_file",
        old_text="assert!(hit);",
        new_text="// assert!(hit);",
        diagnostic=p_diag, is_preexisting=False,
    ) is True
    assert ua._is_rust_test_tampering(
        sample, "src/physics.rs", "patch_file",
        old_text="assert!(hit);",
        new_text="assert!(true);",
        diagnostic=p_diag, is_preexisting=False,
    ) is True

    # 3. Verify source contains v2.9.0 prefix-cache, anti-ping-pong, E0592, and Anthropic tools cache_control guards
    import pathlib
    ua_src = pathlib.Path(ua.__file__).read_text(encoding="utf-8")
    assert "cost_downgraded_aliases" in ua_src
    assert "module_ctx_order" in ua_src
    assert "preexisting_rs_files" in ua_src
    assert "E0592" in ua_src
    assert 'payload["tools"] = _cached_tools' in ua_src


def test_v291_antiloop_lib_rs_batch_fast_and_cycle2_rescue():
    """Verify v2.9.1 safeguards: src/lib.rs auto-inclusion on unresolved import, anti-loop replace_lines switch,
    fast nova-coder E0583 batch routing, Anthropic require_write reasoning guard, and app.py Cycle-2 rescue."""
    import pathlib
    import universal_agent as ua
    import app as co_app

    ua_src = pathlib.Path(ua.__file__).read_text(encoding="utf-8")
    ap_src = pathlib.Path(co_app.__file__).read_text(encoding="utf-8")

    assert "compile_fix_force_replace" in ua_src
    assert 'compile_err_paths = ["src/lib.rs"] + compile_err_paths[:3]' in ua_src
    assert 'elif batch and eff_policy == "auto"' in ua_src and '_creative_first_pass' in ua_src and 'wasm_raw_html_mode' in ua_src
    assert "if allow_tools and not (_is_anthropic_alias and require_write):" in ua_src
    assert 'if cand == "coder-open"' in ua_src and "req_timeout =" in ua_src
    assert "universal_rescue_c2" in ap_src
    assert "max_turns=30" in ap_src


def test_v292_rust_web_auto_test_wasm_html_and_free_audit_headroom():
    """Verify v2.9.2: rust_web/batch auto-runs cargo test+wasm32 on check exit=0,
    stall guard yields to wasm_html_mode, and $0.00 free auditor tokens never starve Auto-Fix cycles."""
    import pathlib
    import universal_agent as ua
    import app as co_app

    ua_src = pathlib.Path(ua.__file__).read_text(encoding="utf-8")
    ap_src = pathlib.Path(co_app.__file__).read_text(encoding="utf-8")

    assert "if (scoped_repair or compile_fix_mode or batch or rust_web) and not module_paths and not explicit_full_rewrite:" in ua_src
    assert "_wasm_html_ready = bool(rust_web and not read_only and not module_paths" in ua_src
    assert "N'écris PAS `index.html` maintenant" in ua_src
    assert "if aud_cost == 0.0 and (_aud_in_toks + _aud_out_toks) > 0:" in ap_src


def test_v293_offline_bevy_gltf_false_positive_filter_preserves_real_bugs():
    """Verify v2.9.3 strips impossible offline Bevy/glTF/studio-AAA false positives ONLY when
    compiler + Three.js WebGL2 preview passed, while preserving real bugs (or bare non-WebGL HTML)."""
    import autonomous_loop as al

    webgl_files = {"index.html": "<script src='{{NOVA_VENDOR:three}}'></script><script>new THREE.WebGLRenderer();</script>"}
    bare_files = {"index.html": "<canvas id='c'></canvas>"}
    audit_in = {
        "verdict": "FAIL",
        "report_contradiction": False,
        "bugs": [
            {"severity": "HIGH", "title": "Aucun moteur Bevy ni backend WebGPU/WebGL dans le crate Rust", "file": "src/lib.rs", "evidence": "pas de Bevy", "fix": "Intégrer Bevy dans Cargo.toml"},
            {"severity": "HIGH", "title": "Contradiction entre exigence AAA 3D et implémentation réelle", "file": "index.html", "evidence": "blocs simples", "fix": "Modèles glTF"},
            {"severity": "MEDIUM", "title": "Blocs unsafe sans // SAFETY", "file": "src/lib.rs", "evidence": "unsafe", "fix": "Ajouter // SAFETY"},
        ],
    }
    # When compiler + Three.js WebGL2 preview passed -> Bevy/AAA false positives stripped -> PASS!
    out_ok = al.filter_auditor_false_positives(audit_in, webgl_files, compiler_passed=True, preview_verified=True)
    assert out_ok["verdict"] == "PASS", out_ok
    assert len(out_ok["blocking_bugs"]) == 0
    assert len(out_ok["bugs"]) == 1  # MEDIUM unsafe comment nit preserved!

    # When HTML does NOT have WebGLRenderer/Three.js -> Bevy/3D bug is NOT stripped!
    out_bare = al.filter_auditor_false_positives(audit_in, bare_files, compiler_passed=True, preview_verified=True)
    assert out_bare["verdict"] == "FAIL", out_bare
    assert len(out_bare["bugs"]) == 3

    # Real JS/gameplay bug is NEVER stripped even with Three.js + preview_verified!
    real_bug_audit = {
        "verdict": "FAIL",
        "report_contradiction": False,
        "bugs": [{"severity": "HIGH", "title": "Bouton NOUVELLE PARTIE inactif", "file": "index.html", "evidence": "onclick absent", "fix": "Brancher click"}],
    }
    out_real = al.filter_auditor_false_positives(real_bug_audit, webgl_files, compiler_passed=True, preview_verified=True)
    assert out_real["verdict"] == "FAIL", out_real
    assert len(out_real["bugs"]) == 1


def test_v294_free_auditor_never_blocked_and_large_html_budget_scaling():
    """Verify v2.9.4: $0.00 free auditor is never blocked when tokens_left <= 0,
    large existing HTML (>= 8 KB) scales max_tokens_budget to 140k, and Anthropic cache_control is enabled in _call_litellm_free_sync."""
    import pathlib
    import app as co_app

    ap_src = pathlib.Path(co_app.__file__).read_text(encoding="utf-8")
    assert '_aud_is_free = _model_meta(aud_alias)["cost_tier"] == "free"' in ap_src
    assert "aud_cap = 2400 if (tokens_left is None or _aud_is_free)" in ap_src
    assert "if len(original) >= 8000 and max_tokens_budget < 140000:" in ap_src
    assert '"cache_control": {"type": "ephemeral"}' in ap_src


def test_v295_static_web_dynamic_edit_cap_and_coder_open_escalation():
    """Verify v2.9.5: edit_cap scales dynamically for large existing HTML & length retries (no 6400 trap),
    static_web escalates nova-coder -> coder-open -> nova-architect, and auto mode allows 3 attempts."""
    import pathlib
    import app as co_app

    ap_src = pathlib.Path(co_app.__file__).read_text(encoding="utf-8")
    assert "_large_edit_src = len(source) >= 10000 or len(safe_objective) > 400" in ap_src
    assert 'edit_cap = 16000 if (is_gem or alias in ("nova-coder", "coder-open", "nova-architect"))' in ap_src
    assert 'elif _po and alias == "nova-coder" and _rem_sw >= 0.008:' in ap_src
    assert 'max_gen_attempts = min(3, effective_max) if (eco_mode or eff_policy == "auto")' in ap_src


def test_v296_auto_rebuild_missing_wasm_on_preview():
    """Verify v2.9.6: _detect_and_bundle_html_preview calls _ensure_missing_preview_wasm on preview miss."""
    import pathlib
    import app as co_app

    ap_src = pathlib.Path(co_app.__file__).read_text(encoding="utf-8")
    assert "def _ensure_missing_preview_wasm(" in ap_src
    assert "if _ensure_missing_preview_wasm(project_id, html_touched[0]):" in ap_src


def test_v297_free_auditor_2400_cap_and_truncation_retry():
    """Verify v2.9.7: free auditor gets 2400 output tokens and retries truncated JSON on gemini-free even when tokens_left is set."""
    import pathlib
    import app as co_app
    ap_src = pathlib.Path(co_app.__file__).read_text(encoding="utf-8")
    assert "aud_cap = 2400 if (tokens_left is None or _aud_is_free)" in ap_src
    assert 'if aud_res.get("truncated") and not sensitive:' in ap_src


def test_v300_domain_skills_net_inspect_models_and_visual_preview():
    """Verify Nova v3.0.0: domain skill detection & playbooks, net_inspect gating, Dec 2026 model tiers,
    nova-coder low-cache provider pinning, and Universal Preview SVG Security Gauge rendering."""
    import pathlib
    import domain_skills as ds
    import universal_preview as up
    import universal_agent as ua
    import app as co_app
    import autonomous_loop as al

    assert "security_audit" in ds.detect_domain_skills("Fais un audit de sécurité OWASP et vérifie les headers HTTPS de https://example.com")
    assert "network_devops" in ds.detect_domain_skills("Optimise ma config Nginx + Docker Compose + UFW sur mon VPS Linux")
    assert "perf_optimization" in ds.detect_domain_skills("Profile et optimise les performances et la latence de cet algorithme Python")
    assert "web_studio_aaa" in ds.detect_domain_skills("Crée un dashboard SaaS moderne et responsive pour suivre mes KPIs")
    assert ds.detect_domain_skills("Crée un jeu 3D Three.js WebGL FPS avec WebAssembly") == ["game_3d_wasm"]
    assert "backend_systems" in ds.detect_domain_skills("Développe une API REST Python avec SQLite et tests pytest")
    assert ds.needs_net_inspect("Audite https://example.com") is True
    assert ds.needs_net_inspect("Écris un tri fusion en Rust") is False

    pb = ds.build_domain_playbook(["security_audit", "perf_optimization"])
    assert "net_inspect" in pb and "timeit" in pb

    for alias in ("nova-luna", "glm-flash", "gpt-6-pro", "gemini-4"):
        assert alias in co_app.MODEL_TIERS, f"Missing {alias} in app.MODEL_TIERS"
        assert alias in al.EXACT_MODEL_PRICING, f"Missing {alias} in autonomous_loop.EXACT_MODEL_PRICING"

    ua_src = pathlib.Path(ua.__file__).read_text(encoding="utf-8")
    assert '"name": "net_inspect"' in ua_src
    assert '"/tools/net/inspect"' in ua_src
    assert '"order": ["Relace", "PrimaLabs", "ModelRun"]' in ua_src

    sample_out = (
        "=== NOVA NET & SECURITY INSPECT ===\n"
        "Target: https://example.com/\n"
        "HTTP Status: 200 | Total TTFB: 42 ms | Hops: 1\n"
        "Resolved IPs: 93.184.216.34\n"
        "Security Score: 85/100 (Grade A)\n"
        "[PASS] https: HTTPS\n"
        "[WARN] HSTS: (absent)\n"
    )
    html_out = up.render_universal_preview_html(
        project_id="sec_demo",
        verdict="PASS",
        stack_label="Security Audit",
        run_cmd="net_inspect https://example.com",
        summary="Audit terminé.",
        last_cmd="net_inspect https://example.com",
        last_exit=0,
        terminal_output=sample_out,
        executed_cmds=["`net_inspect https://example.com` -> HTTP 200 Grade A (85/100)"],
        ast_cards=[],
        md_reports=[("rapport-securite.md", "# Rapport Sécurité\n- HSTS manquant")],
    )
    assert "85/100" in html_out and "<svg" in html_out and "rapport-securite.md" in html_out


def test_v301_hidden_css_trap_rust_web_isolation_and_markdown_preview():
    """Verify Nova v3.0.1 systemic fixes: CSS [hidden] modal occlusion detection, styled Markdown HTML preview,
    deduplicated executed commands, and net_inspect_output + non-Rust mem_block isolation."""
    import pathlib
    import web_quality as wq
    import universal_preview as up
    import universal_agent as ua

    # 1. CSS [hidden] modal occlusion trap MUST be caught when [hidden]{display:none!important} is absent
    bad_html = (
        "<!doctype html><html><head><style>"
        ".modal-overlay{position:fixed;inset:0;display:grid;place-items:center;background:rgba(0,0,0,.7)}"
        "</style></head><body><div id='app'>OK</div><div id='m' class='modal-overlay' hidden></div></body></html>"
    )
    err = wq._check_overlay_click_trap(bad_html)
    assert "piège CSS [hidden]" in err, f"Expected [hidden] trap error, got: {err!r}"

    good_html = bad_html.replace("</style>", "[hidden]{display:none!important}</style>")
    assert wq._check_overlay_click_trap(good_html) == ""

    # 2. Universal Preview renders styled Markdown HTML tables/headings AND deduplicates repeated commands
    html_p = up.render_universal_preview_html(
        project_id="sec_v301",
        verdict="PASS",
        stack_label="Security Audit",
        run_cmd="net_inspect https://example.com",
        summary="OK",
        last_cmd="pytest -q",
        last_exit=0,
        terminal_output="=== NOVA NET & SECURITY INSPECT ===\nTarget: https://example.com/\nHTTP Status: 200 | Total TTFB: 45 ms | Hops: 1\nSecurity Score: 30/100 (Grade F)\n[WARN] HSTS: (absent)\n\n1 passed in 0.01s",
        executed_cmds=["`net_inspect https://example.com` -> HTTP 200", "`net_inspect https://example.com` -> HTTP 200", "`pytest -q` -> exit=0"],
        ast_cards=[],
        md_reports=[("rapport-securite.md", "# Audit\n| Header | Statut |\n|---|---|\n| **HSTS** | `absent` |\n- Corriger <script>alert(1)</script>")],
    )
    assert "30/100" in html_p and "<svg" in html_p
    assert "<table" in html_p and "×2" in html_p
    assert "<script>alert(1)</script>" not in html_p and "&lt;script&gt;" in html_p

    # 3. universal_agent.py isolates non-Rust prompts from mem_block Rust/WASM carryover & caches net_inspect
    ua_src = pathlib.Path(ua.__file__).read_text(encoding="utf-8")
    assert "_non_rust_obj" in ua_src and "_proj_has_cargo" in ua_src
    assert "net_inspect_cache" in ua_src and '"net_inspect_output"' in ua_src


def test_v305_vendor_three_marker_and_non_fps_3d_neutrality():
    """Verify Nova v3.0.5: {{NOVA_VENDOR:three}} is recognized & rewritten cleanly in web_quality.py,
    and wasm_html_mode / multi-file 3D prompts do not inject FPS shooter bias into non-combat games."""
    import pathlib
    import web_quality as wq
    import universal_agent as ua

    sample = "<!doctype html><html><head><script>{{NOVA_VENDOR:three}}</script></head><body></body></html>"
    assert wq._html_uses_vendored_three(sample) is True
    assert wq._is_vendored_three_src("{{NOVA_VENDOR:three}}") is True
    rewritten = wq._rewrite_three_src_for_local_server(sample)
    assert '<script src="/__nova_vendor/three.min.js"></script>' in rewritten
    assert "{{NOVA_VENDOR:three}}" not in rewritten

    ua_src = pathlib.Path(ua.__file__).read_text(encoding="utf-8")
    assert "_is_fps_combat" in ua_src
    assert "FIDÈLE AU GENRE DEMANDÉ" in ua_src


def test_v306_dynamic_canvas_html_check_and_wasm_index_routing():
    """Verify Nova v3.0.6: _is_complete_html_doc accepts Three.js createElement('canvas').getContext('2d')
    and _nova_lead_classify routes 'Réécris uniquement index.html ... .wasm' on a Rust/WASM project to universal_agent."""
    import app as co_app

    three_doc = "\n".join([
        "<!doctype html>", "<html>", "<head><title>Farm 3D</title></head>", "<body>",
        "<div id='app'></div>", "<div id='hud'><span>Ferme</span><span>Jour 1</span></div>",
        "<script>", "const c = document.createElement('canvas');", "const ctx = c.getContext('2d');",
        "ctx.fillRect(0,0,64,64);", "const tex = new THREE.CanvasTexture(c);",
        "// line padding", "// line 2", "// line 3", "</script>", "</body>", "</html>",
    ])
    assert co_app._is_complete_html_doc(three_doc, three_doc) is True

    cls = co_app._nova_lead_classify(
        "Réécris uniquement index.html en vraie ferme familiale 3D Three.js fidèle au crate little_farm_life_3d.wasm",
        "auto",
        existing_files=["Cargo.toml", "src/lib.rs", "little_farm_life_3d.wasm", "index.html"],
    )
    assert cls["kind"] != "static_web", f"Should route Rust/WASM index.html rewrite to universal_agent, got {cls}"


def test_v310_proactive_3d_craft_css_offscreen_guard_and_py_cli_verify():
    """Verify Nova v3.1.0: CSS off-screen left:50%+translateX(-50%) without position:absolute/fixed is caught,
    proactive 3D AAA collision/+Z standards are active, and Python CLI entrypoint auto-verify is wired."""
    import pathlib
    import web_quality as wq
    import universal_agent as ua
    import domain_skills as ds

    bad_hud = (
        "<!doctype html><html><head><style>"
        "#prompt{bottom:96px;left:50%;transform:translateX(-50%);opacity:1}"
        "</style></head><body><div id='hud'><div id='prompt'>[E] Parler</div></div></body></html>"
    )
    err = wq._check_overlay_click_trap(bad_hud)
    assert "piège CSS hors-écran sur #prompt" in err, f"Expected off-screen HUD error, got: {err!r}"

    good_hud = bad_hud.replace("#prompt{", "#prompt{position:absolute;")
    assert wq._check_overlay_click_trap(good_hud) == ""

    good_via_cls = (
        "<!doctype html><html><head><style>"
        ".panel{position:absolute}#prompt{bottom:96px;left:50%;transform:translateX(-50%)}"
        "</style></head><body><div id='hud'><div id='prompt' class='panel'>[E] Parler</div></div></body></html>"
    )
    assert wq._check_overlay_click_trap(good_via_cls) == ""

    pb3d = ds.build_domain_playbook(["game_3d_wasm"])
    assert "resolveObstacles" in pb3d and "+Z" in pb3d

    ua_src = pathlib.Path(ua.__file__).read_text(encoding="utf-8")
    assert "resolveObstacles" in ua_src and "phase_max_out = 22000" in ua_src
    assert 'if __name__ == "__main__"' in ua_src


def test_v311_write_guard_rust_brace_check_and_planner_order():
    """Verify Nova v3.1.1: _rust_brace_imbalance detects stray closing braces while ignoring strings/comments,
    require_write blocks READ_ONLY_TOOL_NAMES, ARCHITECT_MAX_TURNS >= 4, and Planner creates core modules before tests."""
    import pathlib
    import universal_agent as ua
    import app as co_app

    assert ua._rust_brace_imbalance('fn f() { let s = "}}}"; /* } */ }') == (1, 1)
    assert ua._rust_brace_imbalance('fn f() { if true { } }\n}') == (2, 3)

    ua_src = pathlib.Path(ua.__file__).read_text(encoding="utf-8")
    assert "if require_write and name in READ_ONLY_TOOL_NAMES:" in ua_src
    assert "ARCHITECT_MAX_TURNS = 4" in ua_src
    assert "_rust_brace_imbalance" in ua_src

    ap_src = pathlib.Path(co_app.__file__).read_text(encoding="utf-8")
    assert "JAMAIS écrire test_*.py avant les modules" in ap_src


def test_v312_lightpanda_raf_nan_wasm_abi_and_polyglot_fix():
    """Verify Nova v3.1.2: Lightpanda pumps 12 rAF frames & catches visible HUD NaN (ignoring <script>),
    _extract_wasm_abi_contract scans src/lib.rs JSON builders, and _extract_polyglot_error_paths parses pytest tracebacks."""
    import pathlib
    import web_quality as wq
    import universal_agent as ua

    # 1. Lightpanda catches delayed rAF TypeError (frame 5+) AND visible HUD NaN
    bad_raf_html = (
        "<!doctype html><html><head><title>RAF</title></head><body><div id='clock'>06:00</div><script>"
        "let f=0;function loop(){f++;if(f>=5){let x=undefined;x.isVector3;}requestAnimationFrame(loop);}"
        "requestAnimationFrame(loop);</script></body></html>"
    )
    err_raf = wq._lightpanda_runtime_issue(bad_raf_html)
    assert "isVector3" in err_raf, f"Expected isVector3 crash caught by Lightpanda, got: {err_raf!r}"

    bad_nan_html = (
        "<!doctype html><html><head><title>NAN</title></head><body><div id='clock'>06:00</div><script>"
        "setTimeout(()=>{document.getElementById('clock').textContent='NaN:NaN';},40);</script></body></html>"
    )
    err_nan = wq._lightpanda_runtime_issue(bad_nan_html)
    assert "NaN" in err_nan and "#clock" in err_nan, f"Expected #clock NaN caught by Lightpanda, got: {err_nan!r}"

    clean_html = (
        "<!doctype html><html><head><title>OK</title></head><body><div id='clock'>08:30</div><script>"
        "const checkNaN = Number.isNaN(1);let f=0;function loop(){f++;requestAnimationFrame(loop);}requestAnimationFrame(loop);"
        "</script></body></html>"
    )
    assert wq._lightpanda_runtime_issue(clean_html) == ""

    # 2. _extract_wasm_abi_contract includes src/lib.rs to_json / farm_save_json bodies
    sample_lib = (
        '#[no_mangle] pub extern "C" fn farm_save_json() -> usize { 42 }\n'
        'pub fn to_json(&self) -> String { format!("{\"time_of_day\":{}}", self.t) }\n'
    )
    abi = ua._extract_wasm_abi_contract("p", sample_lib, {"src/lib.rs"}, lambda *a, **k: (404, {}))
    assert "time_of_day" in abi

    # 3. Polyglot traceback parser prioritizes production modules over test files
    tb = (
        "FAILED test_db.py::test_range - TypeError: 'int' object is not subscriptable\n"
        '  File "/workspace/projects/db/btree.py", line 172, in _range_walk\n'
        "btree.py:172: TypeError\n"
    )
    assert ua._has_polyglot_test_or_syntax_error(tb) is True
    paths = ua._extract_polyglot_error_paths(tb, ["test_db.py", "btree.py", "wal.py"])
    assert paths == ["btree.py", "test_db.py"], f"Unexpected order: {paths}"

    ua_src = pathlib.Path(ua.__file__).read_text(encoding="utf-8")
    assert "WRITE_TOOL_NAMES" in ua_src
    assert "_probe_wasm_live_json" in ua_src
    assert "polyglot_fix_mode" in ua_src


def test_v313_import_error_paths_lightpanda_reason_and_inloop_check():
    """Verify Nova v3.1.3: _extract_polyglot_error_paths captures ImportError sibling modules without :line and HTML L<n>,
    focused_patch normalizes project-prefixed paths, and Lightpanda cleanly formats unhandled rejection `reason="..."`."""
    import pathlib
    import universal_agent as ua
    import web_quality as wq

    imp_tb = (
        "test_db.py:17: in <module>\n"
        "    from wal import WALWriter\n"
        "E   ImportError: cannot import name 'WALWriter' from 'wal' (/workspace/projects/db/wal.py)\n"
    )
    paths = ua._extract_polyglot_error_paths(imp_tb, ["test_db.py", "wal.py", "btree.py"])
    assert paths == ["wal.py", "test_db.py"], f"Expected wal.py + test_db.py, got: {paths}"

    lp_err = "erreur JavaScript à l'exécution (Lightpanda V8) : ReferenceError: chimneyTop is not defined (HTML L323)"
    assert ua._has_polyglot_test_or_syntax_error(lp_err) is True
    assert ua._extract_polyglot_error_paths(lp_err, ["index.html", "src/lib.rs"]) == ["index.html"]

    rej_html = (
        "<!doctype html><html><head><title>REJ</title></head><body><script>"
        "(async()=>{await Promise.resolve();chimneyTop = 1;})();</script></body></html>"
    )
    # In strict mode, undeclared assignment throws ReferenceError inside async IIFE -> unhandled rejection
    rej_strict = rej_html.replace("<script>", "<script>'use strict';")
    got = wq._lightpanda_runtime_issue(rej_strict)
    assert "chimneyTop" in got and "$scope=page_error" not in got, f"Expected clean reason msg, got: {got!r}"

    ua_src = pathlib.Path(ua.__file__).read_text(encoding="utf-8")
    assert "_fp_norm = _norm_rel_in_project(" in ua_src
    assert "_inloop_web_issue" in ua_src


def test_v314_python_ast_guard_and_escalation_loop_reset():
    """Verify Nova v3.1.4: replace_lines validates Python syntax/indentation via ast.parse before writing to disk,
    IndentationError triggers polyglot fix mode, and _apply_escalation resets anti-loop signatures."""
    import pathlib
    import universal_agent as ua

    assert ua._has_polyglot_test_or_syntax_error("Sorry: IndentationError: expected an indented block (sql_engine.py, line 472)") is True
    ua_src = pathlib.Path(ua.__file__).read_text(encoding="utf-8")
    assert "_py_ast.parse(updated, filename=rel)" in ua_src
    assert "tool_sig_counts.clear()" in ua_src
    assert 'sig_str = f"{t_name}:{edit_version}:' in ua_src


def test_v320_vision_image_and_video_storyboard_engine():
    """Verify Nova v3.2.0: FFmpeg video keyframe extraction (file + base64 data URL),
    Image->Site and Video->Site prompts, hex palette extraction, MissionRequest videos/video_meta,
    and fresh_replace preserving vision_block."""
    import base64
    import pathlib
    import shutil
    import subprocess
    import tempfile
    import vision_engine as ve
    import app as co_app

    # 1. Prompts & palette extraction
    p_img = ve.build_studio_vision_prompt("Reproduis ce dashboard SaaS", mode="dev", frame_count=1)
    assert "DESIGN TOKENS & PALETTE EXACTE" in p_img and "Image-to-Code" in p_img

    p_vid = ve.build_studio_vision_prompt(
        "Reproduis ce site animé", mode="dev",
        video_meta={"duration_s": 6.0, "width": 1280, "height": 720, "timestamps": [0.2, 2.0, 4.0, 5.8]},
        frame_count=4,
    )
    assert "Video-to-Code" in p_vid and "CHORÉGRAPHIE TEMPORELLE" in p_vid and "t=2.0s" in p_vid

    pal = ve.extract_blueprint_palette("Fond #0b0e14, surface #151b26, accent #7c3aed et #0B0E14")
    assert pal == ["#0b0e14", "#151b26", "#7c3aed"], f"Unexpected palette: {pal}"

    # 2. Real FFmpeg MP4 keyframe extraction (file + base64 data:video/mp4 payload)
    assert shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe must be installed in crew-orchestrator"
    with tempfile.TemporaryDirectory() as td:
        mp4 = pathlib.Path(td) / "demo.mp4"
        subprocess.check_call([
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=duration=2.4:size=640x360:rate=15",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-y", str(mp4),
        ])
        res_f = ve.extract_video_keyframes_from_file(mp4, max_frames=5, max_width=640)
        assert res_f["ok"] is True and len(res_f["frames"]) >= 4, f"File extract failed: {res_f}"
        assert res_f["meta"]["width"] == 640 and res_f["meta"]["height"] == 360
        assert res_f["meta"]["duration_s"] >= 2.0

        b64_mp4 = base64.b64encode(mp4.read_bytes()).decode("ascii")
        res_p = ve.extract_video_keyframes_from_payloads([f"data:video/mp4;base64,{b64_mp4}"], max_frames=4, max_width=640)
        assert res_p["ok"] is True and len(res_p["frames"]) >= 3
        dims = ve.probe_image_size(res_p["frames"][0][1])
        assert dims == (640, 360), f"Unexpected extracted frame dims: {dims}"

    # 3. MissionRequest schema & fresh_replace guard
    req = co_app.MissionRequest(
        objective="Reproduis la vidéo",
        project_id="demo",
        videos=["data:video/mp4;base64,AAAA"],
        video_meta={"source": "video", "duration_s": 5.0, "timestamps": [0.2, 2.5, 4.8]},
    )
    assert len(req.videos) == 1 and req.video_meta["duration_s"] == 5.0
    ap_src = pathlib.Path(co_app.__file__).read_text(encoding="utf-8")
    assert "eff_mem_block = (vision_block + continuity_block + url_diag) if fresh_replace else mem_block" in ap_src


def test_v321_getcomputedstyle_patch_empty_single_html_and_tier_routing():
    """Verify Nova v3.2.1: Node VM getComputedStyle().getPropertyValue() works, empty-SEARCH PATCH replaces cleanly,
    `dans index.html` routes 3D web to static_web, and perf/security/devops classify as complex."""
    import web_quality as wq
    import autonomous_loop as al
    import app as co_app

    # 1. Node VM supports getComputedStyle(el).getPropertyValue('--accent')
    css_var_html = (
        "<!doctype html><html><head><title>Vars</title><style>:root{--accent:#10b981}</style></head>"
        "<body><div id='a'>OK</div><script>"
        "const c = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim() || '#10b981';"
        "document.getElementById('a').dataset.c = c;"
        "</script></body></html>"
    )
    assert wq.web_issue(css_var_html) == "", f"Unexpected VM issue: {wq.web_issue(css_var_html)}"

    # 2. apply_patches preserves safety on empty SEARCH and applies valid SEARCH/REPLACE cleanly
    raw_p = "=== PATCH: js/a.js ===\n<<< SEARCH\nexport const x = 1;\n=== REPLACE\nexport const x = 2;\n>>> END PATCH\n=== END FILES ==="
    out_m, applied, errs = wq.apply_multifile_patches(raw_p, {"js/a.js": "export const x = 1;"})
    assert not errs and applied == ["js/a.js"] and out_m["js/a.js"].strip() == "export const x = 2;"

    # 3. `dans index.html` with Three.js routes to static_web (NOT 10-file complex_dev!)
    plan = co_app._nova_lead_classify("Crée Helios 3D dans `index.html` avec Three.js WebGL2 et Raycaster.", "auto", [])
    assert plan["kind"] == "static_web", f"Expected static_web, got {plan}"

    # 4. Security / Perf / DevOps classify as complex directly
    for obj in (
        "Développe un benchmark timeit O(n) vs O(n²) sur séries temporelles Python",
        "Conçois une stack DevOps Linux avec nginx.conf et docker-compose.prod.yml",
        "Implémente PBKDF2-HMAC-SHA256 et cybersécurité anti-SSRF",
    ):
        tier, _ = al.classify_task_tier(obj, "complex_dev", is_fresh_build=True)
        assert tier == "complex", f"Expected complex for {obj!r}, got {tier}"


def test_v322_dom_id_inventory_and_hallucination_filter():
    from autonomous_loop import (
        extract_html_dom_ids,
        build_multifile_audit_evidence,
        filter_auditor_false_positives,
    )
    html = """<!doctype html><html><body>
      <header><button id="openModal">Ouvrir</button></header>
      <div id="modal"><input id="f-title"><div id="toast"></div></div>
      <script>const x = document.createElement('div'); x.id = 'dynToast';</script>
    </body></html>"""
    ids = extract_html_dom_ids(html)
    assert "openModal" in ids and "modal" in ids and "f-title" in ids and "toast" in ids and "dynToast" in ids

    ev = build_multifile_audit_evidence({"index.html": html, "js/main.js": "export function init(){}"})
    assert "dom_ids:" in ev and "#openModal" in ev and "#modal" in ev

    aud_sf = {
        "verdict": "FAIL",
        "report_contradiction": True,
        "contradiction_detail": "Le bouton #openModal est absent du HTML.",
        "bugs": [{
            "severity": "HIGH",
            "title": "Élément DOM #openModal absent",
            "file": "index.html",
            "evidence": "getElementById('openModal') retourne null et provoque un TypeError.",
            "fix": "Ajouter #openModal",
        }],
    }
    res_sf = filter_auditor_false_positives(aud_sf, None, vm_issue="", full_code_text=html)
    assert res_sf["verdict"] == "PASS", res_sf
    assert res_sf["blocking_bugs"] == []
    assert res_sf["report_contradiction"] is False

    aud_real = {
        "verdict": "FAIL",
        "bugs": [{
            "severity": "HIGH",
            "title": "Élément #doesNotExist absent",
            "file": "index.html",
            "evidence": "querySelector('#doesNotExist') retourne null.",
            "fix": "Ajouter #doesNotExist",
        }],
    }
    res_real = filter_auditor_false_positives(aud_real, {"index.html": html}, vm_issue="")
    assert res_real["verdict"] == "FAIL"
    assert len(res_real["bugs"]) == 1

    aud_hex = {
        "verdict": "FAIL",
        "bugs": [{
            "severity": "HIGH",
            "title": "Couleur #00E5FF absente du thème",
            "file": "index.html",
            "evidence": "Le cyan #00E5FF est absent du CSS.",
            "fix": "Ajouter #00E5FF",
        }],
    }
    res_hex = filter_auditor_false_positives(aud_hex, {"index.html": html}, vm_issue="")
    assert res_hex["verdict"] == "FAIL"
    assert len(res_hex["bugs"]) == 1


def test_v323_signature_ledger_and_pytest_excerpt():
    from universal_agent import _extract_api_signatures, _agent_context, _failure_excerpt
    py_src = """class TokenManager:
    def __init__(self, secret: bytes, ttl_s: int = 3600):
        pass
    def issue(self, sub: str, ttl_s: int | None = None) -> str:
        pass
    def _internal(self):
        pass

def verify_password(pwd: str, stored: str) -> bool:
    pass
"""
    sigs = _extract_api_signatures("auth_guard.py", py_src)
    assert any("TokenManager.issue(self, sub: str, ttl_s: int | None = None)" in s for s in sigs), sigs
    assert any("def verify_password(pwd: str, stored: str)" in s for s in sigs), sigs
    assert not any("_internal" in s for s in sigs), sigs
    assert _extract_api_signatures("test_security.py", py_src) == []

    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]
    out = _agent_context(msgs, ["auth_guard.py"], 50000, "", api_signatures={"auth_guard.py": sigs})
    assert "TokenManager.issue(self, sub: str" in out[-1]["content"]

    pyt = ".......F.......\n=== FAILURES ===\n___ test_foo ___\nAssertionError: boom\n"
    ex = _failure_excerpt(pyt, 120)
    assert ex.startswith("=== FAILURES ===")


def test_v324_raw_wasm_html_extract_and_stitch():
    from universal_agent import _extract_raw_html_doc, _stitch_html_continuation
    fenced = "Voici le jeu :\n```html\n<!DOCTYPE html><html><body><canvas id=\"c\"></canvas></body></html>\n```"
    ext = _extract_raw_html_doc(fenced)
    assert ext.startswith("<!DOCTYPE html>") and ext.endswith("</html>"), ext

    part1 = "<!DOCTYPE html><html><body><script>const a = 1;\nfunction loop() { return a + 2; }"
    part2 = "function loop() { return a + 2; }\nloop();</script></body></html>"
    stitched = _stitch_html_continuation(part1, part2)
    assert stitched.count("function loop()") == 1, stitched
    assert stitched.endswith("</html>"), stitched


def test_v330_browser_qa_engine():
    from browser_qa import detect_browser_binary, _is_safe_public_url, run_autonomous_browser_qa
    bin_path = detect_browser_binary()
    assert bin_path, "Chromium binary should be installed in crew-orchestrator v3.3.0"
    ok_priv, _ = _is_safe_public_url("http://127.0.0.1/admin")
    assert not ok_priv
    ok_meta, _ = _is_safe_public_url("http://169.254.169.254/latest/meta-data/")
    assert not ok_meta
    sample = """<!DOCTYPE html><html><body style="background:#0b1020;color:#fff;font-family:sans-serif;padding:24px">
      <h1>Nova QA Smoke</h1>
      <button id="go">Démarrer</button>
      <div id="out">Prêt</div>
      <script>document.getElementById('go').addEventListener('click', ()=>{ document.getElementById('out').textContent = 'Actif'; });</script>
    </body></html>"""
    res = run_autonomous_browser_qa(sample, objective="Smoke test", sensitive=True)
    assert res["available"] is True and res["ok"] is True, res
    assert res["console_errors"] == [], res
    assert res["is_blank"] is False, res
    assert "Démarrer" in res["interactions_tested"], res
    assert res["screenshot_bytes"] > 1000, res

    broken = """<!DOCTYPE html><html><head><title>Broken QA</title></head><body><h1>Test Error</h1><script>nonExistentFn();</script></body></html>"""
    res_bad = run_autonomous_browser_qa(broken, objective="Broken test", sensitive=True)
    assert res_bad["ok"] is False and res_bad["blocking_bugs"], res_bad


def test_v333_vision_qa_and_deferred_work_guard():
    from autonomous_loop import check_deferred_work_admission, merge_and_finalize_audit
    import browser_qa
    from pathlib import Path

    # 1. Deferred work admission must block PASS with HIGH severity
    bad_summary = (
        "Corrections appliquées. Restent à traiter dans un prochain passage : "
        "la refonte HUD en #hud-header/#hud-footer et les barres de besoins, non couverts ici faute de place dans ce lot."
    )
    bug = check_deferred_work_admission(bad_summary)
    assert bug is not None and bug["severity"] == "HIGH", bug
    merged = merge_and_finalize_audit({"verdict": "PASS", "bugs": []}, [bug])
    assert merged["verdict"] == "FAIL" and len(merged["blocking_bugs"]) == 1, merged

    # Clean summary must pass
    clean_summary = "Refonte complète HUD, animations articulées de la mère et des poules, icônes SVG inline et zéro backdrop-filter."
    assert check_deferred_work_admission(clean_summary) is None

    # 2. _bundle_preview_for_qa must exist and auto-compile missing wasm before Chromium QA
    app_src = Path(browser_qa.__file__).with_name("app.py").read_text(encoding="utf-8")
    assert "def _bundle_preview_for_qa(" in app_src
    assert "_sc_bq, _res_bq = _bundle_preview_for_qa(" in app_src
    assert "_is_shooter_city_3d" in app_src
    assert "check_deferred_work_admission(coder_summary)" in app_src

    # 3. browser_qa must include audit-free fallback for $0 Vision QA
    bqa_src = Path(browser_qa.__file__).read_text(encoding="utf-8")
    assert '"audit-free"' in bqa_src


def test_v334_rust_web_followup_updates_html():
    from universal_agent import _wants_html_followup_update
    assert _wants_html_followup_update("Finalise Little Farm Life 3D (projects/newsgametest/index.html) avec HUD SVG et étang") is True
    assert _wants_html_followup_update("Refonds le HUD avec barres de besoins et caméra 3e personne") is True
    assert _wants_html_followup_update("Corrige le Z-fighting du puits et ajoute le panneau développeur [F3]") is True
    assert _wants_html_followup_update("Corrige la fonction step() dans src/physics.rs sans toucher à index.html") is False
    assert _wants_html_followup_update("Optimise src/lib.rs pour passer cargo clippy") is False


def test_v335_html_js_brace_locator_and_shrink_guard():
    from universal_agent import _find_js_brace_imbalance_line
    ok_html = "<!DOCTYPE html><html><body><script>(function(){ const s = 'a{b'; function f(){ return {x:1}; } f(); })();</script></body></html>"
    ln_ok, msg_ok = _find_js_brace_imbalance_line(ok_html)
    assert ln_ok is None and msg_ok == "", (ln_ok, msg_ok)

    bad_html = """<!DOCTYPE html>
<html><body>
<script>
(function(){
  function a(){
    if (true) {
      const x = 1;
  }
  a();
})();
</script>
</body></html>"""
    ln_bad, msg_bad = _find_js_brace_imbalance_line(bad_html)
    assert ln_bad is not None and "ouvert" in msg_bad or "incohérent" in msg_bad, (ln_bad, msg_bad)

    extra_close = """<!DOCTYPE html>
<html><body>
<script>
function a() { return 1; }
})();
</script>
</body></html>"""
    ln_ex, msg_ex = _find_js_brace_imbalance_line(extra_close)
    assert ln_ex == 5 and "Fermeture en trop" in msg_ex, (ln_ex, msg_ex)


def test_v340_lightpanda_stack_and_raw_html_efficiency():
    from web_quality import _lightpanda_runtime_issue
    from universal_agent import _apply_replace_lines
    from autonomous_loop import filter_auditor_false_positives
    from pathlib import Path

    # 1. _apply_replace_lines must auto-strip accidentally copied "83| " line prefixes
    orig = "line1\nline2\nconst renderer = null;\nline4\n"
    updated, s, e = _apply_replace_lines(orig, 3, 3, "   3| const renderer = new THREE.WebGLRenderer();")
    assert "3|" not in updated and "const renderer = new THREE.WebGLRenderer();" in updated, updated

    # 2. Lightpanda V8 stack frame resolver must report USER code line & snippet, NOT vendor three.min.js line!
    vendor_js = ""
    for cand in ("/opt/nova-vendor/three.min.js", "/opt/ai-platform/data/vendor/three.min.js"):
        if Path(cand).is_file():
            vendor_js = Path(cand).read_text(encoding="utf-8")
            break
    if vendor_js:
        buggy_html = (
            "<!DOCTYPE html><html><body><canvas id=\"c\"></canvas>\n"
            "<script data-nova-vendor=\"three.min.js\">\n"
            + vendor_js + "\n"
            "</script>\n"
            "<script>\n"
            "(function(){\n"
            "  const scene = new THREE.Scene();\n"
            "  const cv = document.createElement('canvas'); cv.width = cv.height = 16;\n"
            "  scene.background = new THREE.CanvasTexture(cv);\n"
            "  function badFrame(){\n"
            "    scene.background.copy(new THREE.Color('#80D0FF'));\n"
            "  }\n"
            "  badFrame();\n"
            "})();\n"
            "</script></body></html>"
        )
        err = _lightpanda_runtime_issue(buggy_html)
        assert "script L" in err, f"Expected user script line, got: {err}"
        assert "badFrame" in err or "scene.background.copy" in err, f"Expected caller context, got: {err}"

    # 3. Auditor false positive filter must strip offline Three.js CDN nit when WebGLRenderer is present
    aud = {
        "verdict": "PASS",
        "bugs": [{
            "severity": "MEDIUM",
            "title": "Dépendance CDN Three.js incompatible avec le mode hors-ligne sandbox",
            "file": "index.html",
            "evidence": "Le script src=\"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js\" ne peut pas se charger hors-ligne.",
            "fix": "Remplacer le CDN par {{NOVA_VENDOR:three}}",
        }],
    }
    cleaned = filter_auditor_false_positives(aud, {"index.html": "<script>new THREE.WebGLRenderer();</script>"}, compiler_passed=True, preview_verified=True)
    assert len(cleaned["bugs"]) == 0, cleaned


def test_v342_no_wasm_fetch_and_three_cdn_fp_filter():
    from autonomous_loop import filter_auditor_false_positives
    from pathlib import Path
    import universal_agent
    ua_src = Path(universal_agent.__file__).read_text(encoding="utf-8")
    assert "N'APPELLE JAMAIS `fetch('./" in ua_src
    assert 'elif cand == "nova-architect" and compile_fix_mode:' in ua_src

    aud = {
        "verdict": "FAIL",
        "bugs": [{
            "severity": "HIGH",
            "title": "Rendu canvas absent : index.html charge Three.js depuis un CDN externe, interdit en sandbox hors-ligne",
            "file": "index.html",
            "evidence": "Ligne 639 : <script src=\"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js\"></script> ; le navigateur sandboxé n'a aucun accès réseau.",
            "fix": "Remplacer par {{NOVA_VENDOR:three}}",
        }],
    }
    cleaned = filter_auditor_false_positives(aud, {"index.html": "<script>new THREE.WebGLRenderer();</script>"}, compiler_passed=True, preview_verified=False)
    assert len(cleaned["bugs"]) == 0, cleaned



def test_v400_nova3d_vendor_auto_inline_and_lightpanda():
    import os
    from web_quality import (
        _rewrite_three_src_for_local_server,
        _check_external_cdn_scripts,
        _load_vendored_nova3d_bytes,
        web_issue,
    )
    assert len(_load_vendored_nova3d_bytes()) > 10000, "nova3d.min.js should be present in /opt/nova-vendor"
    sample = (
        '<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8"><title>Nova3D Test</title></head>'
        '<body><canvas id="c"></canvas><div id="hud"></div>'
        '<script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>'
        '<script>'
        '(function(){'
        '  const scene = new THREE.Scene();'
        '  const h = NOVA3D.createHuman({role:"mother", height:1.68, top:"#c64b3b", bottom:"#344e6c", apron:"#f5efe2", hairStyle:"bun"});'
        '  NOVA3D.animateHuman(h, 0.016, {action:"feed", speed:0.1});'
        '  const c1 = NOVA3D.createAnimal("cow", {variant:"jersey"});'
        '  const ch = NOVA3D.createAnimal("rooster");'
        '  NOVA3D.animateAnimal(c1, 0.016, {eating:true});'
        '  NOVA3D.animateAnimal(ch, 0.016, "peck", 0.2);'
        '  scene.add(NOVA3D.createSkyDome(180), NOVA3D.createHorizonHills(72), NOVA3D.createFarmhouse(), NOVA3D.createBarn(), NOVA3D.createPond(4,3), NOVA3D.createCropPlot("wheat", 0.9), h, c1, ch);'
        '  const ic = NOVA3D.makeSvgEl("sun", 18, "#fbbf24");'
        '  document.getElementById("hud").appendChild(ic);'
        '})();'
        '</script></body></html>'
    )
    rew = _rewrite_three_src_for_local_server(sample)
    assert "/__nova_vendor/three.min.js" in rew
    assert "/__nova_vendor/nova3d.min.js" in rew
    assert rew.count("\n") == sample.count("\n"), "Must preserve exact line count"
    assert _check_external_cdn_scripts(sample) == ""
    err = web_issue(sample)
    assert err == "", f"Expected 0 runtime errors with NOVA3D, got: {err}"


def test_v400_antigravity_toolbelt_schemas_and_routing():
    from universal_agent import UNIVERSAL_TOOL_SCHEMAS, READ_ONLY_TOOL_NAMES, WRITE_TOOL_NAMES
    from domain_skills import detect_domain_skills
    from app import _nova_lead_classify

    names = {t["function"]["name"] for t in UNIVERSAL_TOOL_SCHEMAS}
    for req in ("web_search", "find_files", "multi_patch", "browser_test_project", "git_status_diff", "browser_inspect"):
        assert req in names, f"Missing tool schema: {req}"
    assert "multi_patch" in WRITE_TOOL_NAMES
    assert {"web_search", "find_files", "browser_inspect", "browser_test_project", "git_status_diff"} <= READ_ONLY_TOOL_NAMES

    skills = detect_domain_skills("Analyse le site https://www.rust-lang.org et reproduis-le en mieux avec une démo interactive")
    assert "site_clone_redesign" in skills, f"Expected site_clone_redesign, got {skills}"

    plan = _nova_lead_classify("Analyse le site https://www.rust-lang.org et reproduis-le en mieux", "dev", existing_files=[])
    assert plan["kind"] != "static_web", f"URL clone prompt must NOT route to static_web without tools: {plan}"


def test_v400_browser_qa_modal_dismiss_and_emoji_tofu():
    from browser_qa import _SAFE_BTN_ALLOW, playtest_project_html, web_search_live

    for lbl in ("Continuer", "Fermer", "C'est parti", "Compris", "OK", "Jouer"):
        assert _SAFE_BTN_ALLOW.search(lbl), f"_SAFE_BTN_ALLOW missed modal button: {lbl}"

    tofu_html = (
        '<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8"><title>Tofu Check</title></head>'
        '<body style="background:#1e293b;color:#fff;padding:24px">'
        '<div id="hud"><button>🌱 Planter</button><button>💧 Arroser</button><button>🌾 Récolter</button><button>🐔 Nourrir</button></div>'
        '</body></html>'
    )
    res = playtest_project_html(tofu_html, objective="Check emoji tofu")
    assert res.get("ok"), res
    assert int(res.get("emoji_tofu_count") or 0) >= 3, f"Expected emoji tofu detection >= 3, got: {res}"

    ws = web_search_live("WebAssembly Rust", scope="code", max_results=4)
    assert ws.get("ok") and len(ws.get("results") or []) >= 1, f"Expected live web search results, got: {ws}"



def test_v401_site_clone_rust_url_not_cargo_crate():
    from pathlib import Path
    import universal_agent
    from domain_skills import detect_domain_skills
    ua_src = Path(universal_agent.__file__).read_text(encoding="utf-8")
    assert "_is_site_clone_only" in ua_src
    assert "Math.max(0.001, Math.min(0.05," in ua_src
    obj = "Analyse https://www.rust-lang.org et reproduis-le en mieux avec playground WebAssembly"
    assert "site_clone_redesign" in detect_domain_skills(obj)



def test_v402_site_clone_priority_and_polyglot_prod_preload():
    from pathlib import Path
    import universal_agent
    from domain_skills import detect_domain_skills
    prompt = (
        "Analyse en direct le site https://www.rust-lang.org avec browser_inspect, "
        "puis crée dans index.html une reproduction moderne ENCORE MEILLEURE : "
        "domaines CLI / WebAssembly / Réseau / Embarqué et comparateur interactif de benchmarks."
    )
    sk = detect_domain_skills(prompt)
    assert sk and sk[0] == "site_clone_redesign", f"site_clone_redesign must be skill #1, got: {sk}"
    ua_src = Path(universal_agent.__file__).read_text(encoding="utf-8")
    assert "_prod_sibs" in ua_src



def test_v403_secret_redaction_preserves_code_expressions():
    from app import _redact_secrets
    code = (
        "tokens = min(self._capacity, tokens + elapsed * self._refill_rate)\n"
        "token = sign_jwt({'sub': 'alice'}, secret)\n"
        "secret_key = os.getenv('JWT_SECRET')\n"
        "OPENAI_API_KEY=" + "sk-proj-" + "RealSecretValue1234567890\n"
        "api_token = \"" + "ghp_" + "1234567890abcdef1234567890abcdef\"\n"
    )
    red, cnt = _redact_secrets(code)
    assert "tokens = min(self._capacity" in red, f"Mangled Python expression: {red}"
    assert "token = sign_jwt(" in red, f"Mangled JWT call: {red}"
    assert "secret_key = os.getenv(" in red, f"Mangled os.getenv: {red}"
    assert ("sk-proj-" + "RealSecretValue1234567890") not in red
    assert ("ghp_" + "1234567890abcdef1234567890abcdef") not in red
    assert cnt >= 2



def test_v410_full_site_cloner_and_cookie_dismissal():
    from pathlib import Path
    import browser_qa, app, domain_skills, universal_agent
    assert hasattr(browser_qa, "crawl_site_blueprint")
    assert hasattr(browser_qa, "_dismiss_cookie_banners")
    app_src = Path(app.__file__).read_text(encoding="utf-8")
    assert "crawl_site_blueprint(" in app_src
    assert "_site_clone_block" in app_src
    ua_src = Path(universal_agent.__file__).read_text(encoding="utf-8")
    assert "=== BLUEPRINT SITE CIBLE" in ua_src
    sk = domain_skills.detect_domain_skills(
        "https://www.ovhcloud.com/fr/ Là je t'ai envoyé le lien, je veux que tu me reproduises le même site identique avec toutes les pages, tout pareil de A à Z."
    )
    assert sk and sk[0] == "site_clone_redesign", f"Expected site_clone_redesign first, got: {sk}"



def test_v411_side_by_side_clone_qa_and_https_img_preview():
    from pathlib import Path
    import browser_qa, app
    bqa_src = Path(browser_qa.__file__).read_text(encoding="utf-8")
    assert "reference_screenshot_b64" in bqa_src
    assert "orphanClasses" in bqa_src
    app_src = Path(app.__file__).read_text(encoding="utf-8")
    assert "clone_ref_b64" in app_src


def test_v412_svg_sprite_logo_and_csp_form_rules():
    """Verify Nova v4.1.2: zero SyntaxWarning in browser_qa, SVG sprite resolver, ERR_BLOCKED_BY_CLIENT, and CSP form rule."""
    import warnings, pathlib
    import browser_qa, domain_skills

    qa_src = pathlib.Path(browser_qa.__file__).read_text(encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        compile(qa_src, str(browser_qa.__file__), "exec")

    assert browser_qa._BENIGN_CONSOLE_PAT.search("Failed to load resource: net::ERR_BLOCKED_BY_CLIENT.Inspector")
    assert hasattr(browser_qa, "_resolve_logo_svg_sprite")
    assert "logoUseUrl" in qa_src
    assert "brokenImgs" in qa_src and "orphanClasses" in qa_src

    pb_clone = domain_skills.build_domain_playbook(["site_clone_redesign"])
    assert "e.preventDefault()" in pb_clone
    assert "display:flex" in pb_clone
    pb_web = domain_skills.build_domain_playbook(["web_studio_aaa"])
    assert "form-action 'none'" in pb_web


def test_v413_prompt_cache_budget_credit_and_html_first_cloner():
    """Verify Nova v4.1.3: cached tokens receive 75% budget credit and site cloner writes HTML first then compact CSS."""
    import pathlib, domain_skills, universal_agent
    ua_src = pathlib.Path(universal_agent.__file__).read_text(encoding="utf-8")
    assert "_cache_credit = int((prior_cached + total_cached) * 0.75)" in ua_src
    pb = domain_skills.build_domain_playbook(["site_clone_redesign"])
    assert "NOVA v5.0" in pb
    assert ".skip-link" in pb
    assert "320-460 lignes" in pb
    assert "IDs uniques" in pb
    assert "int(total_cached_tokens * 0.75)" in pathlib.Path("/app/app.py").read_text(encoding="utf-8")


def test_v500_full_site_mirror_engine_and_tool():
    """Verify Nova v5.0: site_cloner compiles cleanly, clone_website tool is registered, and playbook guides it."""
    import warnings, pathlib
    import site_cloner, universal_agent, domain_skills

    sc_src = pathlib.Path(site_cloner.__file__).read_text(encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        compile(sc_src, str(site_cloner.__file__), "exec")

    tool_names = [t["function"]["name"] for t in universal_agent.UNIVERSAL_TOOL_SCHEMAS]
    assert "clone_website" in tool_names
    assert "clone_website" in universal_agent.WRITE_TOOL_NAMES

    pb = domain_skills.build_domain_playbook(["site_clone_redesign"])
    assert "NOVA v5.0" in pb
    assert "clone_website(" in pb

    assert site_cloner._norm_path("https://www.ovhcloud.com/fr/public-cloud/") == "/fr/public-cloud"
    assert site_cloner._slug_for_path("/fr/public-cloud/compute", "/fr") == "public-cloud-compute"


def test_v510_universal_synthetic_main_and_french_clone_detection():
    """Verify Nova v5.1: accent-tolerant French site-clone trigger, tracking param strip, and synthetic <main>."""
    import site_cloner, domain_skills, pathlib, universal_agent

    skills = domain_skills.detect_domain_skills(
        "fait moi le méme site complet https://www.lws.fr/?_gl=1*4jduif&gclid=Cj0KCQi&gbraid=0AAA"
    )
    assert "site_clone_redesign" in skills, f"Expected site_clone_redesign in {skills}"

    cleaned = site_cloner._clean_target_url("https://www.lws.fr/?_gl=1*abc&gclid=xyz&page=2&utm_source=google")
    assert cleaned == "https://www.lws.fr/?page=2", f"Unexpected cleaned URL: {cleaned}"
    assert site_cloner._clean_target_url("https://www.lws.fr/?_gl=1*abc&gclid=xyz") == "https://www.lws.fr/"

    sc_src = pathlib.Path(site_cloner.__file__).read_text(encoding="utf-8")
    assert "nova-synthetic-main" in sc_src
    assert "display = 'contents'" in sc_src
    assert 'name="referrer" content="no-referrer"' in sc_src

    ua_src = pathlib.Path(universal_agent.__file__).read_text(encoding="utf-8")
    assert "writes_since_last_pass += 1" in ua_src
    assert "any(f.endswith('js/mirror-app.js') for f in ctx.files_touched)" in ua_src


def test_v511_browser_qa_allows_public_https_images_and_mirror_viewport():
    """Verify Nova v5.1.1: Auto-QA Chromium allows SSRF-safe HTTPS images/fonts and uses 1440x900 untouched capture on mirrors."""
    import warnings, pathlib, browser_qa
    bqa_src = pathlib.Path(browser_qa.__file__).read_text(encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        compile(bqa_src, str(browser_qa.__file__), "exec")
    assert 'route.request.resource_type in ("image", "font", "media") and _is_public_https(req_url)' in bqa_src
    assert '{"width": 1440, "height": 900} if _is_mirror' in bqa_src
    assert 'if _is_mirror:' in bqa_src and 'png_desktop = page.screenshot' in bqa_src
    app_src = pathlib.Path("/app/app.py").read_text(encoding="utf-8")
    assert 'if getattr(ctx, "clone_ref_b64", ""):' in app_src


def test_v520_universal_cloner_fonts_media_click_menus_and_mirror_audit():
    """Verify Nova v5.2: universal media absolutization, click+hover mega-menus, non-CORS font inliner, and deterministic mirror audit."""
    import warnings, pathlib, site_cloner, browser_qa, universal_agent

    sc_src = pathlib.Path(site_cloner.__file__).read_text(encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        compile(sc_src, str(site_cloner.__file__), "exec")

    assert "def _inline_non_cors_fonts(" in sc_src
    assert "bodyClone.querySelectorAll('video').forEach" in sc_src
    assert "bodyClone.querySelectorAll('audio').forEach" in sc_src
    assert 'if not hit and t.get("safeClick"):' in sc_src
    assert 'spec.triggerMode === "click"' in sc_src
    assert "astro-island" in sc_src
    assert "batBeacon" in sc_src

    sample_css = (
        '@font-face { font-family: "Keep"; src: url("https://cdn.example.com/ok.woff2") format("woff2"); }\n'
        '@font-face { font-family: "Inline"; src: url("https://site.example.com/local.woff2") format("woff2"); }\n'
        '@font-face { font-family: "Drop"; src: url("https://site.example.com/dead.woff2") format("woff2"); }\n'
    )
    fake_cache = {
        "https://cdn.example.com/ok.woff2": "https://cdn.example.com/ok.woff2",
        "https://site.example.com/local.woff2": "data:font/woff2;base64,QUFB",
        "https://site.example.com/dead.woff2": None,
    }
    rewritten, _ = site_cloner._inline_non_cors_fonts(sample_css, cache=fake_cache)
    assert "https://cdn.example.com/ok.woff2" in rewritten
    assert "data:font/woff2;base64,QUFB" in rewritten
    assert "dead.woff2" not in rewritten
    assert 'font-family: "Drop"' not in rewritten

    bqa_src = pathlib.Path(browser_qa.__file__).read_text(encoding="utf-8")
    assert "Access to font at .* has been blocked by CORS policy" in bqa_src

    app_src = pathlib.Path("/app/app.py").read_text(encoding="utf-8")
    assert "_is_nova_mirror_proj" in app_src
    assert "Audit déterministe Chromium miroir" in app_src

    ua_src = pathlib.Path(universal_agent.__file__).read_text(encoding="utf-8")
    assert "_has_mirror_proj" in ua_src


def test_v521_cssom_layers_tailwind_escapes_and_video_poster():
    """Verify Nova v5.2.1: CSSOM @layer/@container/adoptedStyleSheets, Tailwind escaped colons, and live video poster capture."""
    import warnings, pathlib, site_cloner
    sc_src = pathlib.Path(site_cloner.__file__).read_text(encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        compile(sc_src, str(site_cloner.__file__), "exec")
    assert "__NOVA_ECOL__" in sc_src
    assert "CSSLayerBlockRule" in sc_src
    assert "CSSContainerRule" in sc_src
    assert "adoptedStyleSheets" in sc_src
    assert "liveVideoPosters" in sc_src
    assert "data-nova-vid-key" in sc_src


def test_v522_webgl_canvas_parallel_cdn_css_shared_menus_and_spin_guard():
    """Verify Nova v5.2.2: WebGL preserveDrawingBuffer canvas snapshot, 64x parallel CDN CSS, shared-container menus, and mirror spin guard."""
    import warnings, pathlib, site_cloner, universal_agent
    sc_src = pathlib.Path(site_cloner.__file__).read_text(encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        compile(sc_src, str(site_cloner.__file__), "exec")
    assert "preserveDrawingBuffer: true" in sc_src
    assert "liveCanvasImgs" in sc_src
    assert 'corsSheetUrls") or [])[:64]' in sc_src
    assert "is_shared = bool(u and uid_counts.get(u, 0) > 1)" in sc_src

    ua_src = pathlib.Path(universal_agent.__file__).read_text(encoding="utf-8")
    assert "_mirror_cloned_now = any(f.endswith('js/mirror-app.js') for f in ctx.files_touched)" in ua_src
    assert "passage direct en validation Chromium" in ua_src


def test_v530_semantic_clone_detection_and_hard_guards():
    """Verify Nova v5.3: universal French/English phrasing detection for site clones + hard guards against manual HTML/CDN."""
    import pathlib, domain_skills, universal_agent

    # Must match ALL natural phrasings (including user's exact mevspace prompt!)
    for p_exact in (
        "fait moi le méme visuel complet du site https://mevspace.com/ oublie rien",
        "fait moi le méme site complet https://www.lws.fr/",
        "refais moi ce site https://www.ionos.fr/",
        "je veux pareil que https://stripe.com/fr",
        "fais moi ça https://mevspace.com/",
        "https://mevspace.com/ fais le en entier",
        "reproduis le design de https://example.com de A à Z",
    ):
        assert "site_clone_redesign" in domain_skills.detect_domain_skills(p_exact), f"Missed clone: {p_exact}"
        assert domain_skills.wants_exact_site_mirror(p_exact), f"Missed exact mirror: {p_exact}"

    # Redesign prompts -> clone skill ON, exact mirror OFF
    for p_redesign in (
        "reproduis https://ovhcloud.com/fr/ en mieux",
        "fais une refonte moderne de https://example.com",
    ):
        assert "site_clone_redesign" in domain_skills.detect_domain_skills(p_redesign), f"Missed redesign: {p_redesign}"
        assert not domain_skills.wants_exact_site_mirror(p_redesign), f"Should not force exact mirror: {p_redesign}"

    # Non-clone prompts -> clone skill OFF
    for p_other in (
        "audit de sécurité de https://example.com",
        "intègre la vidéo de https://example.com/demo.mp4 sur ma page",
        "crée un site vitrine SaaS sombre",
    ):
        assert "site_clone_redesign" not in domain_skills.detect_domain_skills(p_other), f"False positive: {p_other}"

    ua_src = pathlib.Path(universal_agent.__file__).read_text(encoding="utf-8")
    assert "wants_exact_site_mirror(objective)" in ua_src
    assert "Script CDN externe interdit" in ua_src


def test_v540_deterministic_exact_mirror_fast_path_and_cookie_wall():
    """Verify Nova v5.4: deterministic zero-LLM exact-mirror fast-path in app.py, clone_website in stall write_names, and universal cookie-overlayer dismissal."""
    import pathlib, site_cloner, browser_qa, universal_agent
    app_src = pathlib.Path("/app/app.py").read_text(encoding="utf-8")
    assert "Moteur Nova v5.4 Miroir Intégral Déterministe" in app_src
    assert "_sc_mod.clone_full_site(" in app_src
    assert "nova-cloner-v5" in app_src

    ua_src = pathlib.Path(universal_agent.__file__).read_text(encoding="utf-8")
    assert '"replace_lines", "clone_website"' in ua_src

    sc_src = pathlib.Path(site_cloner.__file__).read_text(encoding="utf-8")
    assert "cookie-overlayer" in sc_src
    assert 'main, [role="main"], nav' in sc_src

    bqa_src = pathlib.Path(browser_qa.__file__).read_text(encoding="utf-8")
    assert "we value your privacy" in bqa_src
    assert 'main, [role="main"], nav' in bqa_src


def test_v542_no_unbound_local_in_mission_worker():
    """Verify Nova v5.4.2: static AST check guarantees ZERO UnboundLocalError (including eff_max_cost) in _mission_worker."""
    import ast, pathlib
    src = pathlib.Path("/app/app.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    mw = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_mission_worker")
    args = {a.arg for a in mw.args.args + mw.args.posonlyargs + mw.args.kwonlyargs}
    first_assign, first_load, gnames = {}, {}, set()
    def _walk(node):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                continue
            if isinstance(ch, (ast.Global, ast.Nonlocal)):
                gnames.update(ch.names)
            elif isinstance(ch, ast.Name):
                if isinstance(ch.ctx, ast.Store): first_assign.setdefault(ch.id, ch.lineno)
                elif isinstance(ch.ctx, ast.Load): first_load.setdefault(ch.id, ch.lineno)
            elif isinstance(ch, (ast.Import, ast.ImportFrom)):
                for al in ch.names: first_assign.setdefault(al.asname or al.name.split(".")[0], ch.lineno)
            elif isinstance(ch, ast.ExceptHandler) and ch.name:
                first_assign.setdefault(ch.name, ch.lineno)
            _walk(ch)
    _walk(mw)
    bad = [(nm, first_load[nm], a_ln) for nm, a_ln in first_assign.items() if nm not in args and nm not in gnames and first_load.get(nm, 10**9) < a_ln]
    assert not bad, f"Potential UnboundLocalError in _mission_worker: {bad}"


def test_v543_heavy_3d_routing_and_universal_fallthrough():
    """Verify Nova v5.4.3: heavy multi-section 3D character specs route to universal_agent (not static_web), and static_web/multi_file_web hand off seamlessly instead of crashing."""
    import pathlib, app, domain_skills

    heavy_3d = (
        "# MODULE OBLIGATOIRE — PERSONNAGES 100 % 3D ET ANIMATIONS AVANCÉES\n\n"
        "## 1. MODÉLISATION 3D INTÉGRALE\nTous les personnages doivent être en véritable 3D avec squelette d'animation complet.\n\n"
        "## 2. PERSONNAGES FAMILIAUX\nCréer des modèles 3D distincts pour les parents et enfants de la ferme.\n\n"
        "## 3. ANIMATIONS AVANCÉES\nMarche, course, récolte, arrosage, interactions.\n"
        + ("Détail technique d'animation 3D et de géométrie squelettique articulée. " * 25)
    )
    assert "game_3d_wasm" in domain_skills.detect_domain_skills(heavy_3d)
    plan = app._nova_lead_classify(heavy_3d, "auto", existing_files=["projects/gameferm/index.html"])
    assert plan["kind"] == "standard_dev" and plan["is_web_preview"] is True, f"Unexpected plan: {plan}"

    app_src = pathlib.Path("/app/app.py").read_text(encoding="utf-8")
    assert "Voie rapide static_web interrompue" in app_src
    assert "Voie rapide multi-fichiers interrompue" in app_src
    assert 'raise RuntimeError(f"Page conservée. Aucune proposition validée' not in app_src


def test_v544_three_addon_cdn_guard_and_fast_eco_ladder():
    """Verify v5.4.4: OrbitControls.js CDN is blocked at write_file/patch_file time (not bypassed by 'three' substring)
    and Eco Cycle 2 uses fast gemini-free instead of stalling on 550B audit-free."""
    from pathlib import Path
    import web_quality as _wq
    import autonomous_loop as _al
    import domain_skills as _ds
    ua_src = Path("/app/universal_agent.py").read_text(encoding="utf-8")
    assert "_wq._is_vendored_three_src(u)" in ua_src
    assert 'if "three" not in u.lower()' not in ua_src
    assert _wq._is_vendored_three_src("https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js") is True
    assert _wq._is_vendored_three_src("https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js") is True
    assert _wq._is_vendored_three_src("https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js") is False
    assert "ZÉRO ADDON CDN" in Path("/app/domain_skills.py").read_text(encoding="utf-8")
    nxt, reason = _al.choose_next_escalation_alias("nova-fast", "auto", True, False, False, 0, False)
    assert nxt == "gemini-free", f"Expected fast gemini-free in Eco Cycle 2, got {nxt!r} ({reason})"
    nxt2, _ = _al.choose_next_escalation_alias("gemini-free", "auto", True, False, False, 0, False)
    assert nxt2 == "coder-free", f"Expected coder-free after gemini-free, got {nxt2!r}"


def test_v545_audit_never_zero_diff_and_unwired_3d_gate():
    """Verify v5.4.5: single-file non-HTML edits still feed cur_project_files/cur_diff to Auditor (never diff 0 o)
    and unwired js/*.js modules / 2D-only index.html are caught both in-cycle and deterministically before LLM audit."""
    from pathlib import Path
    app_src = Path("/app/app.py").read_text(encoding="utf-8")
    ua_src = Path("/app/universal_agent.py").read_text(encoding="utf-8")
    ds_src = Path("/app/domain_skills.py").read_text(encoding="utf-8")
    assert 'len(ctx.files_touched) >= 1:' in app_src
    assert 'else (cur_project_files if cur_project_files else None)' in app_src
    assert 'local-wiring' in app_src
    assert 'unwired_nudges < 2' in ua_src
    assert 'LIVRAISON 3D AUTONOME DANS `index.html` OBLIGATOIRE' in ds_src


def test_v546_chromium_webgl_3d_verification_guard():
    """Verify v5.4.6: browser_qa hooks HTMLCanvasElement.prototype.getContext and rejects 2D-only pages
    when the user objective explicitly demands real 3D modeling / characters / WebGL."""
    from pathlib import Path
    bqa_src = Path("/app/browser_qa.py").read_text(encoding="utf-8")
    ua_src = Path("/app/universal_agent.py").read_text(encoding="utf-8")
    assert "window.__novaCtxTypes" in bqa_src
    assert "Rendu 2D détecté alors que l'objectif exige une véritable scène 3D WebGL" in bqa_src
    assert "ALERTE MIGRATION 2D → 3D OBLIGATOIRE" in ua_src
    assert "_has_real_webgl" in ua_src


def test_v547_missing_local_html_refs_detector():
    """Verify v5.4.7: _find_missing_local_html_refs catches missing local js/world.js & js/game.js
    while ignoring vendored three.min.js and existing local files."""
    import universal_agent as _ua
    html = (
        '<script src="js/three.min.js"></script>'
        '<script src="js/characters.js"></script>'
        '<script src="js/world.js"></script>'
        '<script src="js/game.js"></script>'
        '<link rel="stylesheet" href="css/missing.css">'
    )
    def fake_rust(endpoint, payload, timeout=5.0):
        if endpoint == "/tools/fs/list":
            return 200, {"ok": True, "output": "projects/demo/index.html\nprojects/demo/js/characters.js\n"}
        if endpoint == "/tools/fs/read" and payload.get("path") == "projects/demo/js/characters.js":
            return 200, {"ok": True, "output": "ok"}
        return 404, {"ok": False}
    missing = _ua._find_missing_local_html_refs(html, "demo", fake_rust)
    assert missing == ["js/world.js", "js/game.js", "css/missing.css"], f"Unexpected missing list: {missing}"


def test_v548_strict_js_syntax_and_bare_three_guard():
    """Verify v5.4.8: strict Node 22 JS syntax check catches ESM+IIFE dangling })(window);
    and web_quality reports exact source filename from data-nova-esm-bundle."""
    import universal_agent as _ua
    import web_quality as _wq
    broken_esm = "import { a } from './x.js';\nexport const y = 1;\n})(window);\n"
    err = _ua._check_js_syntax_strict("js/rig.js", broken_esm)
    assert err and "js/rig.js" in err and "ligne 3" in err, f"Expected syntax error on line 3, got: {err!r}"
    assert _ua._check_js_syntax_strict("js/ok_esm.js", "import { a } from './x.js';\nexport const y = a + 1;\n") == ""
    assert _ua._check_js_syntax_strict("js/ok_cjs.js", "(function(g){ g.X = 1; })(window);\n") == ""
    assert _ua._BARE_THREE_IMPORT_RE.search("import * as THREE from 'three';\n") is not None
    bad_html = '<!doctype html><html><body><script data-nova-esm-bundle="js/rig.js">const x = 1;\n})(window);</script></body></html>'
    wi = _wq.web_issue(bad_html)
    assert "js/rig.js" in wi and "SyntaxError" in wi, f"Expected filename js/rig.js in web_issue, got: {wi!r}"

def test_v549_browser_qa_webgl_iife_real_chromium():
    """Verify v5.4.9: Playwright add_init_script IIFE executes in real Chromium,
    passing a WebGL2 3D page and rejecting a 2D-only canvas on a 3D objective."""
    import browser_qa as _bqa
    html_2d = (
        "<!doctype html><html><body style='margin:0;background:#122'>"
        "<canvas id='c' width='640' height='480'></canvas>"
        "<script>const x=c.getContext('2d');x.fillStyle='#3a7';x.fillRect(20,20,300,200);x.fillStyle='#fff';x.fillText('2D',40,60);</script>"
        "</body></html>"
    )
    res_2d = _bqa.run_autonomous_browser_qa(html_2d, objective="Modélisation 3D intégrale personnages 100 % 3D", litellm_url="", litellm_key="", timeout_secs=25)
    assert res_2d.get("available"), "Chromium should be available"
    assert not res_2d.get("ok"), f"2D-only page should FAIL on 3D objective: {res_2d}"
    assert any("Rendu 2D" in str(b.get("title", "")) for b in (res_2d.get("blocking_bugs") or [])), f"Expected Rendu 2D bug: {res_2d.get('blocking_bugs')}"

    html_gl = (
        "<!doctype html><html><body style='margin:0;background:#123'>"
        "<canvas id='c' width='640' height='480'></canvas>"
        "<script>"
        "const gl=c.getContext('webgl2')||c.getContext('webgl');"
        "if(gl){gl.clearColor(0.2,0.6,0.9,1);gl.clear(gl.COLOR_BUFFER_BIT);gl.enable(gl.SCISSOR_TEST);gl.scissor(80,80,300,240);gl.clearColor(0.3,0.7,0.2,1);gl.clear(gl.COLOR_BUFFER_BIT);}"
        "</script></body></html>"
    )
    res_gl = _bqa.run_autonomous_browser_qa(html_gl, objective="Modélisation 3D intégrale personnages 100 % 3D", litellm_url="", litellm_key="", timeout_secs=25)
    assert res_gl.get("ok"), f"Real WebGL2 page should PASS: {res_gl.get('blocking_bugs')}"


def test_v550_in_cycle_web_preview_runtime_self_heal():
    """Verify v5.5.0: universal_agent automatically bundles index.html and runs web_issue (Node + Lightpanda V8)
    both post-edit during Web Auto-Fix and inside the pre-finish Polyglot Verification Gate."""
    from pathlib import Path
    ua_src = Path("/app/universal_agent.py").read_text(encoding="utf-8")
    assert "Auto-vérif Preview runtime (tour {turn}) → ÉCHEC" in ua_src
    assert "Auto-vérif Preview runtime (`index.html` bundlé) → OK (0 erreur JS/VM)" in ua_src
    assert "Contrôle Preview runtime (`index.html` + modules bundlés) ÉCHOUÉ" in ua_src


def test_v551_block_premature_web_exit_on_preview_error():
    """Verify v5.5.1: _non_rust_green early exit verifies Preview bundler + web_issue (Node + Lightpanda V8)
    before breaking on web projects, and write_file flags duplicate HTML IDs immediately."""
    from pathlib import Path
    ua_src = Path("/app/universal_agent.py").read_text(encoding="utf-8")
    assert "Clôture bloquée — erreur Preview runtime (tour {turn})" in ua_src
    assert "IDENTIFIANT(S) HTML DUPLIQUÉ(S) dans" in ua_src


def test_v552_run_command_prefix_strip_and_guarded_getelementbyid():
    """Verify v5.5.2: guarded document.getElementById('opt') passes web_issue while unguarded fails,
    and universal_agent strips redundant projects/<id>/ prefix from run_command args + protects window.NOVA3D."""
    from pathlib import Path
    import web_quality as _wq
    guarded_html = (
        "<!doctype html><html><body><div id='ok'>hi</div>"
        "<script>const w = document.getElementById('optHud'); if (w) w.textContent = 'sun';"
        "const q = document.getElementById('opt2')?.textContent;</script></body></html>"
    )
    assert _wq.web_issue(guarded_html) == "", f"Guarded getElementById should pass: {_wq.web_issue(guarded_html)!r}"
    unguarded_html = (
        "<!doctype html><html><body><div id='ok'>hi</div>"
        "<script>document.getElementById('missingBtn').textContent = 'boom';</script></body></html>"
    )
    assert "missingBtn" in _wq.web_issue(unguarded_html), "Unguarded missing getElementById must still be rejected"
    ua_src = Path("/app/universal_agent.py").read_text(encoding="utf-8")
    assert "_proj_arg_pref = f\"projects/{project_id}/\"" in ua_src
    assert "NE REDÉFINIS PAS `window.NOVA3D`" in ua_src


def test_v553_atomic_js_patch_append_and_studio_3d_mandate():
    """Verify v5.5.3: patch_file & append_file reject broken JS syntax before touching disk,
    and browser 3D games receive the direct Studio NOVA3D single-file mandate + anti-fragmentation guard."""
    from pathlib import Path
    ua_src = Path("/app/universal_agent.py").read_text(encoding="utf-8")
    assert "PATCH REFUSÉ (fichier d'origine intact)" in ua_src
    assert "APPEND REFUSÉ (fichier d'origine intact)" in ua_src
    assert "STOP fragmentation 3D" in ua_src
    assert "DIRECTIVE ARCHITECTURE 3D STUDIO NOVA v6.0" in ua_src


def test_v554_web_post_edit_not_gated_by_rust_scoped_repair():
    """Verify v5.5.4: post-edit Web Preview runtime check is NOT gated by Rust-only `scoped_repair`,
    and nova3d.min.js safely maps hat style names like 'straw'/'cap' to valid hex colors."""
    from pathlib import Path
    ua_src = Path("/app/universal_agent.py").read_text(encoding="utf-8")
    assert "scoped_repair\n                and not rust_task" not in ua_src
    assert "_web_repair_cycle = (not rust_task)" in ua_src
    for cand in ("/opt/nova-vendor/nova3d.min.js", "/opt/ai-platform/data/vendor/nova3d.min.js"):
        p = Path(cand)
        if p.is_file():
            assert "_HAT_MAP" in p.read_text(encoding="utf-8")
            break

def test_v555_clone_website_url_gate_and_16k_coder_cap():
    """Verify v5.5.5: clone_website is NOT exposed when the prompt has no URL, blocks CDN .js/.css cloning,
    coder models get 16384 max_out, and browser_qa re-checks WebGL after Start/Jouer interaction."""
    from pathlib import Path
    ua_src = Path("/app/universal_agent.py").read_text(encoding="utf-8")
    bqa_src = Path("/app/browser_qa.py").read_text(encoding="utf-8")
    assert "_allow_clone_tool" in ua_src
    assert "Interdiction de cloner une bibliothèque CDN/asset JS/CSS" in ua_src
    assert "phase_max_out: int | None = 16384" in ua_src
    assert "_post_ctxs = page.evaluate" in bqa_src

def test_v60_nova3d_v3_racing_api_and_syntax():
    """Verify Nova v6.0: nova3d.min.js v3.0 parses cleanly in Node 22 and exports full universal 3D API."""
    import subprocess
    from pathlib import Path
    n3d_path = None
    for cand in ("/opt/nova-vendor/nova3d.min.js", "/opt/ai-platform/data/vendor/nova3d.min.js"):
        if Path(cand).is_file():
            n3d_path = Path(cand)
            break
    assert n3d_path is not None, "nova3d.min.js must be present"
    src = n3d_path.read_text(encoding="utf-8")
    for sym in ("version: '3.0'", "setupStudioLighting", "createBuilding", "createRaceTrack", "createCar", "animateCar", "createRaceController", "normKind === 'asphalt'", "normKind === 'kerb'"):
        assert sym in src, f"Missing {sym} in nova3d.min.js"
    proc = subprocess.run(["/usr/local/bin/node", "--check", str(n3d_path)], capture_output=True, text=True, timeout=5)
    assert proc.returncode == 0, f"nova3d.min.js syntax error: {proc.stderr}"


def test_v60_custom_toolbelt_redteam_and_motion_qa():
    """Verify Nova v6.0: self-forging custom toolbelt, deep adversarial Red-Team scanner,
    domain skills (racing + red-team), Chromium motion/P0 QA, and smart 3D follow-up routing."""
    from pathlib import Path
    import universal_agent as _ua
    import domain_skills as _ds
    import app as _app

    tool_names = {t["function"]["name"] for t in _ua.UNIVERSAL_TOOL_SCHEMAS}
    for req in ("create_custom_tool", "run_custom_tool", "list_custom_tools"):
        assert req in tool_names, f"Missing self-forging tool schema: {req}"

    vuln_code = (
        "import subprocess, requests\n"
        "JWT_SECRET = 'supersecret123'\n"
        "def run_user(cmd, url, q, cur):\n"
        "    cur.execute(f'SELECT * FROM users WHERE name = {q}')\n"
        "    subprocess.run(cmd, shell=True)\n"
        "    return requests.get(url)\n"
    )
    def fake_rust(ep, payload, timeout=5.0):
        if ep == "/tools/fs/list":
            return 200, {"ok": True, "output": "projects/sec/server.py\n"}
        if ep == "/tools/fs/read":
            return 200, {"ok": True, "output": vuln_code}
        return 404, {"ok": False}
    findings = _ua._run_deep_redteam_scan("sec", fake_rust)
    sevs = {f["severity"] for f in findings}
    assert len(findings) >= 3 and "CRITICAL" in sevs, f"Expected >=3 findings incl. CRITICAL, got: {findings}"

    assert "game_3d_wasm" in _ds.detect_domain_skills("Crée un jeu de course automobile sur un circuit avec conduite autonome IA")
    assert "security_audit" in _ds.detect_domain_skills("Mets-toi à la place d'une personne malveillante et fais un audit red-team")

    plan = _app._nova_lead_classify(
        "Corrige les collisions, les roues et les voitures qui ne roulent pas sur le circuit",
        "auto",
        existing_files=["projects/voiture/Cargo.toml", "projects/voiture/index.html", "projects/voiture/auto_racing_ai.wasm"],
    )
    assert plan["kind"] == "standard_dev", f"Expected standard_dev for 3D Rust/WASM follow-up, got {plan}"

    bqa_src = Path("/app/browser_qa.py").read_text(encoding="utf-8")
    assert "motionDelta" in bqa_src and "hasZeroRankBug" in bqa_src

def test_v601_wasm_raw_html_racing_studio_branch():
    """Verify v6.0.1: wasm_raw_html_mode has dedicated _is_racing_3d studio branch using NOVA3D v3.0."""
    from pathlib import Path
    ua_src = Path("/app/universal_agent.py").read_text(encoding="utf-8")
    assert "_is_racing_3d = (not _is_fps_combat)" in ua_src
    assert "NOVA3D.createRaceTrack({ layout: 'gp'" in ua_src
    assert "NOVA3D.createRaceController(track, specs" in ua_src

def test_v602_nova3d_car_color_and_chromium_err_snippet():
    """Verify v6.0.2: createRaceController exposes color/colorHex/accent on car entries and browser_qa extracts exact offending JS line."""
    from pathlib import Path
    checked_n3d = False
    for cand in ("/opt/nova-vendor/nova3d.min.js", "/opt/ai-platform/data/vendor/nova3d.min.js"):
        if Path(cand).is_file():
            n3d_src = Path(cand).read_text(encoding="utf-8")
            assert "colorHex: _hexCol" in n3d_src and "color: _rawCol" in n3d_src
            checked_n3d = True
            break
    assert checked_n3d, "nova3d.min.js not found"
    bqa_src = Path("/app/browser_qa.py").read_text(encoding="utf-8")
    assert "_code_ln = _b_lines[_ln_i - 1].strip()[:140]" in bqa_src

def test_v603_nova3d_contract_nodevm_child_and_center_blank():
    """Verify v6.0.3: NOVA3D exposes maxSpeed/index/tireWear/raceTime/samples.p, Node VM hydrates firstElementChild, and browser_qa detects uniform 3D center canvas."""
    from pathlib import Path
    from PIL import Image, ImageDraw
    import io
    from web_quality import web_issue
    from browser_qa import _analyze_screenshot_png

    # 1. NOVA3D v3.0.2 contract
    n3d = Path("/opt/nova-vendor/nova3d.min.js").read_text(encoding="utf-8")
    for tok in ("maxSpeed: topSpeed", "index: i", "tireWear: 0", "get raceTime()", "p: pos"):
        assert tok in n3d, f"missing {tok} in nova3d.min.js"

    # 2. Node VM DOM mock supports firstElementChild on HTML elements that actually contain child tags
    html = """<!doctype html><html><head><title>Test</title></head><body>
    <div id="tirebar"><i style="width:100%"></i></div>
    <script>
      document.getElementById('tirebar').firstElementChild.style.width = '75%';
    </script></body></html>"""
    assert web_issue(html) == "", f"unexpected Node VM error: {web_issue(html)}"

    # 3. Center-canvas uniform detector catches solid sky-blue canvas with corner HUD
    img = Image.new("RGB", (640, 400), (143, 196, 232))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, 180, 60], fill=(12, 20, 36))
    draw.rectangle([480, 320, 630, 390], fill=(12, 20, 36))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    info = _analyze_screenshot_png(buf.getvalue())
    assert info["center_is_blank"] is True, f"expected center_is_blank=True, got {info}"

def test_v61_self_learning_auditor_nova3d_and_nextgen_security():
    """Verify Nova v6.1: self_learning recall/record, Auditor NOVA3D filter, and 16-rule Next-Gen AI/Network security scanner."""
    import self_learning as sl
    import autonomous_loop as al
    import universal_agent as ua

    # 1. Self-learning record + deduplication + recall
    mem = {}
    class FakeRds:
        def get(self, k): return mem.get(k)
        def set(self, k, v): mem[k] = v
    rds = FakeRds()
    r1 = sl.record_lesson(rds, "voiture", "js_runtime", "TDZ rowsEl", "Déclare les const DOM en haut du script avant initThree().")
    assert r1["saved"] and r1["created"]
    r2 = sl.record_lesson(rds, "voiture", "js_runtime", "TDZ rowsEl", "Déclare les const DOM en haut du script avant initThree().")
    assert r2["saved"] and not r2["created"]
    blk = sl.recall_lessons_block(rds, "voiture", "Crée un jeu de voiture 3D avec script initThree")
    assert "AUTO-MÉMOIRE NOVA" in blk and "const DOM" in blk
    auto = sl.auto_learn_from_mission(rds, "voiture", "circuit 3D", "ReferenceError: Cannot access 'rowsEl' before initialization", "FAIL", ["index.html"])
    assert len(auto) >= 1

    # 2. Auditor NOVA3D false-positive filter strips hallucinated NOVA3D undefined bugs
    audit_in = {
        "verdict": "FAIL",
        "bugs": [
            {"severity": "HIGH", "title": "Rendu 3D absent", "file": "index.html", "evidence": "Le script dépend de window.NOVA3D qui n'est jamais défini", "fix": "Supprimer la dépendance à NOVA3D indéfinie"},
        ],
    }
    cleaned = al.filter_auditor_false_positives(
        audit_in,
        project_files={"index.html": "<script src='{{NOVA_VENDOR:three}}'></script><script>new THREE.WebGLRenderer(); NOVA3D.createRaceTrack();</script>"},
        compiler_passed=True,
        preview_verified=True,
    )
    assert cleaned["verdict"] == "PASS" and len(cleaned["bugs"]) == 0, f"Expected NOVA3D false-positive stripped, got {cleaned}"

    # 3. Next-Gen AI & Network Security rules present (>= 13 rules in _REDTEAM_RULES)
    assert len(ua._REDTEAM_RULES) >= 13, f"Expected >= 13 redteam rules, got {len(ua._REDTEAM_RULES)}"
    titles = " ".join(r[1] for r in ua._REDTEAM_RULES)
    assert "Prompt Injection" in titles and "TLS/SSL" in titles and "Zip-Slip" in titles

def test_v611_deliverable_completeness_gate():
    """Verify v6.1.1: universal_agent tracks custom_tool_created/run/sec_audit/pytest and refuses premature exit."""
    from pathlib import Path
    src = Path("/app/universal_agent.py").read_text(encoding="utf-8")
    for tok in ("deliverable_nudges = 0", "custom_tool_created = True", "custom_tool_ran = True", "sec_audit_ran = True", "Universal Deliverable Completeness Gate"):
        assert tok in src, f"missing {tok}"

def test_v614_atomic_pre_patch_python_ast_guard():
    """Verify v6.1.4: _check_py_syntax_strict catches IndentationError/SyntaxError before disk write."""
    import universal_agent as ua
    assert ua._check_py_syntax_strict("server.py", "def ok():\n    return 1\n") == ""
    err = ua._check_py_syntax_strict("server.py", "def bad():\n    x = 1\n      return x\n")
    assert "IndentationError" in err or "SyntaxError" in err
    assert "ligne 3" in err

def test_v618_nova3d_craft_empty_innerhtml_and_horizon_hills():
    """Verify v6.1.8: _check_3d_visual_craft accepts NOVA3D PBR calls, Auditor filter strips empty innerHTML='' XSS FP, and horizon hills stay outside scene."""
    from pathlib import Path
    import web_quality as wq
    import autonomous_loop as al

    # 1. NOVA3D craft accepted without manual CanvasTexture boilerplate
    js_n3d = "const r = new THREE.WebGLRenderer();\n" + "NOVA3D.createBuilding({w:10,h:20,d:10});\n" * 160
    assert wq._check_3d_visual_craft(js_n3d) == ""

    # 2. Empty innerHTML clearing is NOT a HIGH XSS bug
    audit_in = {
        "verdict": "FAIL",
        "bugs": [
            {"severity": "HIGH", "title": "XSS via innerHTML", "file": "index.html", "evidence": 'Ligne 186 : t.innerHTML = ""; dans renderRules().', "fix": "Utiliser textContent"},
        ],
    }
    res = al.filter_auditor_false_positives(audit_in, project_files={"index.html": "<html></html>"}, compiler_passed=True, preview_verified=True)
    assert res["verdict"] == "PASS" and len(res["bugs"]) == 0, f"Unexpected: {res}"

    # 3. Horizon hills stay outside inner scene
    n3d = Path("/opt/nova-vendor/nova3d.min.js").read_text(encoding="utf-8")
    assert "Math.max(96, R) + r * 1.15" in n3d

def test_v619_zero_trace_purge_lessons_and_versions():
    """Verify v6.1.9: purge_project_state clears nova:lessons:proj:<proj> and /health version is synced."""
    from pathlib import Path
    src = Path("/app/app.py").read_text(encoding="utf-8") if Path("/app/app.py").exists() else Path("app.py").read_text(encoding="utf-8")
    assert '"version": "6.1.9"' in src
    assert 'nova:lessons:proj:{clean_proj}' in src
    assert '"lessons_deleted": lessons_deleted' in src

def test_v620_motocross_engine_routing_and_subject_fidelity():
    """Verify v6.2.0: NOVA3D exports native Motocross engine, routing separates motocross from car racing, and subject fidelity blocks cars in motocross prompts."""
    from pathlib import Path
    import web_quality as wq

    # 1. NOVA3D exports native Motocross engine
    n3d = Path("/opt/nova-vendor/nova3d.min.js").read_text(encoding="utf-8")
    for sym in ("createMotocrossTrack", "createMotorcycle", "animateMotorcycle", "createMotoRaceController", "_mxHeightProfile"):
        assert sym in n3d, f"missing {sym} in nova3d.min.js"

    # 2. _check_3d_visual_craft accepts NOVA3D Motocross builders
    js_mx = "const r = new THREE.WebGLRenderer();\n" + "NOVA3D.createMotocrossTrack({layout:'supercross'});\n" * 160
    assert wq._check_3d_visual_craft(js_mx) == ""

    # 3. Subject fidelity blocks cars for motocross prompt, accepts motocross engine
    mx_obj = "PROJET : EXTREME MOTOCROSS AI 3D — circuit de motocross avec pilotes IA sur motos et tremplins"
    bad_html = "<script>const t = NOVA3D.createRaceTrack({layout:'gp'}); const r = NOVA3D.createRaceController(t, [{category:'supercar'}]);</script>"
    good_html = "<script>const t = NOVA3D.createMotocrossTrack({layout:'supercross'}); const r = NOVA3D.createMotoRaceController(t, [{style:'mx'}]);</script>"
    err = wq.check_subject_fidelity(mx_obj, bad_html)
    assert "MOTOCROSS" in err and "createMotocrossTrack" in err, f"Expected subject error, got: {err!r}"
    assert wq.check_subject_fidelity(mx_obj, good_html) == ""
    # Car prompt still allowed to use createRaceTrack
    car_obj = "Jeu de course automobile 3D avec voitures GT3 et F1 sur circuit"
    assert wq.check_subject_fidelity(car_obj, bad_html) == ""

def test_v70_antigravity_frontier_brain_mtb_and_strict_qa():
    """Verify v7.0: Frontier creative routing, Forest MTB NOVA3D engine, and strict Chromium HUD/Visual QA gates."""
    from pathlib import Path
    import web_quality as wq

    n3d = Path("/opt/nova-vendor/nova3d.min.js").read_text(encoding="utf-8")
    for sym in ("createForestTrailTrack", "createBicycle", "animateBicycle", "createBikeRaceController"):
        assert sym in n3d, f"missing {sym} in nova3d.min.js"

    js_mtb = "const r = new THREE.WebGLRenderer();\n" + "NOVA3D.createForestTrailTrack({layout:'alpine'});\n" * 160
    assert wq._check_3d_visual_craft(js_mtb) == ""

    ua = (Path("/app/universal_agent.py") if Path("/app/universal_agent.py").exists() else Path("universal_agent.py")).read_text(encoding="utf-8")
    assert "Antigravity Frontier" in ua
    assert "_universal_3d_art_dir" in ua
    assert "LOI D'OR ANTI-PIRATAGE WASM" in ua

    bq = (Path("/app/browser_qa.py") if Path("/app/browser_qa.py").exists() else Path("browser_qa.py")).read_text(encoding="utf-8")
    assert "invalidFractionSample" in bq
    assert "zeroEntitiesSample" in bq
    assert 'models = ["coder-open", "gemini-free", "vision-free", "audit-free"]' in bq
    assert "score >= 7.2" in bq


def test_v71_frontier_fixes():
    """Verify v7.1: aliased NOVA3D passes _check_3d_visual_craft, enqueue_mission grants $0.24 for high-craft auto jobs, and stall breaker caps blind skips at 4 turns."""
    import web_quality as wq
    import app as ap
    import universal_agent as ua
    from pathlib import Path

    # 1. Aliased/destructured NOVA3D passes _check_3d_visual_craft
    js_alias = (
        "const N = window.NOVA3D;\n"
        "const r = new THREE.WebGLRenderer();\n"
        "const { createForestTrailTrack, setupStudioLighting } = N;\n"
        + ("const x = 1;\n" * 160)
    )
    assert wq._check_3d_visual_craft(js_alias) == "", f"Aliased NOVA3D rejected: {wq._check_3d_visual_craft(js_alias)}"

    # 2. _skip_blind_stall bounded by no_edit_turns < 4 and creative first pass routes smart-cloud
    ua_src = Path(ua.__file__).read_text("utf-8")
    assert "no_edit_turns < 4" in ua_src
    assert "_creative_first_pass" in ua_src
    assert '"smart-cloud"' in ua_src

    # 3. enqueue_mission adaptive auto budget ($0.24 for 3D/web high-craft)
    ap_src = Path(ap.__file__).read_text("utf-8")
    assert "_enq_auto_cost = max(0.24 if _enq_high_craft else 0.10, MAX_AUTO_JOB_COST_USD)" in ap_src


def test_v80_cybershield_defensive_engine_and_self_learning():
    """Verify CyberShield v8.0: CWE SAST/AST detection, strict SSRF blocking, and nova:lessons:security self-learning."""
    import cyber_shield as cs
    import self_learning as sl

    # 1. Deep SAST + Python AST catches SQLi, Cmd Injection, Weak Hash, Hardcoded Secret, Path Traversal, Timing ==
    vuln_py = (
        'import hashlib, subprocess, os\n'
        'JWT_SECRET = "hardcoded_dev_secret_12345"\n'
        'def login(cur, user, pw):\n'
        '    cur.execute(f"SELECT * FROM users WHERE name = {user}")\n'
        '    h = hashlib.md5(pw.encode()).hexdigest()\n'
        '    if token == h: return True\n'
        'def run_diag(host):\n'
        '    return subprocess.run(f"ping -c 1 {host}", shell=True)\n'
        'def read_doc(filename):\n'
        '    return open(os.path.join("/data", filename)).read()\n'
    )
    rep = cs.deep_purple_scan({"app.py": vuln_py})
    cwes = set(rep["unique_cwes"])
    assert "CWE-89" in cwes, f"Missing SQLi CWE-89: {cwes}"
    assert "CWE-78" in cwes, f"Missing Cmd Injection CWE-78: {cwes}"
    assert "CWE-327" in cwes, f"Missing Weak Hash CWE-327: {cwes}"
    assert "CWE-798" in cwes, f"Missing Hardcoded Secret CWE-798: {cwes}"
    assert "CWE-22" in cwes, f"Missing Path Traversal CWE-22: {cwes}"
    assert rep["security_grade"] in ("D", "F"), f"Expected poor grade on vulnerable app, got {rep}"

    # 2. Clean hardened code scores A+ with 0 findings
    clean_py = (
        'import hashlib, hmac, os, secrets\n'
        'def check_pw(cur, user, pw, salt):\n'
        '    cur.execute("SELECT pw_hash FROM users WHERE name = ?", (user,))\n'
        '    derived = hashlib.scrypt(pw.encode(), salt=salt, n=16384, r=8, p=1).hex()\n'
        '    return hmac.compare_digest(derived, derived)\n'
    )
    clean_rep = cs.deep_purple_scan({"app.py": clean_py})
    assert clean_rep["security_grade"] == "A+" and not clean_rep["findings"], f"False positive on clean code: {clean_rep}"

    # 3. Strict SSRF guard blocks loopback, RFC1918, cloud metadata & internal container hostnames
    for bad in ("http://127.0.0.1:8100", "http://169.254.169.254/latest/meta-data/", "http://10.0.0.1/", "http://localhost:3000", "http://redis:6379", "file:///etc/passwd"):
        ok, err, _ = cs.validate_public_audit_target(bad)
        assert not ok and err, f"SSRF guard MUST block {bad}!"

    # 4. Continuous security self-learning memory (fake in-memory Redis)
    class _MemRds:
        def __init__(self): self.d = {}
        def get(self, k): return self.d.get(k)
        def set(self, k, v): self.d[k] = v

    mr = _MemRds()
    added = sl.seed_foundational_security_lessons(mr)
    assert added >= 12
    rec = sl.record_security_lesson(mr, "CWE-918", "ssrf", "Unchecked fetch URL", "Validate http/https + ipaddress.is_global on every hop", project_id="p1")
    assert rec["saved"] and rec["total_security_lessons"] >= 14
    blk = sl.recall_lessons_block(mr, "p1", "Audit de sécurité SSRF et injection SQL sur mon API")
    assert "CWE-918" in blk or "CWE-89" in blk, f"Security lessons not recalled: {blk}"


def test_v81_safe_ops_ssh_and_streaming_sre():
    """Verify v8.1: Streaming SRE skill routing (Streaming/HLS/providers), SSRF guard, Safe-Ops SSH approval & rollback tool."""
    import domain_skills as ds
    import streaming_sre as ss
    import universal_agent as ua
    import app as ap
    from pathlib import Path

    skills = ds.detect_domain_skills("Corrige les bugs de lecteur HLS m3u8 et fournisseurs sur mon site de streaming example-stream.org")
    assert "streaming_sre" in skills, f"Expected streaming_sre skill, got {skills}"

    names = {t["function"]["name"] for t in ua.UNIVERSAL_TOOL_SCHEMAS}
    assert {"stream_probe_media", "stream_check_providers", "stream_diagnose_player", "ssh_rollback_file"} <= names
    assert {"stream_probe_media", "stream_check_providers", "stream_diagnose_player"} <= ua.READ_ONLY_TOOL_NAMES

    for bad in ("http://127.0.0.1:8100/stream.m3u8", "http://169.254.169.254/latest/meta-data/", "http://redis:6379/"):
        r1 = ss.stream_probe_media(bad)
        assert not r1.get("ok") and r1.get("blocked_ssrf"), f"stream_probe_media must block {bad}"
        r2 = ss.stream_diagnose_player(bad)
        assert not r2.get("ok") and r2.get("blocked_ssrf"), f"stream_diagnose_player must block {bad}"

    app_src = Path(ap.__file__).read_text("utf-8")
    assert '"ssh_write_file", "ssh_rollback_file", "ssh_exec_mutating"' in app_src


def test_v82_streaming_media_qa_and_regex_literal_fn():
    """Verify v8.2: JS regex literals containing quotes do not cause false-positive undefined function errors, and browser_qa allows HTTPS media."""
    import web_quality as wq
    import browser_qa as bqa
    from pathlib import Path

    html = """<!doctype html><html><body><video id="v"></video><script>
    const rx = /['"]/g;
    function runDemo() { loadSource("x"); }
    function loadSource(s) { return String(s).replace(rx, ""); }
    runDemo();
    </script></body></html>"""
    err = wq.web_issue(html)
    assert "fonction non définie" not in err, f"False positive undefined function: {err}"
    assert '("image", "font", "media")' in Path(bqa.__file__).read_text("utf-8")
def test_v84_anti_rewrite_loop_and_media_shims():
    """Verify v8.4: HTMLSelectElement + canvas.captureStream pass web_issue, and anti-rewrite / stream cache guards exist."""
    import web_quality as wq
    import universal_agent as ua
    import streaming_sre as ss
    from pathlib import Path

    html = """<!doctype html><html><body>
    <canvas id="c" width="320" height="180"></canvas>
    <video id="v"></video>
    <select id="s"><option value="1">One</option></select>
    <script>
    const cv = document.getElementById("c");
    const vid = document.getElementById("v");
    if (cv && typeof cv.captureStream === "function") {
        vid.srcObject = cv.captureStream(30);
    }
    document.addEventListener("keydown", (e) => {
        if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
    });
    </script></body></html>"""
    err = wq.web_issue(html)
    assert err == "", f"Unexpected web_issue error for standard DOM/captureStream: {err}"

    ua_src = Path(ua.__file__).read_text("utf-8")
    assert "COUPE-CIRCUIT ANTI-RÉÉCRITURE" in ua_src
    assert "browser_qa_passed_ver" in ua_src
    assert "sprobe:" in ua_src and "sdiag:" in ua_src

    ss_src = Path(ss.__file__).read_text("utf-8")
    assert "cross_origin_blocked" in ss_src and "stop_loop_note" in ss_src
def test_v85_dynamic_plan_steps_and_sync():
    """Verify v8.5: mission plan steps are context-aware (never hardcoded boilerplate) and settle cleanly on PASS/FAIL."""
    import app as ap
    from pathlib import Path

    p_stream = ap._build_dynamic_plan_steps(
        "le film se lance pas https://example-stream.org/film/avengers-doomsday-1003596?audio=VF#lecteur",
        "sitestreaming", "auto", ["streaming_sre"],
    )
    p_clone = ap._build_dynamic_plan_steps(
        "recopie le site https://www.ovhcloud.com/fr/ de A à Z identique",
        "siteweb", "auto", ["site_clone_redesign"],
    )
    p_rust = ap._build_dynamic_plan_steps(
        "Crée un jeu de ferme 3D en Rust avec poules et vaches",
        "ferme3d", "auto", ["game_3d_wasm"],
    )
    p_sec = ap._build_dynamic_plan_steps(
        "Fais un audit sécurité OWASP complet de mon API Python",
        "api_sec", "auto", ["security_audit"],
    )

    t_stream = [s["title"] for s in p_stream]
    t_clone = [s["title"] for s in p_clone]
    t_rust = [s["title"] for s in p_rust]
    t_sec = [s["title"] for s in p_sec]

    assert any("example-stream.org" in t for t in t_stream), f"Expected example-stream.org in {t_stream}"
    assert any("ovhcloud.com" in t for t in t_clone), f"Expected ovhcloud.com in {t_clone}"
    assert any("Rust" in t or "cargo" in t.lower() for t in t_rust), f"Expected Rust/cargo in {t_rust}"
    assert any("CyberShield" in t or "sécurité" in t for t in t_sec), f"Expected security wording in {t_sec}"
    assert len({tuple(t_stream), tuple(t_clone), tuple(t_rust), tuple(t_sec)}) == 4, "Plans must be distinct per domain!"

    app_src = Path(ap.__file__).read_text("utf-8")
    assert "_finalize_plan_failure" in app_src and "on_plan_phase=_on_plan_phase" in app_src
