import asyncio
import json
import unittest
from unittest.mock import patch, MagicMock
from contextlib import asynccontextmanager
import app
import nova_support as ns
import universal_agent as ua


class NovaLocal(unittest.TestCase):
    def test_log_minimization(self):
        diag = ns.log_report('/journaux\nsshd Failed password for admin123 from 192.0.2.1\n[UFW BLOCK] SRC=192.0.2.1\n"GET / HTTP/1.1" 403\nstatus=429\nstatus=502\nconnection refused')
        self.assertIn("6 lignes classées",diag)
        self.assertNotIn("192.0",diag)
        self.assertNotIn("admin123",diag)

    def test_log_limits(self):
        self.assertIn("tronqué",ns.log_report("/journaux\n"+"irrelevant\n"*1010))
        self.assertIn("Aucun motif",ns.log_report("/journaux\nGET / HTTP/1.1 200"))

    def test_private_context(self):
        for value in ["Cookie: id=private123","Authorization: Bearer private123","token=private123",
                      'https://example.test?api_key=private123','https://u:private123@example.test',"password='private123'"]:
            scrubbed,n = ns.redact_chat(value)
            self.assertNotIn("private123",scrubbed)
            self.assertGreater(n,0)

    def test_prevention(self):
        r = ns.project_report([".env",".env.example","Dockerfile","src/main.py","test_foo.py","private.pem","node_modules/demo/index.js"],True,True)
        self.assertIn("partielle",r)
        self.assertIn("2 fichier(s)",r)
        self.assertNotIn("private.pem",r)
        self.assertIn("pytest",r)
        self.assertNotIn("JavaScript",r)

    def test_diagnostics_do_not_use_content(self):
        with patch.object(app,"_call_rust_raw",return_value=(200,{"ok":True,"output":"projects/p/src/main.py\nprojects/p/.env\nprojects/other/Cargo.toml"})) as api:
            answer=app._local_diagnostic("/sécurité","p","",MagicMock())
            self.assertEqual(api.call_count,1)
            self.assertEqual(api.call_args.args[0],"/tools/fs/list")
            self.assertNotIn("Rust",answer)
            self.assertIn("Python",answer)
            self.assertIn("1 fichier(s)",answer)

    def test_project_history_scoped(self):
        a = ns.mission_report([{"job_id":"1","project_id":"p","status":"completed","final_verdict":"FAIL","tokens_in":700,"result":"budget secret"},
            {"job_id":"2","project_id":"other","status":"failed","tokens_in":300}], "p","current")
        self.assertIn("700 tokens",a)
        self.assertNotIn("secret",a)

    def test_dependency_errors(self):
        def dead():
            raise RuntimeError("private123")
        line = ns.dependencies_report([("test",dead)])
        self.assertIn("non confirmé",line)
        self.assertNotIn("private123",line)

    def test_read_only(self):
        self.assertTrue(ns.read_only_goal("Fais le diagnostic sans rien modifier"))
        self.assertTrue(ns.read_only_goal("Ne change rien, regarde juste."))
        self.assertFalse(ns.read_only_goal("Ajoute une fonction sans changer le style"))

    def test_dev_privacy(self):
        msgs = app._dev_context(["/journaux\nsecretdata", "password=private123", "b"*500+"fin"])
        self.assertNotIn("secretdata", str(msgs))
        self.assertNotIn("private123", str(msgs))
        self.assertTrue(msgs[-1].endswith("fin"))

    def test_corrupt_mission(self):
        report = ns.mission_report([dict(project_id="p",status="completed",tokens_in="bad",estimated_cost_usd="NaN")],"p","current")
        self.assertIn("0 tokens",report)
        self.assertNotIn("nan",report)

    def test_schemas(self):
        selected,checks = ns.select_developer_tools(ua.UNIVERSAL_TOOL_SCHEMAS,"Modifie l'API Python sans internet",["src/service.py","test_service.py"])
        compact=ns.compact_schemas(selected)
        names={s["function"]["name"] for s in compact}
        self.assertFalse(ns.ONLINE_TOOLS & names)
        self.assertTrue({"read_file","write_file","patch_file","run_command"}<=names)
        self.assertTrue(any("pytest" in s for s in checks))
        self.assertLess(ua._request_tokens([],compact),ua._request_tokens([],ua.UNIVERSAL_TOOL_SCHEMAS))
        for old,new in zip(selected,compact):
            self.assertEqual(old["function"]["parameters"].get("required"),new["function"]["parameters"].get("required"))

    def test_pairing(self):
        call={"function":{"name":"read_file"}}
        ids=[t["id"] for t in ns.normalize_calls([call,call,None,{},{"id":"a",**call},{"id":"a",**call}],2)]
        self.assertEqual(len(set(ids)),4)

    def test_compact_edits(self):
        history=[{"role":"system","content":"sys"},{"role":"user","content":"user"},
                 {"role":"assistant","tool_calls":[{"id":"p","function":{"name":"multi_patch","arguments":json.dumps({"patches":[{"path":"app.py","content":"a"*10000}]})}}]},
                 {"role":"tool","tool_call_id":"p","content":"OK"}]
        result=ua._agent_context(history,["app.py"],1800,"")
        self.assertLess(len(json.dumps(result)),1800)
        self.assertIn("app.py",result[2]["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(result[3]["tool_call_id"],"p")

    def test_spawn(self):
        with patch.object(app.redis,"from_url") as conn, patch.object(app.multiprocessing,"get_context") as ctx, patch.object(app,"ACTIVE_PROCS",{}):
            record=app._spawn_mission("analyse seulement","openai/fast-free","p","auto",2,max_tokens_budget=15000)
            self.assertEqual(record["mode"],"plan")
            self.assertEqual(record["max_tokens_budget"],15000)
            self.assertTrue(ctx.return_value.Process.call_args.kwargs["kwargs"]["strict_tokens"])
            record=app._spawn_mission("/journaux\nprivate123","openai/fast-free","p","auto",2)
            self.assertNotIn("private123",conn.return_value.set.call_args.args[1])
            self.assertEqual(record["model"],"openai/fast-local")

    def test_audit_limit(self):
        with patch.object(app,"_call_rust_raw",return_value=(200,{"ok":True,"output":""})),patch.object(app,"_call_litellm_free_sync") as paid:
            _,result=app._run_structured_audit_sync("p","Développe",["projects/p/app.py"],"diff","x=0","",True,False,tokens_left=20,strict_tokens=True)
            self.assertTrue(result["budget_stop"])
            paid.assert_not_called()

    def test_budget_prefix(self):
        self.assertEqual(ns.dev_budget("/budget 40000\nCorrige",None),("Corrige",40000))
        self.assertEqual(ns.dev_budget("/budget 40000 tokens corrige",12000),("corrige",12000))
        self.assertEqual(ns.dev_budget("Vérifie /budget",None),("Vérifie /budget",None))
        for case in ["/budget", "/budget 40 000 test","/budget 10 test", "/budget 999999 test", "/budget 40000 /journaux x"]:
            with self.assertRaises(ValueError):
                ns.dev_budget(case,None)


    def test_non_3d_prompt_keeps_toolbelt(self):
        from pathlib import Path
        src = Path(ua.__file__).read_text(encoding="utf-8")
        m_start = src.index('    system_prompt = (')
        m_end = src.index('    verification_goal = objective', m_start)
        block = src[m_start:m_end]
        # Verify 3D studio line ends with a newline before the Antigravity toolbelt line
        self.assertIn('ZÉRO boîte primitive laide !\\n"', block)
        self.assertIn('line.startswith("MOTEUR 3D STUDIO")', src)

    def test_browser_test_kept_for_3d_shop_and_streaming(self):
        for prompt in (
            "Crée une ferme 3D animée avec des animaux",
            "Fais-moi une boutique de fleurs",
            "Répare le lecteur streaming vidéo",
            "Crée un portfolio photo",
        ):
            selected, _ = ns.select_developer_tools(ua.UNIVERSAL_TOOL_SCHEMAS, prompt, [])
            names = {s["function"]["name"] for s in selected}
            self.assertIn("browser_test_project", names, prompt)
        # Backend-only prompt still strips browser_test_project
        backend_sel, _ = ns.select_developer_tools(ua.UNIVERSAL_TOOL_SCHEMAS, "Corrige le script CSV Python", ["app.py"])
        self.assertNotIn("browser_test_project", {s["function"]["name"] for s in backend_sel})

    def test_cart_screenshot_captured_before_drawer_open(self):
        from pathlib import Path
        import browser_qa
        src = Path(browser_qa.__file__).read_text(encoding="utf-8")
        self.assertIn('if _is_mirror or journey == "cart":', src)
        self.assertIn('if not _is_mirror and journey != "cart":', src)


class DeliveryTests(unittest.TestCase):
    def test_access_review_offline(self):
        from nova_delivery import access_report
        out=access_report("/droits\naccord 201\nrefus 403\nrefus 200\naccord 404\nprivate123")
        self.assertIn("3 interprétés",out)
        self.assertIn("1 écart",out)
        self.assertIn("2 non concluants",out)
        self.assertIn("· 3\n",out)
        self.assertNotIn("private123",out)

    def test_details_isolated(self):
        class FakeRedis:
            def lrange(self,*a):
                return ["cur","b","a"]
            def get(self,key):
                return {"mission:a":'{"status":"completed","project_id":"p"}',
                        "mission:b":'{"status":"completed","project_id":"other"}',
                        "nova:report:a":"Contrôles A","nova:report:b":"Private B"}[key]
        result=app._local_diagnostic("/details","p","cur",FakeRedis())
        self.assertIn("Contrôles A",result)
        self.assertNotIn("Private B",result)

    def test_report_honesty(self):
        from nova_delivery import recap
        out=recap(verdict="FAIL",summary="Fini, tout passe",paths=["app.py"],reason="budget",issues="Erreur",checked=False,
                  browser=False,cart={},preview=None,exit_code=1,tokens=1622,cost=.02)
        self.assertNotIn("tout passe",out)
        self.assertRegex(out,"⚠.*FAIL")
        self.assertIn("budget",out)
        self.assertIn("/details",out)

    def test_tool_registry(self):
        self.assertEqual(ua._safe_tool_registry(404,{}),[])
        self.assertIsNone(ua._safe_tool_registry(500,{}))
        self.assertIsNone(ua._safe_tool_registry(200,dict(ok=True,output="{}",meta={})))
        self.assertIsNone(ua._safe_tool_registry(200,dict(ok=True,output="[]",meta={"truncated":True})))
        self.assertEqual(ua._safe_tool_registry(200,dict(ok=True,output='[{"name":"foo"}]')),[{"name":"foo"}])

    def test_short_requests(self):
        import nova_delivery as nd
        for request in ("Fais-moi un site de commerce","Fais moi une boutique en ligne de fleurs","Crée un e-commerce","Une boutique de céramiques"):
            kind=app._nova_lead_classify(request,"auto")["kind"]
            self.assertEqual(kind,"static_web",request)
            plan=nd.brief(request,[],kind,"auto")
            self.assertEqual(plan.journey,"cart")
            self.assertIn("commande",plan.intro)
            self.assertIn('data-nova="count"',plan.prompt)

    def test_preserve_constraints(self):
        from nova_delivery import brief
        for text in ("Crée un site de commerce sans panier", "Crée uniquement la page d’accueil d’une boutique",
                     "Corrige la couleur du panier de la boutique", "Crée une boutique en Django", "Une boutique vitrine"):
            plan=brief(text,[],"static_web","auto")
            self.assertFalse(plan.journey)
            self.assertNotIn('data-nova',plan.prompt)
        for kind,mode,files,history in [("plan_only","plan",[],[]),("static_web","auto",["index.html"],[]),
                                        ("static_web","auto",[],["Sans panier"]),("standard_dev","approve",[],[])]:
            self.assertFalse(brief("Fais une boutique",files,kind,mode,history).journey)
        for text in ["Crée une API pour ma boutique","Fais une boutique avec Python","Crée une boutique avec Stripe"]:
            self.assertNotEqual(app._nova_lead_classify(text,"auto")["kind"],"static_web")

    def test_domains(self):
        import nova_delivery as nd
        for text,term in [("Crée un script CSV","invalide"),("Crée une API","droits"),("Crée un site pour mon resto","carte"),
                          ("Crée un jeu de puzzle","progression"),("Crée un agenda","dates passées"),("Crée un portfolio","projets"),
                          ("Crée un tableau de bord","agrégats"),("Crée un moteur de calcul","entrées")]:
            plan=nd.brief(text,[],app._nova_lead_classify(text,"auto")["kind"],"auto")
            self.assertIn(term,plan.prompt)
            self.assertFalse(plan.journey)

    def test_followup_priority(self):
        rds=MagicMock()
        rds.lrange.return_value=["current","bad","cmd","other","last","old"]
        rds.get.side_effect=lambda k:{"mission:bad":"[", "mission:cmd":'{"status":"completed","project_id":"p","objective":"/details"}',
            "mission:other":'{"status":"completed","project_id":"other","objective":"Fais une boulangerie"}',
            "mission:last":'{"status":"completed","project_id":"p","objective":"Fais une boutique de laine"}',
            "mission:old":'{"status":"completed","project_id":"p","objective":"Fais un jeu"}'}[k]
        ctx,comp=app._load_recent_project_context(rds,"p","current","Ajoute un filtre",["projects/p/index.html"])
        self.assertIn("boutique de laine",ctx)
        self.assertNotIn("boulangerie",ctx)
        self.assertNotIn("jeu",ctx)
        self.assertFalse(comp)
        self.assertEqual(app._load_recent_project_context(rds,"p","current","Fais-moi un site de commerce",[]),("",False))

    def test_validation_closes(self):
        import nova_delivery as nd
        for args in [(False,True,"PASS","",True,"",{},False),(True,True,"PASS","",True,"cart",{},False),
                     (True,False,"PASS","",True,"",{},False),(True,True,"PASS","",True,"",{},True)]:
            self.assertEqual(nd.review_outcome(*args)[0],"FAIL")
        self.assertEqual(nd.review_outcome(True,True,"PASS","",True,"cart",{"passed":True},False)[0],"PASS")
        self.assertEqual(nd.review_outcome(True,False,"PASS","",False,"",{},False)[0],"PASS")
        self.assertEqual(nd.progress_written([]),"")
        self.assertIn("un fichier",nd.progress_written(["x","x"]))

    def test_chromium_contract(self):
        # Isolated DOM controls for the checker. No product page or external resources.
        import browser_qa
        if not browser_qa.detect_browser_binary():
            self.skipTest("Chromium indisponible")
        fixture="""<button id="a" data-nova="add">+</button><output id="n" data-nova="count">0</output>
        <aside id="p" hidden><span data-nova="total">9 €</span><button id="r" data-nova="remove">-</button></aside>
        <script>document.getElementById('a').onclick=()=>{n.value='1';p.hidden=false};
        document.getElementById('r').onclick=()=>{n.value='0';p.hidden=true};</script>"""
        for demo,expected in [(fixture,True),(fixture.replace("n.value='0'","n.value='1'"),False)]:
            report=browser_qa.run_autonomous_browser_qa(demo,journey="cart",sensitive=True)
            self.assertTrue(report.get("available"),report.get("reason"))
            self.assertIs(report["journey_result"]["passed"],expected)
            if not expected:
                self.assertFalse(report["ok"])
                self.assertIn("retrait",report["journey_result"]["detail"])


class FakeClient:
    def __init__(self, scripts):
        self.scripts = iter(scripts)
        self.calls=[]
        self.routes=[]

    async def __aenter__(self):
        return self

    async def __aexit__(self,*args):
        pass

    @asynccontextmanager
    async def stream(self,method,endpoint,**kw):
        self.routes.append((endpoint,kw.get("headers")))
        self.calls.append(kw["json"])
        self.headers={}
        self.status_code=200
        self.script=next(self.scripts)
        yield self

    async def aiter_lines(self):
        for part in self.script:
            if isinstance(part,Exception):
                raise part
            yield part

    async def post(self,endpoint,**kw):
        self.routes.append((endpoint,kw.get("headers")))
        self.calls.append(kw["json"])
        value=next(self.scripts)
        resp=MagicMock(status_code=200,headers={})
        resp.json.return_value=value
        return resp


def delta(text):
    return "data:"+json.dumps({"choices":[{"delta":{"content":text}}]})


class NovaChat(unittest.IsolatedAsyncioTestCase):
    async def test_dev_budget_api(self):
        with patch.object(app,"_verify_auth"),patch.object(app.redis,"from_url"),patch.object(app.multiprocessing,"get_context") as ctx,patch.object(app,"ACTIVE_PROCS",{}):
            req=app.MissionRequest(model="fast-free",objective="/budget 40000 analyse seulement")
            res=await app.create_mission(req)
            self.assertEqual(json.loads(res.body)["max_tokens_budget"],40000)
            self.assertEqual(json.loads(res.body)["mode"],"plan")
            self.assertTrue(ctx.return_value.Process.call_args.kwargs["kwargs"]["strict_tokens"])
            self.assertEqual(ctx.return_value.Process.call_args.kwargs["args"][1],"analyse seulement")

    async def chat(self,client,message="Bonjour",stream=True,web=False,history=(),model="fast-free",images=()):
        req=app.ChatAssistRequest(messages=[*history,{"role":"user","content":message}],model=model,stream=stream,use_web_search=web,eco_mode=True,images=list(images))
        with patch.object(app,"_verify_auth"),patch.object(app,"_gemini_can_use",return_value=(True,"")),patch.object(app,"_gemini_record_usage"),patch.object(app,"_record_usage_to_ui"),patch.object(app.httpx,"AsyncClient",return_value=client):
            out=await app.chat_assist(req)
            if not stream:
                return json.loads(out.body)["choices"][0]["message"]["content"]
            frames=[s async for s in out.body_iterator]
            self.assertEqual(sum("[DONE]" in s for s in frames),1)
            return "".join(json.loads(s[5:])["choices"][0]["delta"].get("content","") for s in frames if '"choices"' in s)

    async def test_local_without_provider(self):
        client=FakeClient([])
        self.assertIn("SSH",await self.chat(client,"/aide"))
        self.assertIn("1 ligne examinée",await self.chat(client,"/journaux\n[UFW BLOCK]",False))
        self.assertIn("2 interprétés",await self.chat(client,"/droits\nrefus 403\naccord 200"))
        self.assertFalse(client.calls)

    async def test_local_isolated(self):
        c=FakeClient([[RuntimeError("test")],[delta("cloud"),"data:[DONE]"]])
        res=await self.chat(c,"https://example.test",model="fast-local",web=True)
        self.assertNotIn("cloud",res)
        self.assertEqual(c.routes,[(app.OLLAMA_URL.rstrip("/")+"/v1/chat/completions",{})])
        self.assertEqual(c.calls[0]["model"],app.LOCAL_CHAT_MODEL)

    async def test_local_media(self):
        c=FakeClient([{"choices":[{"message":{"content":"ok"}}]}])
        with patch.object(app,"_normalize_reference_images",return_value=[1]),patch.object(app,"_analyze_reference_images_async",return_value={"ok":False}) as vis:
            await self.chat(c,model="fast-local",images=["dummy"],stream=False)
            self.assertTrue(vis.call_args.kwargs["sensitive"])
            self.assertFalse(vis.call_args.kwargs["allow_paid"])
            self.assertEqual(c.routes,[(app.OLLAMA_URL.rstrip("/")+"/v1/chat/completions",{})])

    async def test_fallback_before_first_word(self):
        c=FakeClient([["data: {}",delta("   "),"data: [DONE]"],[delta("Bonjour"),"data:[DONE]"]])
        self.assertEqual(await self.chat(c),"Bonjour")
        self.assertEqual(len(c.calls),2)

    async def test_no_restart_after_text(self):
        for end in (RuntimeError("disconnect"),'data: {"error":"lost"}',"data: {}"):
            c=FakeClient([[delta("Première"),end],[delta("Deuxième"),"data: [DONE]"]])
            result=await self.chat(c)
            self.assertIn("interrompue",result)
            self.assertNotIn("Deuxième",result)
            self.assertEqual(len(c.calls),1)

    async def test_provider_heterogeneity(self):
        c=FakeClient([[delta("<th"),delta("ink>privé</thi"),delta("nk>"),delta([{"text":"salut"}]),'data: {"usage":{"prompt_tokens":"bad"}}',"data:[DONE]"]])
        self.assertEqual(await self.chat(c),"salut")

    async def test_non_streaming_empty_choices(self):
        c=FakeClient([{"choices":[]},{"choices":[{"message":{"content":[{"type":"text","text":"ok"}]}}]}])
        self.assertEqual(await self.chat(c,stream=False),"ok")

    async def test_web_off_and_privacy(self):
        c=FakeClient([[delta("ok"),"data:[DONE]"]])
        self.assertEqual(await self.chat(c,"https://example.test?token=private123",web=True,history=[{"role":"user","content":"/journaux\nprivate456"}]),"ok")
        self.assertEqual(len(c.calls),1)
        self.assertNotIn("private123",str(c.calls))
        self.assertNotIn("private456",str(c.calls))
        c=FakeClient([[delta("ok"),"data:[DONE]"]])
        await self.chat(c,"https://example.test/path",web=False)
        self.assertEqual(len(c.calls),1)

    async def test_final_instruction_retained(self):
        c=FakeClient([[delta("ok"),"data:[DONE]"]])
        await self.chat(c,"a"*12500+"dernière consigne")
        self.assertTrue(c.calls[0]["messages"][-1]["content"].endswith("dernière consigne"))
