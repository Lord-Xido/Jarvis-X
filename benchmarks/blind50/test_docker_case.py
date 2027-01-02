import json,tempfile,pathlib,unittest
from unittest.mock import patch
import blind50_docker_case as d
class TestCase(unittest.TestCase):
    def test_public_runner(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp);(root/"source"/"bin").mkdir(parents=True)
            (root/"source"/"bin"/"test").write_text("# fixture")
            cmd=d.public_test_command({"repo":"sympy/sympy"},root,["sympy/geometry/tests/test_polygon.py"])
            self.assertTrue(cmd.startswith("python bin/test "))
            self.assertTrue(d.public_test_command({"repo":"other/repo"},root,["test_a.py"]).startswith("python -m pytest "))
    def test_edit_scope(self):
        with tempfile.TemporaryDirectory() as t:
            root=pathlib.Path(t);(root/"f.py").write_text("def f(x):\n    return x-1\n")
            ctx={"f.py":"def f(x):\n    return x-1\n"}
            raw=json.dumps({"file":"f.py","start":2,"end":2,"replacement":"    return x+1\n"})
            self.assertIn(b"+    return x+1",d.patch_from_edit(root,ctx,raw))
            for bad in [{"file":"../f.py","start":2,"end":2,"replacement":"    return x+1"},{"file":"f.py","start":3,"end":3,"replacement":"    return x+1"},{"file":"f.py","start":2,"end":2,"replacement":"    return )"},{"file":"f.py","start":True,"end":2,"replacement":"    return x+1"},{"file":"f.py","start":2,"end":2,"replacement":"x"*601}]:
                with self.assertRaises((ValueError,SyntaxError)):d.patch_from_edit(root,ctx,json.dumps(bad))
    def test_three_arms(self):
        def extract(case,r):
            src=r/"source";src.mkdir();(src/"f.py").write_text("def f(x):\n    return x-1\n");return src
        def retrieval(root,issue):return {"f.py":"def f(x):\n    return x-1\n"},["test_f.py"]
        def inference(prompt,seed,remaining):
            i=seed-20261229
            if i==0:new="return x+1"
            elif i==1:new="return x-2"
            elif i==2:new="return x+10"
            else:new="return x+300"
            return json.dumps({"file":"f.py","start":2,"end":2,"replacement":"    "+new+"\n"}),{"prompt_tokens":50,"completion_tokens":30,"total_tokens":80}
        def val(case,tests,root,patch):return (patch is None or b"return x-" not in patch.split(b"+    ")[-1],"fixture")
        with tempfile.TemporaryDirectory() as t:
            dst=pathlib.Path(t)/"result.json"
            with patch.object(d.subprocess,"check_output",return_value="sha256:fixture"),patch.object(d,"extract",extract),patch.object(d,"retrieve",retrieval),patch.object(d,"infer",inference),patch.object(d,"validate",val):
                d.run_case({"instance_id":"fixture","base_commit":"0"*40,"image":"fixture","problem_statement":"fix"},dst)
            x=json.loads(dst.read_text());a=x["arms"]
            self.assertEqual(set(a),set(d.ARMS));self.assertTrue(all(len(v["trace"])==4 for v in a.values()))
            self.assertTrue(a["A_conventional"]["prediction"]["model_patch"].find("+    return x+300")>=0)
            self.assertEqual(a["B_ctr"]["prediction"]["model_patch"],a["C_aead_ctr"]["prediction"]["model_patch"])
            self.assertTrue(a["B_ctr"]["prediction"]["model_patch"].find("+    return x+1")>=0)
    def test_baseline_block(self):
        with tempfile.TemporaryDirectory() as t:
            dst=pathlib.Path(t)/"result.json"
            with patch.object(d.subprocess,"check_output",return_value="sha256:fixture"),patch.object(d,"extract",return_value=pathlib.Path(t)),patch.object(d,"retrieve",return_value=({},[])),patch.object(d,"validate",return_value=(False,"infra")),patch.object(d,"infer",side_effect=AssertionError("should not infer")):
                d.run_case({"instance_id":"fixture","base_commit":"0"*40,"image":"fixture","problem_statement":"issue"},dst)
            a=json.loads(dst.read_text())["arms"];self.assertTrue(all(v["infrastructure_blocked"] and not v["prediction"]["model_patch"] for v in a.values()))
if __name__=="__main__":unittest.main()
