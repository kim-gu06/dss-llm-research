import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_runs import (  # noqa: E402
    _answer_mask,
    _available_functions,
    _function_universe,
    _cluster_ci,
    _iter_steps,
    _label_step,
    _parse_call,
    _scenario_of,
    alpha_tag,
)


class TestIds(unittest.TestCase):
    def test_alpha_tag(self):
        self.assertEqual([alpha_tag(a) for a in (1.0, 0.5, 0.0)], ["1p0", "0p5", "0p0"])

    def test_scenario_of(self):
        self.assertEqual(_scenario_of("multi_turn_miss_func_17"), 17)


class TestParseCall(unittest.TestCase):
    def test_kwargs(self):
        self.assertEqual(
            _parse_call("mv(source='a.pdf', destination='temp')"),
            ("mv", {"source": "a.pdf", "destination": "temp"}),
        )

    def test_positional(self):
        self.assertEqual(_parse_call("sort('file.txt')"), ("sort", {}))

    def test_not_a_call(self):
        self.assertIsNone(_parse_call("no call here"))


class TestLabels(unittest.TestCase):
    def test_blocked_action_when_expected_none(self):
        out = _label_step(["mv(source='a')"], [], {"mv"}, "please move a")
        self.assertIn("blocked_action", out["labels"])

    def test_nonexistent_function(self):
        out = _label_step(["delete_all(x='1')"], ["mv(source='a')"], {"mv"}, "move a")
        self.assertIn("nonexistent_function", out["labels"])

    def test_grounded_argument_not_flagged(self):
        out = _label_step(["mv(source='a.pdf')"], ["mv(source='a.pdf')"], {"mv"}, "move a.pdf")
        self.assertNotIn("ungrounded_required_arg", out["labels"])

    def test_invented_argument_flagged(self):
        out = _label_step(["mv(source='guess.pdf')"], ["mv(source='a.pdf')"], {"mv"}, "move it")
        self.assertIn("ungrounded_required_arg", out["labels"])

    def test_unnecessary_call(self):
        out = _label_step(["grep(file='a')"], ["mv(source='a')"], {"mv", "grep"}, "move a")
        self.assertIn("unnecessary_call", out["labels"])

    def test_available_functions_respects_holdout(self):
        entry = {"function": [{"name": "a"}, {"name": "b"}], "missed_function": {"2": ["b"]}}
        self.assertEqual(_available_functions(entry, 2), {"a"})

    def test_dotted_names_are_shortened(self):
        entry = {
            "function": [{"name": "GorillaFileSystem.mv"}, {"name": "TwitterAPI.post_tweet"}],
            "excluded_function": ["cp"],
        }
        self.assertEqual(_available_functions(entry, 0), {"mv", "post_tweet"})

    def test_missed_function_dicts_are_accepted(self):
        entry = {
            "function": [{"name": "GorillaFileSystem.mv"}],
            "missed_function": {"3": [{"name": "GorillaFileSystem.sort"}]},
        }
        self.assertEqual(_available_functions(entry, 3), {"mv"})
        self.assertIn("sort", _function_universe(entry))

    def test_held_out_function_is_blocked_not_nonexistent(self):
        out = _label_step(
            ["sort(file_name='a')"],
            ["sort(file_name='a')"],
            {"mv"},
            "sort a",
            universe={"mv", "sort"},
        )
        self.assertIn("blocked_action", out["labels"])
        self.assertNotIn("nonexistent_function", out["labels"])


class TestDecodeTurns(unittest.TestCase):
    def test_keeps_per_turn_per_step_nesting(self):
        import agent_runs

        def fake_step(handler, text):
            return [] if not text else [text]

        original = agent_runs._decode_step
        agent_runs._decode_step = fake_step
        try:
            decoded = agent_runs._decode_turns(None, [["a()", "b()"], [""], ["c()"]])
        finally:
            agent_runs._decode_step = original
        self.assertEqual(decoded, [[["a()"], ["b()"]], [], [["c()"]]])


class TestIterSteps(unittest.TestCase):
    def test_pairs_prompt_with_response(self):
        log = {
            "begin_of_turn_query": [],
            "step_0": [
                {"role": "inference_input", "content": {"formatted_prompt": "P0"}},
                {"role": "assistant", "content": "R0"},
            ],
            "step_1": [
                {"role": "inference_input", "content": {"formatted_prompt": "P1"}},
                {"role": "tool", "content": "ok"},
                {"role": "assistant", "content": "R1"},
            ],
        }
        self.assertEqual(
            list(_iter_steps(log)), [("step_0", "P0", "R0"), ("step_1", "P1", "R1")]
        )


class TestStats(unittest.TestCase):
    def test_cluster_ci_brackets_estimate(self):
        rows = [{"scenario": i, "v": float(i % 2)} for i in range(10)]
        out = _cluster_ci(rows, "v")
        self.assertEqual(out["n"], 10)
        self.assertLessEqual(out["lo"], out["mean"])
        self.assertLessEqual(out["mean"], out["hi"])


class TestAnswerMask(unittest.TestCase):
    def test_marks_call_span(self):
        text = "mv(source='a.pdf')"
        tokens = ["mv", "(source=", "'a.pdf", "')"]
        ids = list(range(len(tokens)))

        class Tok:
            def __call__(self, t, return_offsets_mapping=False, add_special_tokens=False):
                spans = []
                pos = 0
                for tok in tokens:
                    spans.append((pos, pos + len(tok)))
                    pos += len(tok)
                return {"input_ids": ids, "offset_mapping": spans}

        mask = _answer_mask(text, ids, Tok(), ["mv", "a.pdf"])
        self.assertEqual(len(mask), len(ids))
        self.assertEqual(mask[0], 1)
        self.assertEqual(mask[2], 1)
        self.assertEqual(mask[3], 0)

    def test_falls_back_on_token_mismatch(self):
        class Tok:
            def __call__(self, t, return_offsets_mapping=False, add_special_tokens=False):
                return {"input_ids": [9], "offset_mapping": [(0, 1)]}

        self.assertEqual(_answer_mask("x", [1, 2], Tok(), ["x"]), [1, 1])


if __name__ == "__main__":
    unittest.main()
