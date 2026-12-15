import json
import unittest

from prune import plan, shorten, size


def history(name, content):
    return [
        {"role": "user", "content": "query"},
        {"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": name}}]},
        {"role": "tool", "tool_call_id": "a", "content": content},
        {"role": "assistant", "content": "done"},
    ]


class TestStructured(unittest.TestCase):
    def test_projection_and_smaller_second_budget(self):
        payload = '引号"\\\n' * 2000
        for value in ({"text": payload}, [payload, 42]):
            text = " \n" + json.dumps(value, ensure_ascii=False)
            messages = history("custom", text)
            view, refs = plan(messages, "scope", 0, 300)
            result = view.apply(messages)
            compact = result[2]["content"]
            wrapper = json.loads(compact)
            self.assertIs(wrapper["_pruned"], True)
            self.assertEqual(refs, {wrapper["ref"]})
            self.assertEqual(wrapper["original_chars"], len(text))
            self.assertIn("read_tool_archive", wrapper["hint"])
            self.assertTrue(wrapper["preview"])
            self.assertLessEqual(size(compact), 300)
            self.assertGreater(size(compact), 100)
            self.assertLess(view.after, view.before)
            self.assertGreater(view.chars_saved, 0)
            self.assertEqual(messages[2]["content"], text)
            self.assertFalse(plan(result, "scope", 0, 100)[1])

    def test_search_citations_and_whole_urls(self):
        url = "https://example.org/?a=1&b=2"
        huge = "https://long.example/" + "x" * 3000
        rows = [
            {"index": "17", "title": "one", "url": url, "snippet": "hello" * 1000},
            {"index": "31", "title": "two", "url": huge, "snippet": huge},
        ]
        text = json.dumps({"results": rows})
        result = shorten("web_search_tavily", text, "r", 200)
        self.assertLessEqual(size(result), 200)
        preview = json.loads(result)["preview"]
        self.assertIn("[17] one " + url, preview)
        self.assertIn("[31] two", preview)
        self.assertNotIn("long.example", preview)
        for unknown in (rows, {"results": rows + [{}]}, {"other": rows}):
            self.assertIsNone(shorten("web_search_new", json.dumps(unknown), "r", 200))

    def test_json_diagnostics(self):
        pad = "ok\n" * 2000
        text = json.dumps(
            [{"stdout": pad + "FAILED check\n" + pad, "exit_code": 1}, pad]
        )
        result = shorten("astrbot_execute_shell", text, "r", 200)
        preview = json.loads(result)["preview"]
        self.assertIn("FAILED check", preview)
        self.assertIn("exit_code: 1", preview)

    def test_skip_small_or_unaffordable(self):
        self.assertIsNone(shorten("tool", "[1]", "r", 100))
        self.assertIsNone(shorten("tool", json.dumps(["x" * 3000]), "r", 20))
        # The wrapper would cost fewer tokens but more characters.
        text = json.dumps(["中" * 170], ensure_ascii=False)
        self.assertGreater(size(text), 100)
        self.assertIsNone(shorten("tool", text, "r" * 20, 100))

    def test_large_integer_and_url_at_preview_boundary(self):
        text = '["https://example.org/' + "x" * 5000 + '",' + "9" * 5000 + "]"
        result = shorten("custom", text, "r", 100)
        self.assertNotIn("example.org", json.loads(result)["preview"])
        self.assertLessEqual(size(result), 100)

    def test_case_sensitive_patterns_and_approval(self):
        args = history("ReadFile", json.dumps(["x" * 3000])), "scope", 0, 150
        _, refs = plan(*args)
        self.assertTrue(refs)
        self.assertEqual(plan(*args, refs, include=(), exclude=["read*"])[1], refs)
        self.assertEqual(plan(*args, refs, include=["other", "Read?il[e]"])[1], refs)
        self.assertFalse(plan(*args, refs, include=["read*"])[1])
        self.assertFalse(plan(*args, refs, include=["Read*"], exclude=["*File"])[1])
        self.assertFalse(plan(*args, set(), include=["*"])[1])
