"""Pure projections, no profile or database required."""

import functools
import operator
import unittest

from prune import plan


def turn(i):
    return [
        {"role": "user", "content": "query"},
        {
            "role": "assistant",
            "tool_calls": [
                {"function": {"name": "astrbot_execute_shell"}, "id": str(i)}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": str(i),
            "content": "ok\n" * 2000 + "FAILED test_guard\n" + "ok\n" * 2000,
        },
        {"role": "assistant", "content": "done"},
    ]


class TestPruning(unittest.TestCase):
    def test_stable_and_reversible(self):
        msgs = functools.reduce(operator.iadd, (turn(i) for i in range(5)), [])
        view, refs = plan(msgs, "test", 3, 300)
        self.assertEqual(view.count, 2)
        self.assertEqual(len(refs), 2)
        self.assertEqual(view.apply(msgs)[8:], msgs[8:])
        self.assertIn("FAILED", view.apply(msgs)[2]["content"])
        self.assertNotIn("ref=", msgs[2]["content"])
        self.assertEqual(plan(msgs + turn(6), "test", 3, 300, refs)[1], refs)
        self.assertFalse(plan(msgs, "other", 3, 300, refs)[1])

    def test_partial_and_ambiguous(self):
        self.assertFalse(plan(turn(1)[:-1], "test", 0, 300)[1])
        self.assertFalse(plan(turn(1) * 2, "test", 0, 300)[1])
        invalid = turn(2)
        invalid[1]["tool_calls"][0]["function"]["name"] = "web_search_tavily"
        self.assertFalse(plan(invalid, "test", 0, 300)[1])
