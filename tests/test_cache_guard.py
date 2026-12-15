"""Offline cache-policy regression tests on synthetic messages, no API calls."""

import copy
import importlib
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

from astrbot.core.db.po import ConversationRead, ConversationRevision
from test_prune import turn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
try:
    plugin = importlib.import_module(ROOT.name + ".main")
finally:
    sys.path.pop(0)


class TestCacheGuard(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.scope = plugin.digest("owner", "current")
        self.history = [msg for i in range(5) for msg in turn(i)]
        self.conv = ConversationRead(
            conversation_id="current",
            user_id="owner",
            platform_id="demo",
            content=self.history,
            revision=ConversationRevision(head_seq=1, leaf_event_id="a"),
        )
        self.manager = NS(
            get_curr_conversation_id=AsyncMock(return_value="current"),
            db=NS(get_conversation_by_id=AsyncMock(return_value=self.conv)),
        )
        self.event = NS(
            unified_msg_origin="owner",
            is_private_chat=lambda: True,
            is_admin=lambda: False,
            should_call_llm=Mock(),
            plain_result=str,
            stop_event=Mock(),
        )
        self.start()

    def start(self, **config):
        with patch.object(plugin.StarTools, "get_data_dir", return_value=self.folder):
            self.bot = plugin.ContextPruner(
                NS(conversation_manager=self.manager), config
            )
        self.bot._init_db()
        self.bot.alive = True

    def project(self, age, scope=None, commit=True):
        plan, *_ = self.bot._build(
            scope or self.scope, self.history, time.time() - age, commit=commit
        )
        return self.history if plan is None else plan.apply(self.history)

    async def command(self, action=""):
        results = [x async for x in self.bot.status(self.event, action)]
        self.event.should_call_llm.assert_called_with(False)
        return results[0]

    def test_commands_are_dispatched(self):
        from astrbot.core.star.star_handler import star_handlers_registry

        command = next(
            handler
            for handler in star_handlers_registry.star_handlers_map.values()
            if handler.handler is plugin.ContextPruner.status
        ).event_filters[0]
        self.event.is_at_or_wake_command = True
        self.event.set_extra = lambda k, v: setattr(self.event, k, v)
        for action in ("应用", "恢复", "预览"):
            self.event.get_message_str = lambda action=action: "/pruner " + action
            self.assertTrue(command.filter(self.event, {}))
            self.assertEqual(self.event.parsed_params, {"action": action})

    async def test_opt_in_preview_apply_and_restore(self):
        schema = json.loads((ROOT / "_conf_schema.json").read_text("utf8"))
        self.assertEqual(schema["cache_mode"]["default"], "手动")
        self.assertIn("如应用，预计共精简 2 条", await self.command())
        self.assertIn("当前预计 0/5", await self.bot.preview("owner", "current"))
        snapshot = copy.deepcopy(self.history)
        self.assertEqual(self.project(86400), snapshot)
        self.assertIn("已选定 2 条", await self.command("应用"))
        first = self.project(1)
        self.assertNotEqual(first[2], snapshot[2])
        self.assertEqual(first[8:], snapshot[8:])
        self.assertEqual(self.history, snapshot)
        self.history.extend(turn(5))
        self.start()
        self.assertEqual(self.project(86400), first + turn(5))
        self.assertEqual(self.project(86400, "other"), self.history)
        self.assertIn("清除", await self.command("恢复"))
        self.assertEqual(self.project(86400), self.history)

    async def test_permissions_and_active_conversation(self):
        self.event.is_private_chat = lambda: False
        self.assertIn("管理员", await self.command("应用"))
        self.event.is_admin = lambda: True
        self.assertIn("已选定", await self.command("应用"))
        self.event.is_admin = lambda: False
        self.assertIn("管理员", await self.command("恢复"))
        self.event.is_private_chat = lambda: True
        self.manager.get_curr_conversation_id.side_effect = ["current", "switched"]
        self.assertIn("已变化", await self.command("恢复"))
        self.manager.get_curr_conversation_id.side_effect = None
        self.conv.user_id = "elsewhere"
        self.assertIn("已变化", await self.command("恢复"))
        self.assertNotEqual(self.project(1), self.history)

    async def test_idle_gates_and_prefix(self):
        for mode, limit in [("均衡", 900), ("保守", 3600)]:
            self.start(cache_mode=mode)
            self.assertIn("自动策略", await self.command("应用"))
            self.history = [msg for i in range(5) for msg in turn(i)]
            self.assertEqual(self.project(limit - 2, mode), self.history)
            self.assertNotEqual(self.project(limit + 1, mode, False), self.history)
            self.assertEqual(self.project(1, mode), self.history)
            first = self.project(limit + 1, mode)
            self.assertNotEqual(first[2], self.history[2])
            self.history.extend(turn(5))
            self.assertEqual(self.project(3, mode), first + turn(5))
            self.assertNotEqual(self.project(limit + 1, mode)[10], self.history[10])
        self.start(cache_mode="保守", idle_minutes=90)
        self.assertEqual(self.project(3700), self.history)

    async def test_no_implicit_manual_migration(self):
        self.start(cache_mode="均衡")
        self.assertNotEqual(self.project(901), self.history)
        for config in ({}, {"cache_mode": "手动"}, {"cache_mode": "unknown"}):
            self.start(**config)
            self.assertEqual(self.project(86400), self.history)

    async def test_only_new_savings_count_and_boundary_is_inclusive(self):
        self.start(cache_mode="均衡")
        self.assertEqual(self.bot.rules()[0], 2000)
        first = self.project(901)
        self.history.extend(turn(5))
        previous = first + turn(5)
        old_view, old_refs, *_ = self.bot._build(
            self.scope, self.history, time.time(), commit=False
        )
        full, _ = plugin.plan(self.history, self.scope, 3, 300)
        added = old_view.after - full.after
        self.assertGreater(added, 0)
        self.bot.config["min_saved_tokens"] = added + 1
        self.assertEqual(self.project(901), previous)
        text = await self.bot.describe_pruning(
            "owner", "current", self.history, time.time() - 901, True
        )
        self.assertIn("暂缓", text)
        self.assertIn(f"可再省约 {added:,}", text)
        self.bot.config["min_saved_tokens"] = added
        self.assertNotEqual(self.project(901, commit=False), previous)
        self.assertEqual(self.project(1), previous)
        self.assertEqual(self.project(901), full.apply(self.history))
        self.assertEqual(len(old_refs), 2)

    async def test_manual_ignores_threshold_and_honors_exemptions(self):
        self.start(min_saved_tokens=1000000, include_tools=["astrbot_*"])
        self.assertIn("已选定 2 条", await self.command("应用"))
        self.assertNotEqual(self.project(1), self.history)
        self.bot.config["exclude_tools"] = ["*_shell"]
        self.assertEqual(self.project(1), self.history)
        self.assertIn("已选定 0 条", await self.command("应用"))
        self.bot.config["exclude_tools"] = []
        self.assertEqual(self.project(1), self.history)

    async def test_cache_telemetry_is_weighted_and_branch_local(self):
        def record(eid, n, c):
            return NS(
                event_id=eid,
                type="message.appended",
                payload={
                    "message": {"role": "assistant"},
                    "usage": {"input_tokens": n, "cached_input_tokens": c},
                },
            )

        branch = NS(type="turn.started", payload={"base_leaf_event_id": "parent"})
        store = NS(
            events=AsyncMock(
                return_value=[
                    record("a", 100, 50),
                    branch,
                    record("skipped", 200, 200),
                    record("parent", 300, 0),
                ]
            )
        )
        self.manager.db.conversation_store = store
        self.assertIn("12.5%", await self.command())
        store.events.return_value = [record("a", 100, None), record("parent", 300, 0)]
        self.assertIn("占比未知", await self.command())
        store.events.return_value = [record("a", 100, 0)]
        self.assertIn("0.0%", await self.command())
        store.events.side_effect = RuntimeError("offline")
        self.assertIn("占比未知", await self.command())

    def test_truncation_hint_uses_active_config(self):
        cfg = {"config": {"compression": {"max_turns": 20, "trim_turns": 1}}}
        for key in ("agent", "agent_runner"):
            self.assertIn("截断", plugin.config_hints({key: cfg}))
        for limit, step in ((-1, 1), (20, 3)):
            current = {
                "config": {"compression": {"max_turns": limit, "trim_turns": step}}
            }
            self.assertEqual(
                plugin.config_hints({"agent": current, "agent_runner": cfg}), ""
            )

    async def test_default_does_not_attach_adapter(self):
        class Runner:
            def _sanitize_contexts_for_provider(self, messages):
                return messages

        runner = Runner()
        req = NS(
            contexts=self.history,
            conversation=NS(
                cid="current", user_id="owner", updated_at=time.time() - 86400
            ),
        )
        runner.req = req
        session = NS(_runner=runner, is_main=True, umo="owner")
        host = NS(
            agent_session=NS(session_id="current"),
            _runtime=NS(_sessions={("main", "current"): session}),
        )
        rc = NS(context=host, messages=self.history)
        runner.run_context = rc
        extra = {"provider_request": req}
        self.event.get_extra = extra.get
        self.event.set_extra = extra.__setitem__
        await self.bot.prepare(self.event, rc)
        self.assertNotIn("_sanitize_contexts_for_provider", vars(runner))
        await self.command("应用")
        await self.bot.prepare(self.event, rc)
        self.assertIn("_sanitize_contexts_for_provider", vars(runner))
        self.assertNotEqual(
            runner._sanitize_contexts_for_provider(rc.messages), self.history
        )
        await self.bot.finish(self.event, rc, None)
        self.assertNotIn("_sanitize_contexts_for_provider", vars(runner))
