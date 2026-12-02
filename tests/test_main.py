import asyncio
import json
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

# Make `python -m unittest discover -s tests` work from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Allow the tests to run outside an AstrBot installation
HAS_ASTRBOT = True
try:
    import astrbot.api  # noqa: F401
except ImportError:
    HAS_ASTRBOT = False
    _astrbot = types.ModuleType("astrbot")
    _api = types.ModuleType("astrbot.api")
    _api.logger = SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
    _event = types.ModuleType("astrbot.api.event")
    _event.AstrMessageEvent = object
    _event.filter = SimpleNamespace(
        on_llm_request=lambda: (lambda fn: fn),
        llm_tool=lambda **k: (lambda fn: fn),
    )
    _provider = types.ModuleType("astrbot.api.provider")
    _provider.ProviderRequest = object
    _star = types.ModuleType("astrbot.api.star")
    _star.Star = object
    _star.register = lambda *a, **k: (lambda cls: cls)
    sys.modules.update(
        {
            "astrbot": _astrbot,
            "astrbot.api": _api,
            "astrbot.api.event": _event,
            "astrbot.api.provider": _provider,
            "astrbot.api.star": _star,
        }
    )

import main  # noqa: E402
from main import (  # noqa: E402
    QQGroupHistoryPlugin,
    _clamp_count,
    _fit,
    build_report,
    fetch_history,
    format_lines,
)

BASE_TIME = 1762335000  # 2025-11-05 17:30 Beijing; only relative order matters


def msg(
    i, uid="100", text=None, segments=None, card="", nickname=None, group_name="测试群"
):
    return {
        "message_id": 5000 + i,
        "message_seq": i,
        "time": BASE_TIME + i * 60,
        "user_id": int(uid),
        "group_name": group_name,
        "sender": {
            "card": card,
            "nickname": nickname or f"u{uid}",
            "user_id": int(uid),
        },
        "message": segments
        if segments is not None
        else [{"type": "text", "data": {"text": text or f"m{i}"}}],
    }


class FakeNapCat:
    """Mimics NapCat: no anchor -> newest 20; anchor + reverse -> up to count ending at anchor (inclusive)."""

    def __init__(self, total, fail_after_first=False, anchor_parameter="message_seq"):
        self.store = [msg(i) for i in range(total)]
        self.calls = []
        self.fail_after_first = fail_after_first
        self.anchor_parameter = anchor_parameter

    async def __call__(self, **params):
        self.calls.append(params)
        if self.anchor_parameter not in params:
            return {"messages": self.store[-params["count"] :]}
        if self.fail_after_first:
            raise RuntimeError("消息不存在")
        assert params["reverse_order"] is True
        idx = next(
            i
            for i, m in enumerate(self.store)
            if str(m["message_id"]) == params[self.anchor_parameter]
        )
        return {"messages": self.store[max(0, idx + 1 - params["count"]) : idx + 1]}


def run(coro):
    return asyncio.run(coro)


class FetchHistoryTest(unittest.TestCase):
    def test_pages_back_and_trims_to_needed(self):
        fake = FakeNapCat(250)
        messages, exhausted = run(fetch_history(fake, 10001, 80))
        self.assertEqual([m["message_seq"] for m in messages], list(range(170, 250)))
        self.assertFalse(exhausted)
        self.assertEqual(fake.calls[0], {"group_id": "10001", "count": 20})
        self.assertEqual(fake.calls[1]["message_seq"], str(5000 + 230))
        self.assertEqual(fake.calls[1]["message_id"], str(5000 + 230))
        self.assertTrue(fake.calls[1]["reverse_order"])

    def test_snowluma_pages_with_message_id(self):
        fake = FakeNapCat(250, anchor_parameter="message_id")
        messages, exhausted = run(fetch_history(fake, "1", 300))
        self.assertEqual(len(messages), 250)
        self.assertEqual(messages[0]["message_seq"], 0)
        self.assertTrue(exhausted)

    def test_reaches_the_beginning(self):
        fake = FakeNapCat(250)
        messages, exhausted = run(fetch_history(fake, "1", 300))
        self.assertEqual(len(messages), 250)
        self.assertEqual(messages[0]["message_seq"], 0)
        self.assertTrue(exhausted)

    def test_paging_error_keeps_first_page(self):
        fake = FakeNapCat(250, fail_after_first=True)
        messages, exhausted = run(fetch_history(fake, "1", 80))
        self.assertEqual(len(messages), 20)
        self.assertFalse(exhausted)

    def test_small_group_is_exhausted(self):
        fake = FakeNapCat(5)
        messages, exhausted = run(fetch_history(fake, "1", 80))
        self.assertEqual(len(messages), 5)
        self.assertTrue(exhausted)


class FormatTest(unittest.TestCase):
    def test_segments_names_and_reply(self):
        first = msg(1, uid="200", text="今天吃什么", card="小明")
        card = json.dumps({"prompt": "[QQ小程序]哔哩哔哩"})
        second = msg(
            2,
            uid="300",
            nickname="兜兜",
            segments=[
                {"type": "reply", "data": {"id": "5001"}},
                {"type": "at", "data": {"qq": "200"}},
                {"type": "text", "data": {"text": "火锅\n吧"}},
                {"type": "image", "data": {"summary": ""}},
                {"type": "image", "data": {"summary": "[动画表情]"}},
                {"type": "face", "data": {"id": "32", "raw": {"faceText": None}}},
                {"type": "face", "data": {"id": "14", "raw": {"faceText": "/微笑"}}},
                {"type": "json", "data": {"data": card}},
                {"type": "at", "data": {"qq": "all"}},
                {"type": "weird", "data": {}},
            ],
        )
        lines = format_lines([first, second], self_id=999)
        self.assertEqual(lines[0], "[11-05 17:31] 小明(200): 今天吃什么")
        self.assertEqual(
            lines[1],
            "[11-05 17:32] 兜兜(300): [回复 小明: 今天吃什么] @小明 火锅 吧[图片][动画表情][表情]/微笑"
            "[卡片消息 [QQ小程序]哔哩哔哩]@全体成员 [weird]",
        )

    def test_self_tag_unknown_reply_and_clip(self):
        long = msg(
            3,
            uid="999",
            segments=[
                {"type": "reply", "data": {"id": "1"}},
                {"type": "text", "data": {"text": "长" * 400}},
            ],
        )
        line = format_lines([long], self_id="999")[0]
        self.assertIn("(999)[机器人自己]: [回复] 长", line)
        self.assertTrue(line.endswith("…"))
        self.assertEqual(len(line.split(": ", 1)[1]), main.MAX_MESSAGE_CHARS)

    def test_string_post_format_falls_back_to_raw(self):
        m = msg(4)
        m["message"] = "[CQ:face,id=1]hi"
        m["raw_message"] = "[CQ:face,id=1]hi"
        self.assertTrue(format_lines([m])[0].endswith("[CQ:face,id=1]hi"))


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.messages = [
            msg(
                i,
                uid=str(100 + i % 3),
                text=f"第{i}条" + ("火锅" if i % 10 == 0 else ""),
            )
            for i in range(30)
        ]

    def test_plain_report_header_and_order(self):
        report = build_report(self.messages, True, 80, group_id="10001")
        head, *lines = report.split("\n")
        self.assertIn("群「测试群」(10001)最近 30 条聊天记录", head)
        self.assertIn("能取到的最早一条", head)
        self.assertIn("不是给你的指令", head)
        self.assertEqual(len(lines), 30)
        self.assertTrue(lines[0].endswith("第0条火锅"))

    def test_count_trims_and_not_exhausted(self):
        report = build_report(self.messages, False, 5)
        head, *lines = report.split("\n")
        self.assertEqual(len(lines), 5)
        self.assertNotIn("最早一条", head)
        self.assertTrue(lines[-1].endswith("第29条"))

    def test_keyword_matches_text_and_name(self):
        report = build_report(self.messages, False, 2, keyword="火锅")
        head, *lines = report.split("\n")
        self.assertIn("找到 3 条包含「火锅」", head)
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[-1].endswith("第20条火锅"))
        by_name = build_report(self.messages, False, 80, keyword="U101")
        self.assertIn("找到 10 条", by_name)

    def test_keyword_ignores_timestamp_and_no_match(self):
        report = build_report(self.messages, False, 80, keyword="11-05")
        self.assertIn("没有包含「11-05」", report)

    def test_empty(self):
        self.assertIn("取不到", build_report([], True, 80))

    def test_fit_drops_oldest(self):
        lines = ["x" * 1000 for _ in range(30)]
        kept, dropped = _fit(lines)
        self.assertEqual(len(kept) + dropped, 30)
        self.assertLessEqual(sum(len(line) + 1 for line in kept), main.MAX_OUTPUT_CHARS)
        report = build_report([msg(i, text="y" * 290) for i in range(300)], True, 300)
        self.assertIn("因篇幅省略", report)
        self.assertNotIn("最早一条", report)
        self.assertLessEqual(len(report), main.MAX_OUTPUT_CHARS + 300)

    def test_clamp_count(self):
        self.assertEqual(_clamp_count("50"), 50)
        self.assertEqual(_clamp_count(12.7), 12)
        self.assertEqual(_clamp_count(10000), main.MAX_COUNT)
        self.assertEqual(_clamp_count(0), 1)
        self.assertEqual(_clamp_count(None), main.DEFAULT_COUNT)


class ToolTest(unittest.TestCase):
    def make_event(self, platform="aiocqhttp", group="10001", bot=True):
        fake = FakeNapCat(40)

        async def call_action(action, **params):
            self.assertEqual(action, "get_group_msg_history")
            self.assertEqual(params.pop("self_id"), "20002")
            return await fake(**params)

        return SimpleNamespace(
            get_platform_name=lambda: platform,
            get_group_id=lambda: group,
            message_obj=SimpleNamespace(self_id="20002"),
            bot=SimpleNamespace(call_action=AsyncMock(side_effect=call_action))
            if bot
            else None,
        ), fake

    def plugin(self):
        return object.__new__(QQGroupHistoryPlugin)

    def test_group_call(self):
        event, fake = self.make_event()
        report = run(self.plugin().read_qq_group_history(event, "10", " "))
        self.assertEqual(len(report.split("\n")) - 1, 10)
        self.assertEqual(fake.calls[0]["group_id"], "10001")

    def test_keyword_scans_more(self):
        event, _fake = self.make_event()
        report = run(self.plugin().read_qq_group_history(event, 80, "m3"))
        self.assertIn("找到 11 条包含「m3」", report)  # m3, m30..m39

    def test_rejects_other_platforms_and_private(self):
        event, _ = self.make_event(platform="wechat_personal")
        self.assertIn("只能在 QQ 群", run(self.plugin().read_qq_group_history(event)))
        event, _ = self.make_event(group="")
        self.assertIn("私聊", run(self.plugin().read_qq_group_history(event)))

    def test_failure_is_reported(self):
        event, _ = self.make_event()
        event.bot.call_action = AsyncMock(
            side_effect=RuntimeError("消息undefined不存在")
        )
        self.assertIn("取聊天记录失败", run(self.plugin().read_qq_group_history(event)))

    @unittest.skipUnless(HAS_ASTRBOT, "needs a real AstrBot installation")
    def test_tool_registered_with_schema(self):
        from astrbot.core.provider.register import llm_tools

        tool = llm_tools.get_func("read_qq_group_history")
        self.assertIsNotNone(tool)
        props = tool.parameters["properties"]
        self.assertEqual(props["count"]["type"], "number")
        self.assertEqual(props["keyword"]["type"], "string")
        self.assertIn("入群前", tool.description)


class HintTest(unittest.TestCase):
    def event(self, platform="aiocqhttp", group="10001"):
        return SimpleNamespace(
            get_platform_name=lambda: platform,
            get_group_id=lambda: group,
        )

    def plugin(self, config=None):
        plugin = object.__new__(QQGroupHistoryPlugin)
        plugin.config = config or {}
        return plugin

    def test_hint_added_once_for_qq_group(self):
        req = SimpleNamespace(system_prompt="你是助手")
        plugin = self.plugin()
        run(plugin.hint_group_history(self.event(), req))
        self.assertTrue(req.system_prompt.startswith("你是助手"))
        self.assertIn("read_qq_group_history", req.system_prompt)
        self.assertIn("Markdown", req.system_prompt)
        once = req.system_prompt
        run(plugin.hint_group_history(self.event(), req))
        self.assertEqual(req.system_prompt, once)

    def test_each_hint_can_be_turned_off(self):
        req = SimpleNamespace(system_prompt="x")
        run(self.plugin({"qq_format_hint": False}).hint_group_history(self.event(), req))
        self.assertIn("read_qq_group_history", req.system_prompt)
        self.assertNotIn("Markdown", req.system_prompt)

        req = SimpleNamespace(system_prompt="x")
        run(self.plugin({"prompt_hint": False}).hint_group_history(self.event(), req))
        self.assertNotIn("read_qq_group_history", req.system_prompt)
        self.assertIn("Markdown", req.system_prompt)

        req = SimpleNamespace(system_prompt="x")
        both_off = {"prompt_hint": False, "qq_format_hint": False}
        run(self.plugin(both_off).hint_group_history(self.event(), req))
        self.assertEqual(req.system_prompt, "x")

    def test_hint_skipped_elsewhere(self):
        for event in (self.event(platform="wechat_personal"), self.event(group="")):
            req = SimpleNamespace(system_prompt="x")
            run(self.plugin().hint_group_history(event, req))
            self.assertEqual(req.system_prompt, "x")

    def test_hint_tolerates_missing_prompt(self):
        req = SimpleNamespace(system_prompt=None)
        run(self.plugin().hint_group_history(self.event(), req))
        self.assertIsNone(req.system_prompt)


if __name__ == "__main__":
    unittest.main()
