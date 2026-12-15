"""Deterministic text-only projections. No model, file reads, or tool execution."""

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from fnmatch import fnmatchcase

from astrbot.core.agent.context.token_counter import EstimateTokenCounter

_counter = EstimateTokenCounter()
_ALERT = re.compile(
    r"error|exception|failed|failure|passed|warning|exit[ _-]?code|returncode|traceback|错误|失败|警告|退出码",
    re.IGNORECASE,
)
_HEADING = re.compile(r"^#{1,5}\s")
_URL = re.compile(r"""https?://[^\s<>"']+""", re.IGNORECASE)
_HEADER = "[精简 ref="


def digest(*parts):
    h = hashlib.sha256()
    for val in parts:
        data = val.encode("utf-8")
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)
    return h.hexdigest()


def get(m, key, default=None):
    return m.get(key, default) if isinstance(m, dict) else getattr(m, key, default)


def size(text):
    return _counter._estimate_tokens(text)


def _compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _escaped_size(text):
    return size(_compact(text))


def clip(text, budget, *, tail=False, measure=size):
    if measure(text) <= budget:
        return text
    l, h = 0, len(text)
    while l < h:
        mid = (l + h + 1) // 2
        if measure(text[-mid:] if tail else text[:mid]) <= budget - 2:
            l = mid
        else:
            h = mid - 1
    boundary = len(text) - l if tail else l
    for url in _URL.finditer(text):
        if url.start() < boundary < url.end():
            l = len(text) - url.end() if tail else url.start()
            break
    return ("…" + text[-l:] if tail else text[:l] + "…") if l else ""


def _search_preview(data, budget):
    rows = data.get("results") if isinstance(data, dict) else None
    fields = ("index", "title", "url", "snippet")
    if (
        not isinstance(rows, list)
        or not rows
        or not all(
            isinstance(r, dict) and all(isinstance(r.get(k), str) for k in fields)
            for r in rows
        )
    ):
        return None

    # Keep original citation IDs. Drop a URL entirely if it cannot fit.
    lines = []
    for row in rows:
        title = clip(row["title"], 40, measure=_escaped_size)
        line = f"[{row['index']}] {title} {row['url']}"
        if _escaped_size("\n".join(lines + [line])) > budget - 12:
            title = clip(row["title"], 26, measure=_escaped_size)
            line = f"[{row['index']}] {title}"
        if _escaped_size("\n".join(lines + [line])) > budget - 12:
            break
        lines.append(line)
    if not lines:
        return None
    shown = min(len(lines), 2)
    if len(rows) > len(lines):
        lines.append(f"另有 {len(rows) - len(lines)} 项")
    room = (budget - _escaped_size("\n".join(lines)) - 5) // shown
    if room >= 12:
        for j in range(shown):
            lines[j] += " " + clip(rows[j]["snippet"], room, measure=_escaped_size)
    return "\n".join(lines)


def _diagnostic_lines(value):
    # Inspect decoded lines even when all console output is in one JSON string.
    if isinstance(value, dict):
        for key, item in value.items():
            if _ALERT.search(key) and not isinstance(item, (dict, list)):
                yield f"{key}: {item}"
            yield from _diagnostic_lines(item)
    elif isinstance(value, list):
        for item in value:
            yield from _diagnostic_lines(item)
    elif isinstance(value, str):
        for line in value.splitlines():
            if _ALERT.search(line):
                yield line.strip()


def shorten(name, text, ref, cap):
    if not text or text.startswith(_HEADER) or size(text) <= cap:
        return None

    data = None
    if text.lstrip().startswith(("{", "[")):
        try:
            # A valid integer may exceed Python's decimal-to-int digit limit.
            data = json.loads(text, parse_int=Decimal)
        except ValueError:
            pass
        except RecursionError:
            return None
    if isinstance(data, dict) and data.get("_pruned") is True:
        return None

    if data is not None:
        wrapper = {
            "_pruned": True,
            "ref": ref,
            "original_chars": len(text),
            "hint": "原文可用 read_tool_archive 查询",
            "preview": "",
        }
        budget = cap - size(_compact(wrapper)) - 6
        measure = _escaped_size
    else:
        header = f"{_HEADER}{ref} · 原文可用 read_tool_archive 查询]\n"
        budget = cap - size(header) - 6
        measure = size
    if budget <= 0:
        return None

    if name.startswith("web_search_"):
        body = _search_preview(data, budget)
    elif data is None and name == "tavily_extract_web_page":
        url, sep, raw = text.partition("\nContent: ")
        if not sep or not url.startswith("URL: ") or size(url) > budget // 2:
            return None
        heads = [clip(s.strip(), 45) for s in raw.splitlines() if _HEADING.match(s)]
        outline = clip(" | ".join(dict.fromkeys(heads)), budget // 3)
        body = (
            url
            + "\n"
            + outline
            + "\n"
            + clip(raw, budget - size(url) - size(outline) - 2)
        )
    else:
        important = {}
        if name in {
            "astrbot_execute_shell",
            "astrbot_execute_python",
            "astrbot_grep_tool",
        }:
            for line in _diagnostic_lines(data if data is not None else text):
                important[clip(line, 84, measure=measure)] = None
                if len(important) >= 8:
                    break
        mid = clip("\n".join(important), budget // 3, measure=measure)
        room = budget - measure(mid) - 4
        body = "\n".join(
            x
            for x in (
                clip(text, room * 3 // 5, measure=measure),
                mid,
                clip(text, room * 2 // 5, tail=True, measure=measure),
            )
            if x
        )
    if not body:
        return None
    if data is not None:
        wrapper["preview"] = body
        short = _compact(wrapper)
    else:
        short = header + body
    if size(short) > cap or size(short) >= size(text) or len(short) >= len(text):
        return None
    return short


@dataclass
class Plan:
    edits: dict
    total: int
    before: int
    after: int
    count: int
    chars_saved: int
    originals: dict | None = None

    def bind(self, messages):
        # Only actual old message instances are eligible. Some providers reuse
        # tool names as IDs, including in subsequent steps of this request.
        self.originals = {
            id(m): m
            for m in messages
            if get(m, "role") == "tool" and get(m, "tool_call_id") in self.edits
        }

    def apply(self, messages):
        if not self.edits:
            return messages
        # 保留消息顺序和工具调用配对。仅为命中的旧工具文本创建副本，
        # 不写入 req.contexts 或运行时历史，不拼接时间戳等每轮变化的内容。
        output = list(messages)
        for i, m in enumerate(messages):
            if self.originals is not None and self.originals.get(id(m)) is not m:
                continue
            if get(m, "role") != "tool":
                continue
            call_id = get(m, "tool_call_id")
            text = get(m, "content")
            if not isinstance(text, str) or call_id not in self.edits:
                continue
            fingerprint, replacement = self.edits[call_id]
            if digest(text) != fingerprint:
                continue
            output[i] = (
                {**m, "content": replacement}
                if isinstance(m, dict)
                else m.model_copy(update={"content": replacement})
            )
        return output


def candidates(messages, keep):
    """Yield paired text results in settled historical rounds only."""
    rounds = []
    counts = Counter()
    for m in messages:
        if get(m, "role") == "user" and not get(m, "_turn_continuation"):
            rounds.append([])
        if rounds:
            rounds[-1].append(m)
        for tc in get(m, "tool_calls") or []:
            counts[get(tc, "id")] += 1
    complete = [
        r
        for r in rounds
        if get(r[-1], "role") == "assistant"
        and not get(r[-1], "tool_calls")
        and get(r[-1], "content")
    ]
    for rnd in complete[:-keep] if keep else complete:
        calls = {}
        for m in rnd:
            if get(m, "role") == "assistant":
                calls = {
                    get(c, "id"): get(get(c, "function"), "name")
                    for c in get(m, "tool_calls") or []
                }
            elif get(m, "role") == "tool":
                key, text = get(m, "tool_call_id"), get(m, "content")
                name = calls.pop(key, None)
                if (
                    name
                    and key
                    and counts[key] == 1
                    and isinstance(text, str)
                    and not get(m, "_no_save")
                    and not text.startswith(_HEADER)
                ):
                    yield key, name, text


def plan(messages, scope, keep, cap, approved=None, *, exclude=(), include=()):
    tools = [
        m
        for m in messages
        if get(m, "role") == "tool" and isinstance(get(m, "content"), str)
    ]
    before = sum(size(get(m, "content")) for m in tools)
    saved = chars = 0
    edits = {}
    refs = set()
    for key, name, text in candidates(messages, keep):
        if any(fnmatchcase(name, pattern) for pattern in exclude):
            continue
        if include and not any(fnmatchcase(name, pattern) for pattern in include):
            continue
        # 同一会话、调用、工具名和原文生成同一个引用，重启后仍可匹配。
        # approved 为空集表示没有授权，只有显式更新时才允许传入 None 选取全部候选。
        ref = digest(scope, key, name, text)[:20]
        if approved is not None and ref not in approved:
            continue
        compact = shorten(name, text, ref, cap)
        if compact:
            edits[key] = (digest(text), compact)
            refs.add(ref)
            saved += size(text) - size(compact)
            chars += len(text) - len(compact)
    return Plan(edits, len(tools), before, before - saved, len(edits), chars), refs
