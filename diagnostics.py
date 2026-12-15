"""Read-only cache diagnostics for the current conversation branch."""


def usage_summary(events, leaf):
    selected = False
    samples = total = cached = 0
    model = None
    for event in events:
        if not selected:
            if not leaf or event.event_id != leaf:
                continue
            selected = True
        if event.type == "context.rebased":
            break
        data = event.payload or {}
        if event.type == "turn.started":
            leaf = data.get("base_leaf_event_id")
            selected = False
            continue
        if (
            event.type != "message.appended"
            or (data.get("message") or {}).get("role") != "assistant"
        ):
            continue
        usage = data.get("usage") or {}
        n, c = usage.get("input_tokens"), usage.get("cached_input_tokens")
        if type(n) is not int or n <= 0:
            continue
        if samples and data.get("model") != model:
            break
        if type(c) is not int or not 0 <= c <= n:
            break
        model = data.get("model")
        total += n
        cached += c
        samples += 1
        if samples == 10:
            break
    if not total:
        return "缓存输入占比未知 · 暂无可用上报"
    return (
        f"近期缓存输入占比 {cached / total:.1%} · 最近 {samples} 次上报（按输入量加权）"
    )


async def cache_report(db, cid, revision):
    try:
        events = await db.conversation_store.events(
            cid,
            before_seq=revision.head_seq + 1,
            limit=100,
            descending=True,
            max_bytes=4 * 1024 * 1024,
        )
        return usage_summary(events, revision.leaf_event_id)
    except Exception:  # noqa: BLE001 - optional telemetry must not break a preview
        return "缓存输入占比未知 · 无法读取用量记录"


def config_hints(cfg):
    # AstrBot 4.30 stores this under agent, older profiles may use agent_runner.
    agent = cfg.get("agent", cfg.get("agent_runner")) or {}
    runner = agent.get("config") or {}
    compression = runner.get("compression") or {}
    if (
        int(compression.get("max_turns", -1)) > 0
        and int(compression.get("trim_turns", 1)) == 1
    ):
        return "\n提示 · 宿主按轮截断达到上限后，每次删一轮可能影响前缀缓存。"
    return ""
