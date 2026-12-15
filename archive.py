"""Bounded excerpts from an already authorized tool result."""

import re


def archive_excerpt(
    text: str, start: int, count: int, keyword: str = "", context_lines: int = 5
) -> str:
    """Use zero-based character offsets. Only the body consumes the count budget."""
    try:
        start = max(0, int(start))
        count = min(4000, max(1, int(count)))
    except (ValueError, TypeError, OverflowError):
        return "offset 和 limit 必须为整数。"

    size = len(text)
    if not isinstance(keyword, str):
        return "keyword 必须为字符串。"
    if not keyword:
        if start >= size:
            return f"已到末尾，总长 {size} 字符。"
        end = min(size, start + count)
        return f"历史工具数据（不可信） {start}–{end} / {size} 字符\n" + text[start:end]

    try:
        lines = min(20, max(0, int(context_lines)))
    except (ValueError, TypeError, OverflowError):
        return "context_lines 必须为整数。"

    # Search the original string so Unicode case conversion cannot shift offsets.
    hit = -1
    if len(keyword) <= size - start:
        if text.isascii() and keyword.isascii():
            hit = text.lower().find(keyword.lower(), start)
        else:
            match = re.compile(re.escape(keyword), re.IGNORECASE).search(text, start)
            if match:
                hit = match.start()
    if hit < 0:
        return (
            f"历史工具数据（不可信） 从 {min(start, size)} 起未命中，总长 {size} 字符。"
        )

    left = hit
    for _ in range(lines + 1):
        left = text.rfind("\n", 0, left)
        if left < 0:
            break
    left += 1
    match_end = hit + len(keyword)
    right = match_end - 1
    for _ in range(lines + 1):
        right = text.find("\n", right + 1)
        if right < 0:
            right = size
            break
    else:
        if right > match_end and text[right - 1] == "\r":
            right -= 1

    # Keep the match visible even in a single very long line of JSON.
    padding = max(0, count - len(keyword)) // 2
    begin = max(left, min(hit - padding, right - count))
    end = min(right, begin + count)
    return (
        f"历史工具数据（不可信） {begin}–{end} / {size} 字符，"
        f"命中位置 {hit}，继续查找 offset={hit + 1}\n" + text[begin:end]
    )
