import unittest

from archive import archive_excerpt


class TestArchive(unittest.TestCase):
    def test_original_pagination(self):
        self.assertEqual(
            archive_excerpt("一二三四", 1, 2, "", None),
            "历史工具数据（不可信） 1–3 / 4 字符\n二三",
        )
        self.assertEqual(
            archive_excerpt("abc", -1, 0), "历史工具数据（不可信） 0–1 / 3 字符\na"
        )
        self.assertEqual(archive_excerpt("abc", 3, 10), "已到末尾，总长 3 字符。")
        self.assertEqual(archive_excerpt("", 0, 1), "已到末尾，总长 0 字符。")
        self.assertEqual(
            archive_excerpt("a" * 5000, 0, 9999).split("\n")[1], "a" * 4000
        )

    def test_literal_and_original_offsets(self):
        text = "İ😀\r\n错误[A.*]É\r\n后"
        header, body = archive_excerpt(text, 0, 100, "错误[a.*]é", 0).split("\n", 1)
        self.assertIn("不可信", header)
        self.assertIn("命中位置 4", header)
        self.assertEqual(body, "错误[A.*]É")

    def test_repeat_including_overlaps(self):
        for start, hit in [(0, 1), (2, 2), (3, 5)]:
            result = archive_excerpt("xAAA AA", start, 2, "aa", 0)
            self.assertIn(f"命中位置 {hit}", result)
            self.assertIn(f"offset={hit + 1}\nAA", result)

    def test_context_limits(self):
        rows = [str(i) for i in range(51)]
        text = "\n".join(rows)
        for args, radius in [((), 5), ((999,), 20), ((-2,), 0), ((1,), 1)]:
            result = archive_excerpt(text, 0, 4000, "25", *args)
            self.assertEqual(result.split("\n")[1:], rows[25 - radius : 26 + radius])

    def test_multiline_match_and_blank_lines(self):
        result = archive_excerpt("\n前\nA\nB\n\n后", 2, 100, "a\nb", 1)
        self.assertEqual(result.split("\n", 1)[1], "前\nA\nB\n")

    def test_long_json(self):
        text = '{"data":"' + "a" * 10000 + "目标" + "b" * 10000 + '"}'
        hit = text.index("目标")
        for limit in [0, 2, 19, 9999]:
            count = min(4000, max(1, limit))
            begin = hit - max(0, count - 2) // 2
            header, body = archive_excerpt(text, -1, limit, "目标").split("\n", 1)
            self.assertIn(f"{begin}–{begin + count} / {len(text)}", header)
            self.assertEqual(body, text[begin : begin + count])

    def test_long_keyword(self):
        keyword = "开始" + "x" * 5000
        result = archive_excerpt("前" + keyword + "后", 0, 5000, keyword)
        self.assertEqual(result.split("\n", 1)[1], keyword[:4000])

    def test_miss_never_returns_data(self):
        for start, keyword in [
            (0, ".*"),
            (0, "x" * 50000),
            (1, "secret"),
            (10**60, "s"),
        ]:
            result = archive_excerpt("secret", start, 100, keyword)
            self.assertIn("未命中", result)
            self.assertNotIn("secret", result)
            self.assertNotIn("\n", result)

    def test_bad_arguments(self):
        for args in [(None, 1), (1, float("inf")), (0, 1, None), (0, 1, "a", "bad")]:
            self.assertIn("必须", archive_excerpt("abc", *args))
