"""Tests of the character table generator, on a small table of its own.

    python3 tools/tokenizer/test_gen_unicode.py

They need no llama.cpp. Each refusal changes one thing in a table that is
accepted.
"""

from __future__ import annotations

import unittest

import gen_unicode
from golden_format import GoldenError

TABLE = """
const std::initializer_list<std::pair<uint32_t, uint16_t>> unicode_ranges_flags = {  // start, flags
{0x000000, 0x0080},
{0x000020, 0x0008},
{0x000021, 0x0020},
{0x000030, 0x0002},
{0x00003A, 0x0040},
{0x000041, 0x0004},
{0x00005B, 0x0001},
{0x000300, 0x0010},
{0x000370, 0x0001},
{0x110000, 0x0000},
};

const std::unordered_set<uint32_t> unicode_set_whitespace = {
0x000020,
0x000085,
};

const std::initializer_list<std::pair<uint32_t, uint32_t>> unicode_map_lowercase = {
{0x000041, 0x000061},
{0x000053, 0x000073},
{0x00212A, 0x00006B},
};
"""


class Ranges(unittest.TestCase):
    def test_flags_become_the_five_classes_and_equal_neighbours_are_joined(self):
        self.assertEqual(
            gen_unicode.class_ranges(TABLE),
            [
                (0x00, "O"),
                (0x20, "S"),
                (0x21, "O"),  # punctuation
                (0x30, "N"),
                (0x3A, "O"),  # symbols
                (0x41, "L"),
                (0x5B, "O"),  # unassigned, with U+0085 cut out of it
                (0x85, "S"),
                (0x86, "O"),
                (0x300, "M"),
                (0x370, "O"),
            ],
        )

    def refuses(self, old: str, new: str, message: str) -> None:
        self.assertEqual(TABLE.count(old), 1)
        with self.assertRaisesRegex(GoldenError, message):
            gen_unicode.class_ranges(TABLE.replace(old, new))

    def test_a_flag_that_is_not_one_category_is_refused(self):
        self.refuses("{0x000300, 0x0010}", "{0x000300, 0x0014}", "U\\+0300")

    def test_a_code_point_without_a_flag_is_refused(self):
        # llama.cpp would cut such a code point off as a piece of its own.
        self.refuses("{0x000370, 0x0001}", "{0x000370, 0x0000}", "U\\+0370")

    def test_a_table_that_does_not_cover_every_code_point_is_refused(self):
        self.refuses("{0x000000, 0x0080}", "{0x000001, 0x0080}", "start")
        self.refuses("{0x110000, 0x0000}", "{0x10FFFF, 0x0000}", "end")
        self.refuses("{0x000030, 0x0002}", "{0x000020, 0x0002}", "order")

    def test_another_character_that_folds_to_a_contraction_is_refused(self):
        self.refuses("{0x00212A, 0x00006B}", "{0x00017F, 0x000073}", "U\\+017F")


class Rendering(unittest.TestCase):
    def test_the_file_names_its_source_and_carries_the_licence(self):
        text = gen_unicode.render([(0, "O"), (0x41, "L")], "abc123", "MIT License\n\nCopyright X\n")
        self.assertIn("abc123", text)
        self.assertIn("// MIT License\n//\n// Copyright X\n", text)
        self.assertIn("(0x0, O), (0x41, L),", text)
        self.assertLessEqual(max(map(len, text.split("\n"))), 100)


if __name__ == "__main__":
    unittest.main()
