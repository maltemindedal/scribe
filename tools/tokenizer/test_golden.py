"""Tests of the golden file format, the offline checker and the comparison.

    python3 tools/tokenizer/test_golden.py

Each test of the checker copies the committed files and changes one thing.
None of them needs llama.cpp or a model file.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import gen_golden
import golden_format as fmt

QWEN = "Qwen3-0.6B-Q8_0"
SMOL = "SmolLM2-135M-Instruct-Q8_0"


class Encoding(unittest.TestCase):
    def test_line_breaks_controls_and_trailing_space_stay_on_one_ascii_safe_line(self):
        text = "a \r\n\tb\x00\x1b\x7f\x85\u00a0\u2028 \n"
        literal = fmt.encode_text(text)
        self.assertEqual(json.loads(literal), text)
        self.assertEqual(literal, r'"a \r\n\tb\u0000\u001b\u007f\u0085\u00a0\u2028 \n"')

    def test_letters_stay_readable_and_marks_are_escaped(self):
        self.assertEqual(fmt.encode_text("å 日本 한"), '"å 日本 한"')
        self.assertEqual(fmt.encode_text("e\u0301"), r'"e\u0301"')
        self.assertEqual(fmt.encode_text("\U0001f323"), r'"\ud83c\udf23"')

    def test_golden_line_has_the_documented_shape(self):
        self.assertEqual(
            fmt.golden_line("hi", [1, 2], False, True),
            '{"text": "hi", "ids": [1, 2], "add_special": false, "parse_special": true}',
        )


class Sweep(unittest.TestCase):
    def test_every_scalar_value_of_planes_0_to_3_is_covered_once(self):
        points = [cp for block in fmt.sweep_blocks() for cp in block]
        self.assertEqual(points, [*range(0xD800), *range(0xE000, 0x40000)])

    def test_hash_is_fnv1a64_of_counted_little_endian_ids(self):
        # The published FNV-1a 64 test vectors for "" and "a".
        self.assertEqual(fmt.fnv1a64(b""), 0xCBF29CE484222325)
        self.assertEqual(fmt.fnv1a64(b"a"), 0xAF63DC4C8601EC8C)
        data = struct.pack("<5I", 2, 7, 8, 1, 9)
        self.assertEqual(fmt.hash_ids([[7, 8], [9]]), f"{fmt.fnv1a64(data):016x}")

    def test_hash_separates_one_text_from_the_next(self):
        self.assertNotEqual(fmt.hash_ids([[7, 8], [9]]), fmt.hash_ids([[7], [8, 9]]))


class Protocol(unittest.TestCase):
    def test_request_counts_bytes_and_keeps_nul(self):
        self.assertEqual(
            gen_golden.request("å\0", True, False), b"\x01" + struct.pack("<I", 3) + b"\xc3\xa5\x00"
        )

    def test_reply_must_answer_every_request(self):
        reply = b"pre=qwen2\n\n" + struct.pack("<3I", 2, 5, 6) + struct.pack("<I", 0)
        self.assertEqual(gen_golden.parse_reply(reply, 2), ({"pre": "qwen2"}, [[5, 6], []]))
        for bad in (reply[:-4], reply[:-1], reply + b"\0"):
            with self.assertRaises(fmt.GoldenError):
                gen_golden.parse_reply(bad, 2)


class Inputs(unittest.TestCase):
    """The generator refuses an input that is not the pinned one."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_another_unicode_table_is_refused(self):
        with self.assertRaisesRegex(fmt.GoldenError, "Unicode"):
            gen_golden.check_unicode_table(b"another table")

    def test_llama_tokenize_is_compared_on_the_decoded_texts(self):
        corpus = fmt.read_corpus(fmt.GOLDEN / fmt.CORPUS)
        joined = gen_golden.joined_corpus(corpus)
        for text in ("a\0b", "\U0001f323", "cafe\u0301", "trailing   ", "\r\nboth\r\n", "\x1b[31m"):
            self.assertIn(text, joined)

    def test_another_model_file_is_refused(self):
        with mock.patch.object(gen_golden, "MODELS", self.dir):
            with self.assertRaisesRegex(fmt.GoldenError, "models fetch"):
                gen_golden.verified_model(QWEN)
            (self.dir / f"{QWEN}.gguf").write_bytes(b"GGUF")
            with self.assertRaisesRegex(fmt.GoldenError, "not the file pinned"):
                gen_golden.verified_model(QWEN)

    def test_a_committed_token_sequence_must_start_the_ids(self):
        file = self.dir / "m-3.txt"
        file.write_text("5 6 7\n", encoding="utf-8")
        self.assertEqual(gen_golden.check_sequences("m", self.dir, [5, 6, 7, 8]), ["m-3.txt"])
        for ids in ([5, 6, 9, 8], [5, 6]):
            with self.assertRaisesRegex(fmt.GoldenError, "m-3.txt"):
                gen_golden.check_sequences("m", self.dir, ids)
        file.write_text("5 6\n", encoding="utf-8")
        with self.assertRaisesRegex(fmt.GoldenError, "first 3 ids"):
            gen_golden.check_sequences("m", self.dir, [5, 6, 7, 8])


class Committed(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name) / "tokenizer"
        shutil.copytree(fmt.GOLDEN, self.dir)

    def edit(self, name, old, new):
        path = self.dir / name
        data = path.read_bytes()
        self.assertIn(old, data)
        path.write_bytes(data.replace(old, new, 1))

    def seal(self, stem=QWEN):
        """Record the current file hashes, so that only the rule under test is left to fail."""
        path = self.dir / f"{stem}.meta.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        for name in meta["sha256"]:
            meta["sha256"][name] = hashlib.sha256((self.dir / name).read_bytes()).hexdigest()
        path.write_text(fmt.render_meta(meta), encoding="utf-8")

    def set_meta(self, group, key, value, stem=QWEN):
        path = self.dir / f"{stem}.meta.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta[group][key] = value
        path.write_text(fmt.render_meta(meta), encoding="utf-8")

    def assert_problem(self, pattern):
        problems = fmt.validate(self.dir)
        self.assertRegex("\n".join(problems), pattern)

    def test_the_committed_files_are_valid(self):
        self.assertEqual(fmt.validate(self.dir), [])

    # What the issue asks for: one changed id, sweep hash or corpus line.

    def test_one_changed_id_fails(self):
        self.edit(f"{QWEN}.jsonl", b'"ids": [', b'"ids": [1')
        self.assert_problem(rf"{QWEN}\.jsonl: SHA-256")

    def test_one_changed_sweep_hash_fails(self):
        path = self.dir / f"{SMOL}.sweep.txt"
        text = path.read_text(encoding="utf-8")
        last = text[-2]
        path.write_text(text[:-2] + ("0" if last != "0" else "1") + "\n", encoding="utf-8")
        self.assert_problem(rf"{SMOL}\.sweep\.txt: SHA-256")

    def test_one_changed_corpus_line_fails(self):
        self.edit("corpus.jsonl", b'"text": "', b'"text": "x')
        self.assert_problem(r"corpus\.jsonl: SHA-256")
        for stem in (QWEN, SMOL):
            self.seal(stem)
        self.assert_problem(rf"{QWEN}\.jsonl:1: .*corpus")

    def test_comparison_names_the_first_changed_line(self):
        fresh = {p.name: p.read_bytes() for p in self.dir.iterdir()}
        self.assertEqual(gen_golden.compare(self.dir, fresh), [])
        for name, line in ((f"{QWEN}.jsonl", 3), (f"{QWEN}.sweep.txt", 5), ("corpus.jsonl", 2)):
            lines = fresh[name].split(b"\n")
            lines[line - 1] = lines[line - 1].replace(lines[line - 1][-3:], b"?", 1)
            (self.dir / name).write_bytes(b"\n".join(lines))
            self.assertRegex(gen_golden.compare(self.dir, fresh)[0], rf"{name}:{line}: ")
            (self.dir / name).write_bytes(fresh[name])

    def test_comparison_reports_a_missing_and_a_shortened_file(self):
        name = f"{QWEN}.jsonl"
        fresh = {name: (self.dir / name).read_bytes()}
        count = fresh[name].count(b"\n")
        (self.dir / name).write_bytes(fresh[name].rsplit(b"\n", 2)[0] + b"\n")
        self.assertRegex(gen_golden.compare(self.dir, fresh)[0], rf"{name}:{count}: ")
        (self.dir / name).write_bytes(fresh[name][:-1])
        self.assertRegex(gen_golden.compare(self.dir, fresh)[0], "end of file")
        (self.dir / name).unlink()
        self.assertRegex(gen_golden.compare(self.dir, fresh)[0], "missing")

    # Everything below seals the hashes, so the hash check cannot hide the rule.

    def test_a_missing_record_fails(self):
        path = self.dir / f"{QWEN}.jsonl"
        path.write_bytes(path.read_bytes().split(b"\n", 1)[1])
        self.seal()
        self.assert_problem(rf"{QWEN}\.jsonl: .* lines")

    def test_an_id_outside_the_vocabulary_fails(self):
        self.edit(f"{QWEN}.jsonl", b'"ids": [', b'"ids": [151936, ')
        self.seal()
        self.assert_problem(r"jsonl:1: .*151936")

    def test_a_known_golden_cannot_be_replaced(self):
        self.edit(f"{QWEN}.jsonl", b"[9707, 11, 1879, 0]", b"[9707, 11, 1879, 1]")
        self.seal()
        self.assert_problem("Hello, world!")

    def test_a_missing_sweep_block_fails(self):
        path = self.dir / f"{QWEN}.sweep.txt"
        path.write_bytes(path.read_bytes().split(b"\n", 1)[1])
        self.seal()
        self.assert_problem(r"sweep\.txt: .*blocks")

    def test_a_malformed_sweep_hash_fails(self):
        path = self.dir / f"{QWEN}.sweep.txt"
        path.write_bytes(path.read_bytes()[:-2] + b"g\n")
        self.seal()
        self.assert_problem(r"sweep\.txt:1016: ")

    def test_a_line_that_is_not_canonical_names_the_canonical_one(self):
        self.edit("corpus.jsonl", b'"text": "Hello, world!"', b'"text": "Hello, w\\u006frld!"')
        for stem in (QWEN, SMOL):
            self.seal(stem)
        self.assert_problem(r'corpus\.jsonl:\d+: write .*"Hello, world!"')

    def test_a_duplicate_corpus_text_fails(self):
        path = self.dir / "corpus.jsonl"
        first = path.read_bytes().split(b"\n", 1)[0]
        path.write_bytes(first + b"\n" + path.read_bytes())
        self.assert_problem(r"corpus\.jsonl:2: .*line 1")

    def test_an_unknown_category_fails(self):
        self.edit("corpus.jsonl", b'"category": "digits"', b'"category": "digit"')
        self.assert_problem(r"corpus\.jsonl:\d+: unknown category 'digit'")

    def test_too_few_lines_fail(self):
        path = self.dir / "corpus.jsonl"
        path.write_bytes(b"".join(path.read_bytes().splitlines(True)[-499:]))
        self.assert_problem("499 lines, at least 500")

    def test_a_missing_final_line_feed_fails(self):
        path = self.dir / f"{QWEN}.sweep.txt"
        path.write_bytes(path.read_bytes()[:-1])
        self.seal()
        self.assert_problem("the last line has no LF")

    def test_a_boolean_is_not_an_id(self):
        self.edit(f"{QWEN}.jsonl", b'"ids": [', b'"ids": [true, ')
        self.seal()
        self.assert_problem(r"jsonl:1: ids is not a list of integers")

    def test_metadata_in_another_form_fails(self):
        self.edit(f"{QWEN}.meta.json", b"  ", b"\t")
        self.assert_problem(rf"{QWEN}\.meta\.json: not in the form")

    def test_a_missing_category_fails(self):
        path = self.dir / "corpus.jsonl"
        kept = [l for l in path.read_bytes().splitlines(True) if b'"category": "unassigned"' not in l]
        path.write_bytes(b"".join(kept))
        self.assert_problem("no line of category unassigned")

    def test_carriage_returns_from_a_checkout_fail(self):
        path = self.dir / "corpus.jsonl"
        path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
        self.assert_problem(r"corpus\.jsonl: SHA-256")

    def test_another_oracle_commit_fails(self):
        self.set_meta("oracle", "commit", "0" * 40)
        self.assert_problem(r"oracle\.commit")

    def test_another_model_digest_fails(self):
        self.set_meta("model", "sha256", "0" * 64)
        self.assert_problem(r"model\.sha256")

    def test_every_field_of_the_metadata_is_pinned(self):
        path = self.dir / f"{QWEN}.meta.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        changed = {group: dict.fromkeys(fields, "changed") for group, fields in meta.items()}
        path.write_text(fmt.render_meta(changed), encoding="utf-8")
        problems = "\n".join(fmt.validate(self.dir))
        for group, fields in meta.items():
            for key in fields:
                with self.subTest(field=f"{group}.{key}"):
                    self.assertIn(f"{key}: SHA-256" if group == "sha256" else f"{group}.{key} ", problems)

    def test_an_unknown_metadata_field_fails(self):
        self.set_meta("oracle", "note", "x")
        self.assert_problem("not in the form")

    def test_a_licensed_model_that_is_not_listed_fails(self):
        for path in list(self.dir.glob(f"{QWEN}.*")):
            shutil.copy(path, self.dir / path.name.replace(QWEN, "Qwen3-0.6B-bf16"))
        self.assert_problem("Qwen3-0.6B-bf16: not in COMMITTED")

    def test_a_missing_model_fails(self):
        for path in self.dir.glob(f"{SMOL}.*"):
            path.unlink()
        self.assert_problem(rf"{SMOL}\.meta\.json: missing")

    def test_goldens_of_a_model_without_a_licence_fail(self):
        for path in list(self.dir.glob(f"{QWEN}.*")):
            shutil.copy(path, self.dir / path.name.replace(QWEN, "stories15M-q8_0"))
        self.assert_problem(r"stories15M-q8_0.*#91")

    def test_an_unknown_file_fails(self):
        (self.dir / "notes.txt").write_text("x", encoding="utf-8")
        self.assert_problem("notes.txt: ")


if __name__ == "__main__":
    unittest.main()
