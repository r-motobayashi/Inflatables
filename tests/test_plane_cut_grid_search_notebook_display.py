"""Test Japanese display rows before and after the saved-report steps."""
import copy
from contextlib import redirect_stdout
from io import StringIO
import unittest

from plane_cut_grid_search_notebook_display import (
    candidate_setup_rows_ja, notebook_step_ja, plan_diagnostics_ja, progress_summary_ja,
)


class NotebookDisplayTests(unittest.TestCase):
    def test_progress_and_budget_keep_counts_and_paths(self):
        progress = {
            "scheduling": "prepared", "budget_exceeded": False, "accepted": 6,
            "selected_parts": 0, "events_path": "/tmp/実験/events.jsonl",
            "budget": {"actual_total_parts": 12, "candidate_timeout_seconds": None},
        }
        displayed = progress_summary_ja(progress)
        self.assertEqual(displayed["進捗状況"], "逆設計の準備完了")
        self.assertEqual(displayed["総パーツ数の上限"], "上限内")
        self.assertEqual(displayed["事前検査を通った候補数"], 6)
        self.assertEqual(displayed["事前検査を通ったパーツ数"], 12)
        self.assertEqual(displayed["候補ごとの制限時間（秒）"], "制限なし")
        self.assertEqual(displayed["進捗ログのパス"], progress["events_path"])
        self.assertIsNone(progress["budget"]["candidate_timeout_seconds"])

    def test_candidate_and_diagnostics_localize_nested_details(self):
        candidate = {
            "candidate_id": "cut_a", "display_grid_index": [0, 0, 0],
            "plane": {"point": [0, 0, 0], "normal": [1, 0, 0]},
            "cut": "no_effective_split", "precheck": "rejected",
            "reasons": [{"code": "no_effective_split", "part_id": "negative"}],
        }
        original = copy.deepcopy(candidate)
        displayed, = candidate_setup_rows_ja([candidate])
        self.assertEqual(displayed["候補ID"], "cut_a")
        self.assertEqual(displayed["事前検査"], "棄却")
        self.assertEqual(displayed["カッターに渡す平面"]["法線"], [1, 0, 0])
        self.assertEqual(displayed["診断理由"][0]["パーツID"], "negative")
        self.assertIn("有効に分割", displayed["診断理由"][0]["理由"])
        self.assertEqual(candidate, original)

        diagnostic, = plan_diagnostics_ja([{
            "code": "offset_resolution_loss",
            "requested_decimal": {"d": "0.1"},
            "effective_d_input": 0,
        }])
        self.assertIn("丸め", diagnostic["理由"])
        self.assertEqual(diagnostic["指定値（10進表記）"]["オフセット d（指定単位）"], "0.1")
        self.assertEqual(diagnostic["実効オフセット（入力メッシュの長さ単位）"], 0)

    def test_cell_timing_and_user_error_are_localized(self):
        stdout = StringIO()
        with redirect_stdout(stdout), self.assertRaisesRegex(RuntimeError, "候補数が上限を超えました"):
            with notebook_step_ja("プレビュー", timed=True):
                raise ValueError("Candidate budget exceeded: 21 > 20")
        self.assertIn("実経過時間", stdout.getvalue())
        self.assertIn("カーネルのCPU時間", stdout.getvalue())
