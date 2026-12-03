"""Japanese labels for saved report tables without changing report data."""
import copy
import unittest

from plane_cut_grid_search_report_display import report_tables_ja
from plane_cut_grid_search_visualization import ranking_rows


def _report():
    group_id = "group-0123"
    candidate = {
        "comparison_group": group_id,
        "display_grid": {"phi_deg": 0, "psi_deg": 45, "d": 0, "d_input": 0, "d_over_L_input": 0},
        "K": 2, "precheck": "accepted", "execution": {"status": "returned"},
    }
    return {
        "groups": [{
            "group_id": group_id, "candidate_ids": ["cut_complete", "cut_partial"],
            "observed_best_candidate_id": "cut_complete", "verified_best_candidate_id": None,
            "verified_best_reason": (
                "No candidate satisfies complete geometry, equilibrium, coverage and explicit design convergence policy"
            ),
        }],
        "rows": [
            {
                **candidate, "candidate_id": "cut_complete", "normalized_rms": 0.00683,
                "observed_eligible": True, "observed_rank": 1,
                "verified_eligible": False, "verified_rank": None,
                "result_path": "/tmp/逆設計/candidate_result.json",
                "final_equilibrium": "success", "optimization_quality": "nonconverged",
                "fabrication_complete": True,
                "parts": [{
                    "part_id": "positive",
                    "record": {"status": "completed", "fabrication": {"status": "completed"}},
                    "quality": {"last_regularized_success": False, "optimization_quality": "nonconverged",
                                "design_optimization": [{"message": "STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT"}]},
                }],
            },
            {
                **candidate, "candidate_id": "cut_partial", "normalized_rms": 0.01,
                "observed_eligible": False, "observed_rank": None,
                "verified_eligible": False, "verified_rank": None,
                "evaluated_ids": ["negative"], "coverage_input": 0.5,
                "fabrication_complete": False,
                "reasons": ["coverage_incomplete_or_unknown", "Custom solver reason <detail>"],
                "fabrication_reasons": [{
                    "part_id": "positive", "stage": "fabrication", "code": "part_not_selected",
                    "message": "The report has no adopted design for this part",
                    "file": "design.opt.wall_boundaries.svg",
                }],
            },
        ],
        "reference_rows": [{
            "candidate_id": "saved_001", "comparison_group": "old-group", "label": "old run",
            "source_run": "/tmp/reference/run_01", "observed_rank": None, "verified_rank": None,
            "reasons": ["legacy_unverified_conditions"],
        }],
    }


class JapaneseReportTablesTests(unittest.TestCase):
    def test_localizes_headers_and_preserves_identifiers_and_unsupplied_ranks(self):
        report = _report()
        groups, rows, references = report_tables_ja(report)

        self.assertEqual(len(groups), len(report["groups"]))
        self.assertEqual(len(rows), len(report["rows"]))
        self.assertEqual(len(references), len(report["reference_rows"]))
        self.assertEqual(len(rows[0]), len(ranking_rows(report)[0]))
        self.assertEqual(groups[0]["グループID"], "group-0123")
        self.assertEqual(groups[0]["所属候補ID"], ["cut_complete", "cut_partial"])
        self.assertEqual(groups[0]["暫定1位の候補ID"], "cut_complete")
        self.assertIsNone(groups[0]["検証済み1位の候補ID"])
        self.assertNotIn("No candidate", groups[0]["検証済み1位がない理由"])
        self.assertEqual(rows[0]["比較グループID"], "group-0123")
        self.assertEqual(rows[0]["候補ID"], "cut_complete")
        self.assertEqual(rows[0]["結果JSONのパス"], "/tmp/逆設計/candidate_result.json")
        self.assertEqual(rows[0]["暫定順位（Observed）"], 1)
        self.assertIsNone(rows[0]["検証済み順位（Verified）"])
        self.assertEqual(rows[0]["正規化 RMS"], 0.00683)
        self.assertEqual(rows[0]["暫定順位の対象"], "対象")
        self.assertEqual(rows[0]["検証済み順位の対象"], "対象外")
        self.assertEqual(references[0]["候補ID"], "saved_001")
        self.assertEqual(references[0]["ラベル"], "old run")
        self.assertEqual(references[0]["保存済みrunのパス"], "/tmp/reference/run_01")

    def test_localizes_statuses_and_reasons_with_original_diagnostic_fallback(self):
        _, (complete, partial), _ = report_tables_ja(_report())

        self.assertEqual(complete["状態"], "平面展開の失敗記録あり")
        self.assertNotEqual(complete["実行状態"], "returned")
        self.assertEqual(complete["問題が記録された段階"], ["平面展開（正則化あり）"])
        self.assertEqual(complete["パーツ別の設計収束"], {"positive": "未収束"})
        self.assertTrue(any("反復回数の上限" in reason for reason in complete["診断理由"]))
        self.assertIsNone(partial["正規化 RMS"])
        self.assertEqual(partial["参考 RMS（部分評価）"], 0.01)
        self.assertIn("評価範囲が不足、または未確認です", partial["診断理由"])
        self.assertIn("Custom solver reason <detail>", partial["診断理由"])

        fabrication, = partial["製作出力の診断"]
        self.assertEqual(fabrication["パーツID"], "positive")
        self.assertEqual(fabrication["ファイル"], "design.opt.wall_boundaries.svg")
        self.assertNotEqual(fabrication["理由"], "part_not_selected")
        self.assertNotEqual(fabrication["詳細"], "The report has no adopted design for this part")

    def test_display_does_not_mutate_report_or_ranking_contract(self):
        report = _report()
        original = copy.deepcopy(report)
        before = ranking_rows(report)

        report_tables_ja(report)

        self.assertEqual(report, original)
        self.assertEqual(ranking_rows(report), before)
        self.assertEqual(before[0]["state"], "flattening_failed")
        self.assertEqual(before[0]["design_convergence"], {"positive": "nonconverged"})


if __name__ == "__main__":
    unittest.main()
