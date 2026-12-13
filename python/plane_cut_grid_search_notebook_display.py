"""Format grid planning and execution output for the Japanese notebook."""
from __future__ import annotations

from contextlib import contextmanager
from html import escape
import time

from plane_cut_grid_search_report_display import boundary_repair_status_ja, localize_reason, localize_status


def collapsible_table_html(table_html, label="表を開く / 閉じる"):
    """Wrap rendered table markup without changing its contents or styles."""
    return f'<details><summary style="cursor:pointer">{escape(label)}</summary>{table_html}</details>'


_BUDGET_FIELDS = {
    "raw_grid_points": "指定した格子点数",
    "alias_grid_points": "重複としてまとめた格子点数",
    "unique_candidates": "重複を除いた候補数",
    "max_candidates": "候補数の上限",
    "max_total_parts": "全候補の合計パーツ数の上限",
    "estimated_max_parts": "切断前の見積もり（最大パーツ数）",
    "actual_total_parts": "事前検査を通ったパーツ数",
    "actual_parts_known_after_prepare": "実パーツ数は事前検査後に確定",
    "candidate_timeout_seconds": "候補ごとの制限時間（秒）",
    "part_timeout_seconds": "パーツごとの制限時間（秒）",
}
_PROGRESS_FIELDS = {
    "experiment_dir": "実験フォルダのパス",
    "campaign_dir": "計算管理フォルダのパス",
    "scheduling": "進捗状況",
    "budget_exceeded": "総パーツ数の上限",
    "accepted": "事前検査を通った候補数",
    "rejected": "事前検査で棄却された候補数",
    "selected_parts": "採用済みのパーツ数",
    "attempts": "候補を実行した回数",
    "scheduled_parts": "逆設計に投入した延べパーツ数",
    "events_path": "進捗ログのパス",
}
_CANDIDATE_FIELDS = {
    "candidate_id": "候補ID",
    "display_grid_index": "代表格子点のインデックス",
    "display_grid": "代表格子点の指定値",
    "plane": "カッターに渡す平面",
    "canonical_plane": "照合用の平面",
    "canonical_plane_exact": "照合用の平面（16進表記）",
    "cutter_d_input": "実効オフセット（入力メッシュの長さ単位）",
    "cutter_d_over_L_input": "実効オフセット／入力の対角長",
    "grid_indices": "対応する全格子点のインデックス",
    "angular_labels": "同一平面の角度指定をまとめたラベル",
    "cut": "切断結果",
    "boundary_repair": "切断境界の補正",
    "precheck": "事前検査",
    "reasons": "診断理由",
    "expected_ids": "対象パーツID",
}
_DETAIL_FIELDS = {
    "code": "理由",
    "candidate_id": "候補ID",
    "candidate_ids": "候補IDの一覧",
    "angular_label": "角度指定のラベル",
    "angular_labels": _CANDIDATE_FIELDS["angular_labels"],
    "requests": "指定値の一覧",
    "requested_decimal": "指定値（10進表記）",
    "grid_index": "格子点のインデックス",
    "phi_deg": "方位角 φ（度）",
    "psi_deg": "仰角 ψ（度）",
    "d": "オフセット d（指定単位）",
    "u": "オフセット u（投影範囲の比）",
    "d_input": "オフセット（入力メッシュの長さ単位）",
    "d_over_L_input": "オフセット／入力の対角長",
    "effective_d_input": _CANDIDATE_FIELDS["cutter_d_input"],
    "effective_d_over_L_input": _CANDIDATE_FIELDS["cutter_d_over_L_input"],
    "cutter_d_input": _CANDIDATE_FIELDS["cutter_d_input"],
    "cutter_d_over_L_input": _CANDIDATE_FIELDS["cutter_d_over_L_input"],
    "plane": _CANDIDATE_FIELDS["plane"],
    "point": "平面上の点",
    "normal": "法線",
    "normalized_normal": "正規化済みの法線",
    "input_point": "照合処理に渡した点",
    "input_normal": "照合処理に渡した法線",
    "offset_over_L": "オフセット／入力の対角長",
    "float_serialization": "浮動小数点の記録形式",
    "part_id": "パーツID",
    "message": "メッセージ",
    "details": "詳細",
    "boundary_loops": "境界のループ数",
    "euler_characteristic": "オイラー標数",
    "measure": "測定項目",
    "value": "実測値",
    "limit": "基準値",
    "expected": "期待値",
    "process": "プロセスの記録",
    "returncode": "終了コード",
    "signal": "終了シグナル",
    "timed_out": "時間制限を超過",
    "execution": "実行状態",
    "status": "状態",
    "log_path": "ログのパス",
    "type": "エラー種別",
    "traceback": "エラー発生箇所の記録",
}
_ERROR_PREFIXES = {
    "Candidate budget exceeded: ": "候補数が上限を超えました。指定数と上限 ",
    "Prepared part budget exceeded; choose a smaller explicit catalog and prepare a new campaign":
        "事前検査を通った総パーツ数が上限を超えました。候補を絞り、新しい実験を作成してください",
    "Code, native libraries, interpreter or environment changed; prepare a new campaign":
        "計算コード・ライブラリ・Python環境のいずれかが変わりました。新しい実験を作成してください",
    "Experiment preparation has no committed campaign reference: ": "事前検査が確定した実験を指定してください。指定先 ",
    "Grid report is not committed: ": "確定した比較レポートが見つかりません。指定先 ",
    "Missing or changed committed file: ": "確定済みファイルが見つからないか、内容が変わっています。対象 ",
    "Choose a grid report within this experiment's reports directory":
        "指定した実験の reports フォルダにある比較レポートを選んでください",
    "grid requires phi_deg, psi_deg and offset": "grid に phi_deg、psi_deg、offset を指定してください",
    "grid.offset requires mode and values": "grid.offset に mode と values を指定してください",
    "grid.offset.mode must be bbox_fraction or input_length":
        "grid.offset.mode には bbox_fraction または input_length を指定してください",
    "grid.offset.mode must be bbox_fraction, input_length or projection_fraction":
        "grid.offset.mode には bbox_fraction、input_length、projection_fraction のいずれかを指定してください",
    "grid.offset.values for projection_fraction must be between 0 and 1":
        "projection_fraction の grid.offset.values は 0 から 1 の範囲で指定してください",
    "psi_deg must lie between -90 and 90": "psi_deg は −90 度から 90 度の範囲で指定してください",
    "cutter.repair_boundary must be boolean": "cutter.repair_boundary には true または false を指定してください",
    "invalid evaluation sample_count": "sample_count には 1 以上の整数を指定してください",
    "invalid evaluation seed": "seed には 0 以上の整数を指定してください",
    "evaluation_overrides accepts only sample_count and seed":
        "EVALUATION_OVERRIDES で指定できる項目は sample_count と seed です",
}


def budget_summary_ja(budget):
    summary = {}
    for key, label in _BUDGET_FIELDS.items():
        if key in budget:
            value = budget[key]
            summary[label] = "制限なし" if value is None and key.endswith("_seconds") else value
    return summary


def progress_summary_ja(progress):
    summary = {}
    for key, label in _PROGRESS_FIELDS.items():
        if key in progress:
            value = progress[key]
            if key == "scheduling":
                value = localize_status(value)
            elif key == "budget_exceeded":
                value = "超過" if value else "上限内"
            summary[label] = value
    return {**summary, **budget_summary_ja(progress.get("budget", {}))}


def _details_ja(value):
    if isinstance(value, dict):
        details = {}
        for key, item in value.items():
            if isinstance(item, str) and key in {"code", "message"}:
                item = localize_reason(item)
            elif isinstance(item, str) and key in {"status", "execution"}:
                item = localize_status(item)
            details[_DETAIL_FIELDS.get(key, key)] = _details_ja(item)
        return details
    if isinstance(value, list):
        return [_details_ja(item) for item in value]
    if isinstance(value, bool):
        return "はい" if value else "いいえ"
    return value


def candidate_setup_rows_ja(rows):
    converters = {"cut": localize_status, "precheck": localize_status, "boundary_repair": boundary_repair_status_ja}
    return [
        {label: converters.get(key, _details_ja)(row[key])
         for key, label in _CANDIDATE_FIELDS.items() if key in row}
        for row in rows
    ]


def plan_diagnostics_ja(diagnostics):
    return [_details_ja(diagnostic) for diagnostic in diagnostics]


def notebook_error_ja(error):
    message = localize_reason(str(error))
    for prefix, label in _ERROR_PREFIXES.items():
        if message.startswith(prefix):
            return label + message[len(prefix):]
    return message


@contextmanager
def notebook_step_ja(label, *, timed=False):
    """Attach Japanese context while keeping failed notebook cells failed."""
    if timed:
        wall_started = time.perf_counter()
        cpu_started = time.process_time()
    try:
        yield
    except (ValueError, TypeError, OSError, RuntimeError, ImportError) as error:
        raise RuntimeError(f"{label}を完了できませんでした。{notebook_error_ja(error)}") from None
    finally:
        if timed:
            print(f"実経過時間 {time.perf_counter() - wall_started:.3f} 秒"
                  f"／カーネルのCPU時間 {time.process_time() - cpu_started:.3f} 秒")
