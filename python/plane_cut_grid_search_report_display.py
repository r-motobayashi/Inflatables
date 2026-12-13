"""Japanese notebook labels for saved grid reports."""
from __future__ import annotations

from plane_cut_grid_search_visualization import _STYLES, offset_symbol, ranking_rows


_GROUP_COLUMNS = {
    "group_id": "グループID",
    "candidate_ids": "所属候補ID",
    "observed_best_candidate_id": "暫定1位の候補ID",
    "verified_best_candidate_id": "検証済み1位の候補ID",
    "verified_best_reason": "検証済み1位がない理由",
}
_CANDIDATE_COLUMNS = {
    "comparison_group": "比較グループID",
    "candidate_id": "候補ID",
    "phi_deg": "方位角 φ（度）",
    "psi_deg": "仰角 ψ（度）",
    "d": "オフセット d（指定単位）",
    "d_input": "オフセット（入力メッシュの長さ単位）",
    "d_over_L_input": "オフセット／入力の対角長",
    "K": "パーツ数 K",
    "observed_rank": "暫定順位（Observed）",
    "verified_rank": "検証済み順位（Verified）",
    "observed_eligible": "暫定順位の対象",
    "verified_eligible": "検証済み順位の対象",
    "coverage_input": "評価範囲の面積比",
    "normalized_rms": "正規化 RMS",
    "diagnostic_partial_normalized_rms": "参考 RMS（部分評価）",
    "diagnostic_partial_evaluated_ids": "部分評価に使ったパーツID",
    "final_equilibrium": "最終平衡",
    "optimization_quality": "設計の収束",
    "precheck": "事前検査",
    "boundary_repair": "切断境界の補正",
    "comparison_target_source": "誤差評価の目標面",
    "execution": "実行状態",
    "fabrication_complete": "製作用SVGの完備",
    "fabrication_reasons": "製作出力の診断",
    "cut_length_design": "切断境界の長さ（設計座標）",
    "min_part_area_ratio": "最小パーツの面積比",
    "wall_seconds": "実経過時間（秒）",
    "result_path": "結果JSONのパス",
    "reasons": "診断理由",
    "failure_stages": "問題が記録された段階",
    "log_paths": "ログのパス",
    "source_runs": "採用元runのパス",
    "optimizer_reload": "パーツ別の最適化状態の再読込検証",
    "fabrication_status": "パーツ別のSVG出力状態",
    "design_convergence": "パーツ別の設計収束",
    "state": "状態",
}
_REFERENCE_COLUMNS = {
    "candidate_id": _CANDIDATE_COLUMNS["candidate_id"],
    "label": "ラベル",
    "comparison_group": _CANDIDATE_COLUMNS["comparison_group"],
    "observed_rank": _CANDIDATE_COLUMNS["observed_rank"],
    "verified_rank": _CANDIDATE_COLUMNS["verified_rank"],
    "source_run": "保存済みrunのパス",
    "reasons": _CANDIDATE_COLUMNS["reasons"],
}
_DIAGNOSTIC_COLUMNS = {
    "part_id": "パーツID",
    "stage": "段階",
    "code": "理由",
    "message": "詳細",
    "file": "ファイル",
}

_STATUS = {
    "accepted": "通過",
    "rejected": "棄却",
    "returned": "プロセス終了",
    "native_crash": "異常終了",
    "exception": "例外で終了",
    "success": "成功",
    "failed": "失敗",
    "converged": "収束",
    "nonconverged": "未収束",
    "unknown": "未確認",
    "not_run": "未実行",
    "not_requested": "検証対象外",
    "running": "実行中",
    "interrupted": "中断",
    "timeout": "タイムアウト",
    "disabled": "無効",
    "completed": "完了",
    "verified": "検証済み",
    "skipped": "省略",
    "saved_only": "保存済み結果を使用",
    "preparing": "切断・事前検査中",
    "prepared": "逆設計の準備完了",
    "budget_rejected": "総パーツ数の上限超過",
    "pending": "待機中",
    "finished": "処理終了",
    "valid": "有効",
    "baseline": "未切断の基準候補",
    "no_effective_split": "有効な分割なし",
}
_STAGE = {
    "cut": "切断",
    "boundary_repair": "切断境界の補正",
    "precheck": "事前検査",
    "design": "逆設計",
    "input_validation": "入力検証",
    "worker_start": "計算プロセス起動",
    "dependencies": "依存ライブラリの読み込み",
    "design_target": "設計目標の準備",
    "local_global": "平面展開（局所・大域反復）",
    "regularized_parameterization": "平面展開（正則化あり）",
    "regularized_parameterization_result": "平面展開結果（正則化あり）",
    "parameterization_diagnostics": "平面展開の診断",
    "stripe_field": "縞パターンの計算",
    "contours": "輪郭抽出",
    "sheet_meshing": "シートのメッシュ生成",
    "unattracted_inflation": "目標への吸引なしの初期膨張",
    "attracted_inflation": "目標への吸引ありの初期膨張",
    "design_optimizer_initialization": "設計最適化の初期化",
    "design_optimization": "設計最適化",
    "design_optimization_result": "設計最適化結果",
    "final_reequilibration": "最終平衡計算",
    "final_reequilibration_result": "最終平衡結果",
    "final_diagnostics": "最終形状の診断",
    "save_optimizer": "最適化状態の保存",
    "reload_optimizer": "最適化状態の再読込",
    "reload_optimizer_result": "最適化状態の再読込結果",
    "fabrication": "製作用SVG出力",
    "pipeline_finished": "逆設計処理の終了",
    "shape_evaluation": "形状誤差の評価",
    "finished": "終了",
}
_STATE = {key: style[0] for key, style in _STYLES.items()}
_REPAIR_STATUS = {
    "disabled": "無効",
    "applied": "適用済み",
    "unchanged": "補正後の変更なし",
    "failed": "補正に失敗",
    "skipped": "切断条件により省略",
}
_TARGET_SOURCE = {
    "unrepaired_reference_cut": "補正前の切断メッシュ",
    "saved_input_cut": "保存された切断メッシュ",
}

_REASON = {
    "No candidate satisfies complete geometry, equilibrium, coverage and explicit design convergence policy":
        "全パーツの形状、最終平衡、評価範囲、設計の収束をすべて確認できた候補がありません",
    "frozen_expected_parts_manifest_missing_or_inconsistent": "保存された対象パーツ一覧が見つからないか、内容が一致しません",
    "unexpected_selected_part_ids": "想定外のパーツIDが採用結果に含まれています",
    "provenance_and_coverage_not_verified": "入力メッシュとの対応と評価範囲を確認できません",
    "expected_target_area_not_complete": "評価対象の目標面積が元形状全体の面積と一致しません",
    "missing_or_ineligible_expected_parts": "評価に必要なパーツが欠けているか、評価条件を満たしていません",
    "incompatible_part_conditions": "評価条件が一致しないパーツがあります",
    "coverage_incomplete_or_unknown": "評価範囲が不足、または未確認です",
    "normalization_length_unknown": "正規化に使う対角長を確認できません",
    "legacy_unverified_conditions": "過去の計算条件を確認できません",
    "quality_policy_excludes_provisional_geometry": "今回の比較条件では収束の確認が必要です",
    "missing_selected_design_artifact": "採用された逆設計結果がありません",
    "design_pass_evidence_incomplete": "設計最適化の収束記録が不足しています",
    "final_stage_unknown": "最終形状に到達した記録を確認できません",
    "final_equilibrium_failed": "最終平衡計算に失敗しました",
    "final_equilibrium_unknown": "最終平衡計算の成功を確認できません",
    "missing_reference": "参照ファイルが見つかりません",
    "precheck_rejected": "事前検査で棄却されました",
    "no_effective_split": "切断でメッシュを有効に分割できませんでした",
    "cut_no_effective_split": "切断でメッシュを有効に分割できませんでした",
    "cut_failed": "切断に失敗しました",
    "near_duplicate_not_merged": "非常に近い平面を別の候補として扱いました",
    "binary64_plane_alias": "浮動小数点への丸めにより同じ切断面になりました",
    "offset_conversion_underflow": "オフセットの単位換算で値が小さすぎて 0 になりました",
    "offset_resolution_loss": "数値の丸めによりオフセットに差が生じました",
    "zero_projection_width": "この法線方向への投影範囲の幅が 0 です",
    "cutter_interrupted": "切断を中断しました",
    "cutter_process_failed": "切断プロセスに失敗しました",
    "boundary_repair_interrupted": "切断境界の補正を中断しました",
    "boundary_repair_process_failed": "切断境界の補正プロセスに失敗しました",
    "boundary_repair_validation_failed": "補正後の境界またはパーツの対応を確認できません",
    "prepare_exception": "事前準備中に例外が発生しました",
    "cut_or_precheck_exception": "切断または事前検査中に例外が発生しました",
    "invalid_part_geometry_or_topology": "切断パーツの形状または接続に問題があります",
    "disk_topology_required": "円板と同じつながり方のパーツが必要です",
    "part_area_ratio_below_limit": "パーツの面積比が下限を下回りました",
    "part_face_budget_exceeded": "パーツの面数が上限を超えました",
    "mesh_quality_below_limit": "メッシュ品質が下限を下回りました",
    "max_parts_exceeded": "パーツ数が上限を超えました",
    "prepared_component_area_not_conserved": "切断前後の面積が一致しません",
    "original_region_provenance_not_verified": "切断片と元メッシュ上の領域との対応を確認できません",
    "No saved numerical artifact": "保存された計算結果がありません",
    "STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT": "反復回数の上限に達しました",
    "STOP: TOTAL NO. of ITERATIONS REACHED LIMIT": "反復回数の上限に達しました",
    "Bad committed equilibrium": "設計最適化中に保存された平衡状態をソルバーが不適切と判定しました",
}
_REASON_PREFIX = {
    "Invalid UV parameterization (degenerate or inverted triangles)": "平面展開に退化または反転した三角形があります",
    "[Errno 2] No such file or directory": "ファイルまたはフォルダが見つかりません（Errno 2）",
    "Selected design artifact failed integrity validation": "採用した逆設計結果の整合性検証に失敗しました",
    "Part worker terminated at ": "パーツ計算プロセスの停止段階 ",
    "signal=": "終了シグナル ",
    "returncode=": "終了コード ",
    "timed_out=True": "制限時間を超過しました",
    "missing_reference ": "参照ファイルが見つかりません ",
}
_FABRICATION_REASON = {
    "inventory_unknown": "保存ファイルの一覧を確認できません",
    "invalid_inventory_path": "ファイル一覧に不正なパスがあります",
    "missing_required_svg": "必須SVGがありません",
    "unrecorded_optional_svg": "追加のSVGがファイル一覧にありません",
    "missing_inventory_svg": "一覧に記録されたSVGがありません",
    "unreadable_svg": "SVGを読み込めません",
    "invalid_svg": "SVGの形式が不正です",
    "provenance_unverified": "SVGと採用された逆設計結果の対応を確認できません",
    "disabled": "製作出力が無効です",
    "not_run": "製作出力が未実行です",
    "fabrication_failed": "製作用SVGの出力に失敗しました",
    "completion_unknown": "製作出力の完了を確認できません",
    "settings_mismatch": "製作設定が一致しません",
    "source_missing": "採用元のファイルがありません",
    "expected_parts_unverified": "対象パーツのIDを確認できません",
    "expected_sides_unverified": "切断の両側の情報を確認できません",
    "duplicate_component": "同じ連結成分が重複しています",
    "part_not_selected": "このパーツの採用結果がありません",
    "selection_mismatch": "レポートと採用パーツの記録が一致しません",
    "source_changed": "採用元の記録が変わりました",
    "svg_changed": "SVGの内容が変わりました",
    "inventory_changed": "SVG一覧が変わりました",
}
_FABRICATION_DETAIL = {
    "Completion record lacks a file inventory": "完了記録に保存ファイルの一覧がありません",
    "Required SVG is absent from the inventory": "一覧に必須SVGがありません",
    "A conditional SVG is absent from the inventory": "条件に応じて生成されたSVGが一覧にありません",
    "The expected parts manifest lacks a verified side or component index": "対象パーツ一覧で切断側または連結成分の番号を確認できません",
    "Source side or component differs from the expected parts manifest": "採用元と対象パーツ一覧で切断側または連結成分が一致しません",
    "Fabrication failed before this SVG was saved": "このSVGを保存する前に製作出力が失敗しました",
    "Adopted SVGs were produced with different fabrication settings": "採用したSVGは別の製作設定で生成されました",
    "Expected part IDs are missing or inconsistent": "対象パーツのIDが欠けているか、内容が一致しません",
    "The parts manifest must identify both sides": "対象パーツ一覧に切断の両側を識別できる情報が必要です",
    "The parts manifest repeats a component": "対象パーツ一覧に同じ連結成分が重複しています",
    "The report has no adopted design for this part": "このパーツの採用結果がありません",
    "The comparison does not match the adopted part": "比較結果と採用パーツの記録が一致しません",
}


def _reason_text(message):
    if message in _REASON:
        return _REASON[message]
    for prefix, label in _REASON_PREFIX.items():
        if message.startswith(prefix):
            return label + message[len(prefix):]
    return message


def localize_reason(message):
    """Translate known diagnostics, keeping identifiers and native detail."""
    label = _reason_text(message)
    if label != message:
        return label
    # A leading field may be either a diagnostic code or an unchanged part ID.
    head, separator, detail = message.partition(": ")
    if separator:
        localized_head = _reason_text(head)
        localized_detail = _reason_text(detail)
        if localized_head != head:
            return f"{localized_head}。{localized_detail}"
        if localized_detail != detail:
            return f"{head}: {localized_detail}"
    return message


def localize_status(status):
    return _STATUS.get(status, status)


def boundary_repair_status_ja(repair):
    status = (repair or {}).get("status")
    return _REPAIR_STATUS.get(status, localize_status(status))


def fabrication_diagnostics_ja(diagnostics):
    rows = []
    for diagnostic in diagnostics or []:
        row = {label: diagnostic[key] for key, label in _DIAGNOSTIC_COLUMNS.items() if key in diagnostic}
        if diagnostic.get("stage"):
            row["段階"] = _STAGE.get(diagnostic["stage"], diagnostic["stage"])
        if diagnostic.get("code"):
            row["理由"] = _FABRICATION_REASON.get(diagnostic["code"], diagnostic["code"])
        message = diagnostic.get("message")
        if message:
            prefix = "Recorded fabrication status: "
            if message.startswith(prefix):
                status = message[len(prefix):]
                row["詳細"] = "記録された出力状態 " + localize_status(status)
            else:
                row["詳細"] = _FABRICATION_DETAIL.get(message, _reason_text(message))
        rows.append(row)
    return rows


def _display_value(key, value):
    if value is None:
        return None
    if key in {"observed_eligible", "verified_eligible"}:
        return "対象" if value else "対象外"
    if key == "fabrication_complete":
        return "完備" if value else "未完備"
    if key in {"final_equilibrium", "optimization_quality", "precheck", "execution"}:
        return localize_status(value)
    if key == "boundary_repair":
        return boundary_repair_status_ja(value)
    if key == "comparison_target_source":
        return _TARGET_SOURCE.get(value, value)
    if key in {"optimizer_reload", "fabrication_status", "design_convergence"}:
        return {part_id: localize_status(status) for part_id, status in value.items()}
    if key == "state":
        return _STATE.get(value, value)
    if key == "failure_stages":
        return [_STAGE.get(stage, stage) for stage in value]
    if key == "reasons":
        return list(dict.fromkeys(map(localize_reason, value)))
    if key == "verified_best_reason":
        return _reason_text(value)
    if key == "fabrication_reasons":
        return fabrication_diagnostics_ja(value)
    return value


def _display_rows(rows, columns):
    return [{label: _display_value(key, row.get(key)) for key, label in columns.items()} for row in rows]


def report_tables_ja(report):
    """Format the saved report's group, candidate, and reference tables."""
    offset = report.get("grid", {}).get("axes", {}).get("offset", {})
    columns = _CANDIDATE_COLUMNS
    if offset_symbol(offset) == "u":
        columns = {("u" if key == "d" else key): ("オフセット u（投影範囲の比）" if key == "d" else label)
                   for key, label in columns.items()}
    return (
        _display_rows(report["groups"], _GROUP_COLUMNS),
        _display_rows(ranking_rows(report), columns),
        _display_rows(report.get("reference_rows", []), _REFERENCE_COLUMNS),
    )


def report_note_ja(report):
    note = report.get("interpretation")
    if note == ("Observed finite-candidate Monte Carlo estimates are provisional; independent fixed-boundary "
                "parts do not predict joined equilibrium. Small differences are not statistical superiority."):
        return ("暫定順位は今回の候補をサンプル点で評価した結果です。"
                "パーツごとに境界を固定して計算しています。接合後の平衡には別途検証が必要です。"
                "小さな誤差の差から統計的な優劣を判断するには追加の検証が必要です。")
    return note
