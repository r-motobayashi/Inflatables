# 再帰平面カット探索

Gmsh MSH 2.2の三角形曲面を入力し、既存の平面カッター、逆設計、BO、局所グリッドを使ってパーツ集合を探索します。BOはObservedの実測値で逐次更新し、局所グリッドと合わせて全候補を保存します。同じ深さのノードには共通の集合を使い、採用時には最新の集合で全Observed候補を採点し直します。

設計面は既存の補正を引き継ぎます。採点面は元メッシュから同じ平面で補正なしに切り出し、元の三角形に対する被覆と重複を階層ごとに検証します。面積重み付きRMSは両方向で評価元の面積を使い、全深さで元目標の外接箱対角長で正規化します。設計面と参照面の対応には、同じ半空間とカット面の内側に残る共有頂点を要求します。共有頂点を確認できない場合は棄却理由を記録します。

## ローカル実行

既存の単一カットBO環境と逆設計環境を使います。まず [設定例](../../experiments/recursive_plane_cut_settings.example.json) を複製し、対象メッシュ、参照するBO＋Grid設定、再帰探索専用の新しい保存先を指定します。各パスはそれを指定したJSONの位置から解釈します。BO JSONは `target_part_count=2` と `local_grid` を指定してください。

[Notebook](RecursivePlaneCutOptimization.ipynb) は事前検査、実行・再開、保存結果の閲覧、SVG収集の入口です。事前検査と実行のフラグは初期状態で無効です。CLIはInflatablesの直下から実行します。

```bash
SETTINGS=experiments/recursive_plane_cut_settings.example.json
.venv/bin/python -B python/recursive_plane_cut_cli.py preflight --config "$SETTINGS"
.venv/bin/python -B python/recursive_plane_cut_cli.py run --config "$SETTINGS"
.venv/bin/python -B python/recursive_plane_cut_cli.py summary --run-dir "$RUN"
.venv/bin/python -B python/recursive_plane_cut_cli.py resume --run-dir "$RUN"
.venv/bin/python -B python/recursive_plane_cut_cli.py export-svg --run-dir "$RUN" --leaf r.n --leaf r.p
```

`RUN` には実行開始時に表示された `recursive_…` のパスを指定します。SVG収集で `--leaf` を省略すると全最終leafを対象とします。中断したrunは元の保存先で再開します。コピーしたrunは閲覧とSVG収集に使えます。

| 設定 | 意味 |
| --- | --- |
| `rms_threshold` | 個別パーツの探索を省略する正規化RMSの上限。等号を含む |
| `min_global_improvement` | 採用に必要な全体RMSの改善幅。設定値より大きい改善を採用 |
| `max_parts`, `max_depth` | 最終パーツ数と分割深さの上限。rootの深さは0 |
| `max_total_candidate_attempts` | 初回評価を含む全体の試行上限。BOとGridの各上限は参照JSONから取得 |
| `max_total_inverse_design_launches` | パーツ単位の逆設計起動枠。欠けている最大パーツ数を起動前に計上。`null` は上限なし |
| `max_wall_time_seconds` | コーディネーターの累積実行時間。上限で新規起動を止め、進行中の処理を協調停止。`null` は上限なし |
| `max_parallel_part_searches` | 同じ深さで並行するパーツ探索数 |
| `max_parallel_grid_candidates` | 各パーツの局所グリッド並列数の上限。参照JSONとの小さい方を使用 |
| `allow_partial_search_adoption` | 全体予算によって途中終了した探索の確定候補からの採用を許可 |
| `seed` | ノード別BO seedの元になる整数。採点seedは参照JSONから継承 |

逆設計の起動枠の使用数は、既存台帳から取得した実起動数と別に集計します。未使用の予約枠は後続ノードに返します。強制停止で終了時刻を確認できない場合は、復旧までの経過時間を時間予算に加えます。協調停止後の待機時間は時間予算から除外し、再開時は確定済み候補を引き継ぎます。

## Miyabi-C

既存の [BO環境のセットアップ](../../hpc/miyabi/README-BO.md) を使い、新規ファイルを含む対応版のソースを別の作業ディレクトリに配置します。既存の梱包スクリプトを使う場合は、再帰用の設定JSONと、その入力がアーカイブに含まれることを確認したうえで転送してください。1ノード内で、パーツ探索数 × 局所グリッド並列数 × 逆設計スレッド数がCPU割り当てに収まるよう設定します。

```bash
SETTINGS=experiments/recursive_plane_cut_settings.example.json
qsub -W "group_list=$PROJECT" -q debug-c -l walltime=00:30:00 \
  -v "MIYABI_RECURSIVE_CONFIG=$SETTINGS,MIYABI_RECURSIVE_CHECK_ONLY=1,MIYABI_RECURSIVE_WALLTIME_SECONDS=1800,MIYABI_RECURSIVE_STOP_RESERVE_SECONDS=300" \
  hpc/miyabi/recursive-plane-cut.pbs

qsub -W "group_list=$PROJECT" -v "MIYABI_RECURSIVE_CONFIG=$SETTINGS" hpc/miyabi/recursive-plane-cut.pbs
qsub -W "group_list=$PROJECT" -v "MIYABI_RECURSIVE_RUN=$RUN" hpc/miyabi/recursive-plane-cut.pbs
```

既定は48時間のうち1時間を保存・停止用に確保します。PBSのwalltimeを変更する場合は `MIYABI_RECURSIVE_WALLTIME_SECONDS` と `MIYABI_RECURSIVE_STOP_RESERVE_SECONDS` も調整してください。手動で一時停止する場合は、投入ディレクトリで `touch "recursive-cut-stop-$JOB_ID"` を実行し、ジョブが終了してから再開します。他ノードで協調停止を確認できない作業は、自動回復の対象外です。

## 結果

- `run_manifest.json`、`root_context.json`、設定JSONに入力ハッシュ、ルート座標、評価条件と実行環境を保存します。
- `checkpoint.json` がBFS状態、凍結した集合、予約予算、採用結果の確定記録です。`tree.json`、`history.csv`、`leaf_summary.csv`、`search_summary.json` はこの記録から出力します。
- `nodes/` 以下にノードごとの設定、BOとGridの全試行、失敗理由、カットメタデータ、逆設計ログ、最終面NPZとSVGを保存します。
- `exports/` のZIPに、選択したleafのSVG、カット経路、評価値、元ファイルのハッシュを収録します。必須SVGや設定の整合を確認できない場合はエラーを表示します。

ObservedとVerifiedは個別に表示されます。可視化は保存データを読み、3Dでは独立に膨張したパーツを共通座標で表示します。祖先境界の継承や補正による変化は診断情報として記録します。接合後の力学、全自己交差、大域UV重複は今回の評価範囲外です。
