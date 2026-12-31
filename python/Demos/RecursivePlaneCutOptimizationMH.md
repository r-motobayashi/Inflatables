# 再帰平面カット探索（BO＋MH）

[Notebook](RecursivePlaneCutOptimizationMH.ipynb) と [Miyabi-C用ジョブ](../../hpc/miyabi/recursive-plane-cut-mh.pbs) は、[BO＋Grid版](RecursivePlaneCutOptimization.md) と共通の幅優先探索を使います。単一カットの第2段階は参照する設定JSONの `mh` または `local_grid` で決まります。

## 設定と探索

[再帰設定例](../../experiments/recursive_plane_cut_mh_settings.example.json) は [単一カットBO＋MH設定例](../../experiments/plane_cut_bayesian_optimization_mh_settings.example.json) を参照します。パスは指定したJSONの位置から解釈します。出力先は `experiments/recursive_cut_mh_results/recursive_…` です。

- 各ノードで参照JSONの `batch_size` と `parallel_candidates` を使ってBOを進めます。設定例では最大30試行、1バッチ5提案、同時評価2件です。
- BOの有効な実測値から最終GPを作り、上位 `mh.top_start_points` 件を出発点にMHで新しい平面を選びます。設定例では出発点は最大3件、追加評価は最大30件です。GPを作れない場合はBOの実測候補で採用判定を行います。
- MHの遷移にはGP予測を使います。分割の採用判定にはBOとMHで実測した全Observed候補を使い、最新のパーツ集合で再採点します。個別の誤差閾値、面積重み付き全体RMS、共通座標と採点用メッシュの規約は共通です。
- 同時に評価するMH候補数は、参照JSONの `mh.parallel_candidates` と再帰設定の `max_parallel_mh_candidates` の小さい方です。後者の既定値は1で、設定例では2です。
- `max_parallel_part_searches` × 各ノードでの最大同時評価数 × `threads` がCPU割り当てに収まるようにします。BOとMHは順番に実行します。
- 全体予算には初期化と両段階の試行を含めます。通常はノードごとにBOとMHの上限の合計を予約します。`allow_partial_search_adoption` が true の場合は残り枠をBOから優先的に配分します。

## ローカル実行

既存の逆設計環境とBO用Pythonを使用します。BO用Pythonには `emcee` が必要です。Notebookの実行、再開、SVG出力は明示的にフラグを有効にしたときだけ実行します。CLIはInflatables直下から使用します。

```bash
SETTINGS=experiments/recursive_plane_cut_mh_settings.example.json
.venv/bin/python -B python/recursive_plane_cut_cli.py preflight --config "$SETTINGS"
.venv/bin/python -B python/recursive_plane_cut_cli.py run --config "$SETTINGS"
.venv/bin/python -B python/recursive_plane_cut_cli.py summary --run-dir "$RUN"
.venv/bin/python -B python/recursive_plane_cut_cli.py resume --run-dir "$RUN"
.venv/bin/python -B python/recursive_plane_cut_cli.py export-svg --run-dir "$RUN"
```

`RUN` は開始時に表示されたrunのパスです。再開時は元の作業ディレクトリで凍結済みの設定、入力、コード、環境を照合します。コード更新前のrunを再開する場合は、そのrunを開始した版の作業ディレクトリを使用します。

## Miyabi-C

[BO＋MH環境の準備](../../hpc/miyabi/README-BO-MH.md) に従い、ソースと依存関係を用意します。既存の梱包スクリプトにはPythonモジュール、PBS、単一カット設定例が含まれます。再帰設定JSONは別途、同じ相対パスで転送します。独自の対象メッシュや単一カット設定を使う場合も参照先を揃えます。

以下はMiyabi-Cの作業ディレクトリ直下での操作です。`PROJECT` は割り当てられたグループ名です。新規実行時は `MIYABI_RECURSIVE_CONFIG` で設定を指定できます。省略時はMH版の設定例を使用します。

```bash
SETTINGS=experiments/recursive_plane_cut_mh_settings.example.json
JOB=hpc/miyabi/recursive-plane-cut-mh.pbs
qsub -W "group_list=$PROJECT" -q debug-c -l walltime=00:30:00 \
  -v "MIYABI_RECURSIVE_CONFIG=$SETTINGS,MIYABI_RECURSIVE_CHECK_ONLY=1,MIYABI_RECURSIVE_WALLTIME_SECONDS=1800,MIYABI_RECURSIVE_STOP_RESERVE_SECONDS=300" "$JOB"
qsub -W "group_list=$PROJECT" -v "MIYABI_RECURSIVE_CONFIG=$SETTINGS" "$JOB"
qsub -W "group_list=$PROJECT" -v "MIYABI_RECURSIVE_RUN=$RUN" "$JOB"
```

既定は1ノード、48時間のうち1時間を停止と保存用に確保します。手動停止は投入ディレクトリで `touch "recursive-cut-stop-$JOB_ID"` を実行し、ジョブ終了後に再開します。壁時計時間を変更する場合はPBSのwalltimeと上記の秒数も調整します。

## 閲覧

runをフォルダごとコピーしてNotebookの `run_dir` に指定します。`checkpoint.json` と各ノードのBO台帳から、分割ツリー、誤差推移、全試行、採用時の順位を復元します。各ノードの `mh_plan.json` から出発点、遷移数、最終GP予測、MH候補を表示します。MHの採択数はチェーンの遷移数です。採用した分割は試行表の `adopted` で確認できます。選択した形状の3D表示には保存済みNPZを使い、最終leafのSVGは `exports/` 以下のZIPに収集します。
