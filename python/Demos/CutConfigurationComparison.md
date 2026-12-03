# Cut Configuration の一括比較

入口は **CutConfigurationComparison.ipynb** です。既存の InverseDesignBatch.ipynb の全セル実行は不要です。新 Notebook の重い操作フラグはすべて False です。

## 自分で切断し、別々のBatch runで計算した結果を比較する

従来の「切断 → InverseDesignBatchで全パーツを逆設計」という順序は変わりません。

1. 切断パターンごとに、切断ツールから `positive.msh`、`negative.msh`、`cut_metadata.json` を同じフォルダへ保存します。単一平面を元形状へ独立に適用したパターンが対象です。
2. `InverseDesignBatch.ipynb` の設定セルで `CUT_METADATA_PATH` と `ORIGINAL_MESH_PATH` を指定し、通常どおり全パーツを実行します。JSONの `metadata_path`／`original_mesh` でも指定できます。比較するrun間で元形状・拡大移動・単位・数値条件を揃えてください。
3. `CutConfigurationComparison.ipynb` のコードセル2で `COMPARISON_SOURCE="saved_runs"` とし、`SAVED_RUNS` に各runを登録します。

```python
SAVED_RUNS = [
    {"label": "cut_A", "run_dir": "/absolute/path/to/batch_results/run_A"},
    {"label": "cut_B", "run_dir": "/absolute/path/to/batch_results/run_B",
     "metadata_path": "/absolute/path/to/cut_B/cut_metadata.json"},
]
SAVED_ORIGINAL_MESH = None  # 通常はrunの記録を使用。必要なら元MSHを明示
```

4. コードセル7で未作成の `REPORT_DIR` を指定し、`COMPARE=True` で評価します。コードセル8を `SHOW=True` にすれば直前のレポートを表示します。実行順は **1 → 2 → 7 → 8**。3〜6の切断・campaign選択・逆設計・再開は不要です。

出力は `REPORT_DIR/inputs/`（入力と保存結果の比較用コピー）と `REPORT_DIR/report/`（comparison.json／CSV／Markdown／PNG／3D表示データ）です。再表示には `REPORT_DIR/report/comparison.json` を指定します。元のrunや切断結果は保持します。補正済みrunでは、保存された元MSHと切断平面から `mesh_plane_cut --no-repair` で評価用の参照面だけを再現します。逆設計の再実行やoptimizer pickleの読み込みは不要です。

### 既存runの取り込みと順位の意味

- 新しいBatch runでは、`comparison_inputs.json` と `comparison_inputs/` に元MSH・切断成果物・全入力パーツ・実行開始時のコード／環境情報を保存します。元の入力フォルダがなくても、この記録から比較できます。保存できなかった場合の理由は `comparison_inputs.json` に残り、逆設計自体は続行します。
- 古いrunも利用可能です。切断メタデータを設定せず計算した場合は、上の例のように `metadata_path` を後から明示します。切断時のMSH2個も必要です。設定された元形状と切断の由来・面積被覆を検証し、保存済み `input_target.npz` が対応するパーツと完全に一致することを確認します。任意のMSH／最終NPZだけからの取り込みは行いません。
- 全パーツが揃い、最終段階・最終平衡・全領域の評価が確認できた候補を、正規化双方向RMSの小さい順に **Observed rank** として順位付けします。過去runも対象になります。
- 過去runに実行時の環境記録がない場合、保存設定に基づく暫定比較であることを明記し、**Verified rank** は付けません。現在の環境から過去の環境を推定しません。今後のrunでは保存した環境条件と最適化の収束成功が確認できた候補がVerified rankの対象です。
- frequency・圧力などの数値条件、記録された環境、記録の有無、パーツ数が違うものは別グループで順位を付けます。元形状・共通変換・単位が違うrunは同じ比較には取り込めません。
- 未計算・失敗パーツがあっても、切断メタデータにある全パーツを分母としてCoverageを計算します。欠落した候補は順位に入りません。パーツ名を変えていても入力形状が一意に一致すれば対応付けられます。
- 従来の `import_legacy_run()` は従来どおり参考専用です。今回の `saved_runs` は、切断と全入力形状を再検証する別の入口です。

APIでは `cut_configuration_saved_runs.compare_saved_runs(SAVED_RUNS, output_dir, original_mesh=None, evaluation_overrides=None)` を使います。生成されるinputsは比較専用で、campaignのrun／resumeには使えません。

## 従来のcampaign方式の使い方

最初に `COMPARISON_SOURCE="campaign"` を選択してください。

1. `cut_configuration_config.example.json` を別名でコピーします。`original_mesh` は切断前の元形状の MSH 2.2 ファイル（ASCII／バイナリ）、`batch_template` は既存 Batch 設定です。パスは設定 JSON があるフォルダを基準に解決します。Python はこの checkout の `.venv/bin/python` を指定します。
2. `candidate_sources.explicit` に平面の `label`・`point`・`normal` を指定するか、`grid.normals` と `position_fractions` を指定します。point は拡大・移動前の入力座標です。grid の割合は各法線方向の投影最小値〜最大値に対する位置（0 より大きく1より小さい）です。各候補は同じ元形状に独立に適用されます。
3. Notebook の計画セルを実行します。計画ではフォルダ作成・切断・逆設計を行いません。法線の符号・倍率や平面上の point の違いだけの厳密同値は alias として統合します。近いだけの平面は警告して別候補にします。
4. `PREPARE=True` で切断と事前検査を行い、新しい campaign パスを取得します。その後は False に戻し、表示されたパスを `CAMPAIGN_DIR` に貼り付けます。
5. `RUN=True` で候補とパーツを順番に計算します。候補のプロセス、各パーツの数値プロセスを分離します。中断後は `RESUME=True`。通常失敗の再試行には `RETRY_FAILED=True` が必要です。完成済みで検証を通った形状は再計算しません。
6. `REPORT_DIR` に新規保存先を指定して `COMPARE=True`。保存 NPZ だけで再評価し、JSON・CSV・Markdown・PNG・候補表示用 bundle を作ります。`sample_count` と `seed` だけを別指定できます。比較ではソルバも optimizer pickle も読みません。
7. `REPORT_PATH` に保存された `comparison.json` を指定して `SHOW=True`。候補・K・状態の絞り込み、中心面／上下膜、パーツ／誤差色、元形状 overlay、候補平面・切断境界を操作できます。

例の設定は球の9候補です。本計算に進む前に候補数と反復数を減らした動作確認を推奨します。新実験の標準 profile は headless、パーツ隔離、製作無効、optimizer 再読込検証無効、S_input 評価有効です。既存 Batch の数値既定値を変更するものではありません。明示した batch_overrides で製作などを有効にすることは可能です。

## 比較値の読み方

主比較対象 **S_input** は、元メッシュを同じ平面で切ったときの各パーツの対応目標領域です。補正済みrunでも補正・細分化前の曲面を使用します。両者のパーツの対応は、切断側と保持された頂点のID・座標で検証します。全体目標への最近距離や、Loop 細分化後の **S_design** とは区別します。最終形状は上下膜の中心面です。

方向別 RMS はそれぞれの評価元面積で重み付けします。対称 RMS は `sqrt((forward_RMS² + reverse_RMS²) / 2)`、正規化値はこれを共通変換後の元形状 bbox 対角長で割ります。距離は三角形面への最近点で求め、面積一様サンプルで推定します。表示の頂点距離と主 RMS は別の統計です。パーツの p95 を平均して全体 p95 にすることはありません。

- **observed rank**：全期待 ID の最終形状・明示的な最終平衡成功・S_input 双方向評価・元面積被覆・比較条件一致を確認できた集合。設計未収束や収束不明を含む暫定順位です。
- **verified rank**：上記に加え、最後の正則化パラメータ化と全設計 pass の明示的な収束成功が必要です。成功に見える文字列だけから success を推定しません。
- 微小なパーツでも欠落すると順位対象外です。被覆率を丸めて100%扱いしません。未計算・失敗・全件失敗もレポートに残ります。
- 元形状・座標／単位・数値 profile・環境・評価条件・品質方針・既定では K が違うものは別 group です。小差は統計的な優位性を意味しません。
- 独立した境界固定パーツの比較です。接合後の平衡や最適な連続 Cut を求めるものではありません。

## 保存・再開・再利用

campaign は凍結した設定、候補 catalog、元入力情報、コード／Python／native ライブラリ／依存／thread／乱数制御範囲を保存します。元入力やコード・環境を変えた後の resume は拒否します。その場合は新しい campaign を準備してください。異なる環境で古い campaign を**比較表示だけ**することは可能です。

`cuts/attempt_###`、`design_attempts/attempt_###` は追記です。`candidate_result.json` の selected_parts が採用結果を指します。小誤差の試行を自動選別せず、明示再選択は `select_part_artifact(..., reason=...)` で履歴を残します。Ctrl-C／timeout は候補プロセス群を停止し、保存済みパーツは回収します。lock がある場合、resume は所有 PID と起動識別情報から停止を検証できた lock だけを回収します。別ホストの lock や生存 worker は手動確認が必要です。

Cut・Design・Evaluation の再利用は分離しています。Cut／Design は campaign の `artifact_index.json`、最後に書く `COMMITTED.json`、manifest・payload hash・NPZ の意味検証で確認します。Design key は候補・パーツ・provenance・共通変換・数値条件・コードと環境を含みます。N／seed・製作等は数値形状 key から分離します。同じ形状だけを理由に別候補の最適化を流用しません。

別 campaign を探索する場合は `reuse.search_campaigns` にその **campaign フルパス** を明示します。全保存先から「最新」を選びません。評価再利用は同じ campaign の `reports/` 直下にある確定済みレポートだけを探索し、評価 manifest と指標 hash を検証します。任意の別フォルダにもレポートは保存できますが、自動評価再利用には `reports/任意名` を使ってください。レポートと評価成果物の marker は `COMMITTED`、派生 bundle には全期待 ID と `source_manifest.json` を保存します。optimizer pickle は複製しません。

旧 run は `import_legacy_run(campaign, candidate_id, run_dir)`、または `reuse.legacy_runs` の `run_dir` と `candidate_id`（または一意な `label`）で明示参照できます。旧形状は読み取り専用で、元データを変更しません。過去の code／environment が不明なら legacy_unverified として別行に残し、厳密 cache hit や順位へ昇格させません。パーツ ID と対応形状が異なる旧 run は一致する参照として扱えません。

現版は campaign 内に保存した絶対パスを使用します。元フォルダを保持してください。移設の自動補正はありません。MSH 2.2はASCII／バイナリに対応し、事前変換は不要です。面積の被覆検証許容差は本 policy では 1e-10 に固定しています。

## CLI

Inflatables フォルダで実行します。`prepare` が表示した campaign パスを後続コマンドに指定してください。

```sh
.venv/bin/python python/cut_configuration_batch.py plan python/Demos/cut_configuration_config.example.json
.venv/bin/python python/cut_configuration_batch.py prepare python/Demos/cut_configuration_config.example.json
.venv/bin/python python/cut_configuration_batch.py run --campaign /absolute/path/to/campaign
.venv/bin/python python/cut_configuration_batch.py resume --campaign /absolute/path/to/campaign
.venv/bin/python python/cut_configuration_batch.py resume --campaign /absolute/path/to/campaign --retry-failed
.venv/bin/python python/cut_configuration_batch.py compare --campaign /absolute/path/to/campaign --output-dir /absolute/path/to/campaign/reports/report_001
```

評価条件 JSON は `{"sample_count":10000,"seed":20261025}`。compare に `--evaluation-config /absolute/path/to/evaluation.json` を追加します。終了コードは0＝要求段階完了、1＝致命的エラー、2＝一部失敗／棄却、130＝中断です。0は設計収束の保証ではありません。

## 実装境界と検証

追加モジュールは `python/cut_configuration_batch.py`（管理・CLI）、`cut_configuration_candidates.py`（候補・切断検証）、`cut_configuration_cache.py`（fingerprint・lock・プロセス群）、`cut_configuration_comparison.py`（保存形状の評価・表示）です。

接続先として現 checkout の `inverse_design_batch.run_batch`、inputs の `compute_common_transform/load_parts/validate_part`、metrics の `evaluate_shape_error/aggregate_results/triangle_surface_closest_points`、第三弾の公開可視化 API、カッター CLI の引数・metadata を照合しました。既存の数値処理・設定既定値・第一〜第三弾 Notebook は編集していません。

軽量テストは `tests/test_cut_configuration_*.py`。計算と pickle の呼出し監視下での比較、既知の平行面誤差、S_input/S_design 区別、拡大に対する正規化不変、欠落、改竄、alias、Cut 検証、cache、部分 resume、プロセス停止、lock、Notebook 初期実行を含みます。

実 native の縮小確認は以下で再現できます（出力先は未作成のパス）。

```sh
PYTHONPATH=python:3rdparty/MeshFEM/python .venv/bin/python tests/cut_configuration_native_check.py --output-root /absolute/new/output --repeat
```

9×9点の曲面、x=-7 と x=6 の独立2候補・計4パーツ、alias1件、範囲外棄却1件で確認しました。100 local/global、30 rparam、100 inflation、設計各2反復、1 thread、評価 N=100 の縮小条件です。両候補とも最終平衡成功・全パーツ保存・被覆確認・観測順位対象となりました。**設計は未収束で verified best はありません**。この実行で正規化 RMS は約0.00957と0.01022、1 thread の独立再実行の差は両方0でしたが、fresh 孫プロセス内の設計乱数までの決定性は保証しません。再開と評価 N／seed 変更の追加逆設計は0回。3完成パーツを保持した実 native 再開では残り1パーツだけを計算しました。

実行記録は `cut_comparison_results/acceptance_20261025/verification.json` に保存しています。フル予算の球9候補は実行していません。既存65件の回帰テストとカッター3件の CTest も対象です。対話表示は Jupyter frontend で確認し、操作確認範囲は同フォルダの UI 検証記録に残します。

最終検証：追加38件＋既存65件＋カッター3件はすべて成功。保護対象65ファイルの SHA-256 はすべて不変です。`cut_comparison_results/implementation_verification.json` が全検証記録の索引です。ブラウザで候補切替・回転した視点の保持・共通誤差色尺度・元目標／候補平面／切断境界・パーツ表示・全表示／全非表示・中心面／上下膜を実操作しました。狭い出力枠に canvas を合わせ、表は横スクロールします。確認画面は `cut_comparison_results/comparison_frontend.png` です。
