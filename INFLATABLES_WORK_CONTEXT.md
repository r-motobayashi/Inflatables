# Inflatables の実装背景と引き継ぎ

この文書は、別のチャットに背景として渡すための要約。2026-11-12 時点。リポジトリは `/Users/ryosukemotobayashi/Inflatables`。本文の相対パスはリポジトリ直下を基準とする。

目標は、1つの三角形曲面をユーザー指定の平面で分割し、各パーツを既存の逆設計手法で計算し、保存された膨張形状を同じ3Dビューで確認すること。複数の切断パターンを、元の目標曲面に対する形状誤差で比較・順位付けする機能も追加した。

**標準の作業順**は、`mesh_plane_cut` で切断 → `InverseDesignBatch.ipynb` で各パーツの逆設計 → 同ノートブックで保存結果を統合表示 → `CutConfigurationComparison.ipynb` で保存runを比較。

## 1. 平面でのメッシュ切断と共有境界の補正

- [mesh_plane_cut のREADME](mesh_plane_cut/README.md) にビルドと操作手順がある。C++の切断実装に、CLI、Tk GUI、ローカルWeb UIがある。CLIは `mesh_plane_cut/build/mesh_plane_cut`。MSH 2.2のASCII／バイナリを読み、指定した点と法線で分割する。
- 出力は同一フォルダの `positive.msh`、`negative.msh`、`cut_metadata.json`。MSH出力は2.2 ASCII。切断でできた輪郭は開いた境界として扱い、ふたは生成しない。切断平面と元の辺の交点は一度計算し、両側で座標とグローバル頂点IDを共有する。
- [BoundaryRepair.cc](mesh_plane_cut/src/BoundaryRepair.cc) の補正は既定で有効。元メッシュの辺長中央値の1/4未満を候補とし、切断境界の短辺を**両側で同じ端点に縮約**する。境界から内側へ伸びる短辺は、境界側の頂点を残して片側ずつ縮約する。局所の最小角が改善し、面の向きとトポロジーを保てる操作を採用する。補正後に両側の共有辺とその逆向きの対応を検証する。
- 補正で出力が変わる場合、メタデータはschema v2。補正後の三角形接続を保存し、単一の元三角形に対応しない面には `source_face_index = -1` を記録する。厳密な面積分割が必要なら `--no-repair` でschema v1の切断結果を得られる。補正済みrunも後述の比較ノートブックに登録できる。
- `python/remesh_cut_part.py` は先行した実験用スクリプト。PyMeshLabで1パーツだけ局所的に等方リメッシングし、MSH、バッチ設定、品質JSONを保存する。標準カッターに組み込んだ補正は、上記の共有境界を保つ短辺縮約。

## 2. 複数パーツの逆設計バッチ

入口は [InverseDesignBatch.ipynb](python/Demos/InverseDesignBatch.ipynb) と [inverse_design_batch.py](python/inverse_design_batch.py)。[バッチの詳細](python/Demos/InverseDesignBatch.md) を参照。

- 第2コードセルの `CONFIG_PATH` は圧力や `stripe_frequency` などの数値設定を持つJSON。 `CUT_METADATA_PATH` に切断結果のJSON、`ORIGINAL_MESH_PATH` に切断前のMSHを指定すると、メタデータにある非空パーツが入力になる。別の入口としてJSONの `parts` にMSHを明示できる。設定JSONからバッチの数値条件を読み、元の `InverseDesign.ipynb` のセル設定は自動で読み込まない。
- `inverse_design_batch_inputs.py` はMSH読込、座標・接続・面の向きなどの検査、切断メタデータv1/v2の照合、辺で連結した成分への分離を担当する。共通の拡大・移動を全パーツに適用する。 `coordinates.mode="prototype"` では切断前の元メッシュの外接箱からその変換を計算する。
- `inverse_design_batch_pipeline.py` は既存の手法をパーツごとに実行する。Loop細分化 → LSCMとLocal–Globalによる平面展開 → 正則化した平面展開 → 貼り合わせ線の生成とメッシュ化 → 膨張 → 設計最適化 → 最終つり合い計算・保存・製作出力。文献上の設計最適化は Panetta et al. (2021) の第6節、式 (7)–(8) に対応する。 [元論文](https://julianpanetta.com/pdf/inflatables.pdf#page=8)
- ネイティブ処理のクラッシュでJupyterカーネルが巻き込まれたため、既定でパーツを別プロセスで逐次実行する。製作途中で停止した場合も、条件が揃えば保存済みNPZから誤差評価を回収できる。途中経過は `status.json`、詳細は `run.log`／`worker.log` を見る。 `completed`、`evaluation_valid`、収束、製作出力、Optimizer再読込は別々の状態。
- LSCM直後とLocal–Globalの各反復後を検査し、初回の面反転を `first_uv_flip` として `status.json` と `summary.json` に記録する。段階・反復番号・面と頂点の番号・3D重心・UV座標・反転枚数を含む。細分化前後の面番号の意味は異なる。
- 主な出力は `summary.json`、`summary.csv`、各 `part_000/` などの `input_target.npz`（共通変換後の入力）、`design_target.npz`（細分化後の設計目標）、`final_surface.npz`（最終つり合い後の中央面、上下膜など）、`metrics.json`、`sheet_opt.pkl.gz`、製作データ。比較用に元MSH・切断ファイル・設定と環境の記録を `comparison_inputs/` と `comparison_inputs.json` に保存する。

## 3. 保存結果の3D表示

- バッチの第7コードセルは `RESULT_INDEX` で選んだ1パーツの中央面を表示する。 `SHOW_SELECTED=True` と `INTERACTIVE_3D=True` で回転・拡大縮小できる。 `INTERACTIVE_3D=False` で静止画。 `RELOAD_OPTIMIZER` はOptimizerの再読込検証が成功した結果向けで、保存形状の表示には不要。
- **両パーツを同時に見る場合**は、ノートブック後半の「保存結果の統合可視化」から順に実行する。読み込み → `vis_run_dir` に `summary.json` のあるrunフォルダを指定 → 保存データ読込 → 3D表示。 `vis_original_mesh=None` ならrunの設定から元目標を読む。 `show_target=False` で元目標を非表示にできる。
- 統合ビューは `inverse_design_batch_visualization*.py` とpythreejs／ipywidgetsで構成する。共通座標のまま、中央面・上下膜、目標面の透明度、パーツ色・誤差色を切り替えられる。独立に逆設計した形状を配置して見る機能で、接合後の物理的なつり合いは計算しない。「任意の追加出力」は静止画、診断、評価などの書き出し用。

## 4. 保存済みカットパターンの評価・順位付け

入口は [CutConfigurationComparison.ipynb](python/Demos/CutConfigurationComparison.ipynb) と [比較の詳細](python/Demos/CutConfigurationComparison.md)。

- `saved_runs` 方式は、第2コードセルの `COMPARISON_SOURCE="saved_runs"` と `SAVED_RUNS=[{"label": "cut_A", "run_dir": ...}, ...]` で設定する。1パターンにつき1つのBatch runを指定し、positive/negativeはまとめて読み込む。コードセル **1 → 2 → 7** の順で進み、第7セルは `COMPARE=True` と未使用の `REPORT_DIR` を設定する。第8セルでレポートを3D表示できる。 `CAMPAIGN_DIR` は別の `campaign` 方式で使う。
- `cut_configuration_saved_runs.py` は、保存時の入力と実際に逆設計した入力の一致を検証する。**補正済みrunでは、保存した元MSHを同じ平面・epsilonで `--no-repair` で切り直し、その補正前の曲面を採点用に使う。** 各成分の対応は切断側と、保持した頂点のID・座標から検証する。最終形状は保存済みNPZを使うため、逆設計の再実行は不要。通常の切断runでは元の切断メッシュをそのまま参照面に使う。
- 主指標は、保存した最終中央面と対応する補正・細分化前の目標曲面との**正規化双方向RMS**。面積一様サンプルから三角形面への最近距離を測り、方向ごとに評価元面積で集約する。対称値は `sqrt((forward_RMS² + reverse_RMS²) / 2)`。共通変換後の元形状の外接箱対角長で割り、小さい順に比較する。バッチの主指標は細分化後の `S_design` に対する誤差なので、比較表の値とは評価面が異なる。
- **Observed rank** は全対象パーツの評価、最終つり合い成功、目標領域の被覆、比較条件などを確認した暫定順位。 **Verified rank** はさらに正則化した平面展開の最終段階と全設計パスの収束、実行時条件の記録を要求する。数値設定や記録された環境が異なるrunは別グループになる。 `REPORT_DIR/report/` に比較JSON・CSV・Markdown・表示用データを保存する。
- `campaign` 方式もある。指定した平面や位置・法線のグリッドから候補を生成し、切断・入力検査・逆設計・比較をまとめて管理する。候補生成、実行・再開、保存結果の再利用は `cut_configuration_candidates.py`、`cut_configuration_batch.py`、`cut_configuration_cache.py` が担当する。

## 5. 楕円体で確認した結果と収束の課題

- 元形状は `examples/ellipsoide.msh`。初期の未補正run `run_20261106T073313Z_lti5ukja` では、`negative` がLocal–Globalの566反復目に1面反転して停止した。標準の共有境界補正を同じ平面に適用すると、125本の境界辺が両側で座標まで一致し、両側ともLocal–Globalの1,001反復で反転が出なかった。
- ユーザーがWeb UIで切った `examples/ellipsoide_cut 2/` を使った `run_20261109T022224Z_1k24995v` は、両パーツとも最終形状・製作出力・誤差評価まで保存した。Optimizerの再読込検証は失敗した。補正前の面を参照した実データの [比較レポート](python/Demos/cut_comparison_results/ellipsoide_cut_2_unrepaired_reference/report/comparison.md) は、Coverage 100%、正規化双方向RMS 約0.02783。
- 後の [low/high 比較](python/Demos/cut_comparison_results/saved_comparison_002/report/comparison.json) では、`ellipsoide_cut_low` が `run_20261109T023111Z_faiec62r`、`ellipsoide_cut_high` が `run_20261109T033454Z_0u65hg1q`。ともにCoverageはほぼ100%。正規化双方向RMSはそれぞれ約0.01541と0.01524。実行時の環境記録が異なるため、Observed rankが両方1なのは別グループで順位付けされた結果。これらを同一グループの順位として解釈しない。
- 両runともVerified rankは `None`。lowの両パーツは設計最適化の両パスで `Bad committed equilibrium`。highはpositiveの両パスとnegativeの第1パスが反復上限に達し、negativeの第2パスは `Bad committed equilibrium`。highの正則化した平面展開と初期の膨張は両側で成功し、最終つり合いも両側とも2反復で成功している。
- 設計最適化の外側ループは、膨張前の貼り合わせ線を定める頂点の2D座標を更新する。候補ごとに膨張後のつり合いを求め、貼り合わせ点の目標面への適合、三角形のつぶれ防止、貼り合わせ線の平滑化、設定された膜の圧縮ペナルティを評価する。 [目的関数の実装](ReducedSheetOptimizer.hh#L311)
- 既存のSciPy L-BFGS-Bは `gtol=1e-16`、`tol=0`（使用したSciPy 1.15.3では `ftol=0` に反映）で、今回の設計最適化の反復上限は1回のソルバー呼び出しにつき1,000。 `Bad committed equilibrium` はつり合いが別の低エネルギー状態へ移り、設計最適化の再開を繰り返した場合の終了理由。再開の上限は各パス8回で、L-BFGS-Bの反復上限とは別。未収束を切断メッシュの品質だけに帰す証拠はない。 [ソルバーと再開処理](python/sheet_optimizer.py#L382)

計算結果を確認するときは、`python/Demos/batch_results/<run名>/summary.json` から該当パーツを特定し、`part_*/status.json` と `part_*/run.log` で最初に止まった段階と終了理由を見る。設計の収束、保存形状の誤差、Optimizer再読込の可否は独立に確認する。
