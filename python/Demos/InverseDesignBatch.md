# 分割パーツの逆設計バッチ

`InverseDesignBatch.ipynb` は、既存の三角形MSHをパーツごとに逆設計し、最終形状と対応する目標面の距離を評価します。元の `InverseDesign.ipynb`、入力MSH、分割成果物、C++実装は変更していません。元Notebookには着手前からローカル変更があり、その内容も保持しています。

## 実行

1. 既存ネイティブ拡張をビルドしたPythonカーネルを選び、`python/Demos/InverseDesignBatch.ipynb` を開きます。この環境ではリポジトリの `.venv/bin/python`（3.10.20）を使用しました。
2. `inverse_design_batch_config.example.json` を別名でコピーし、入力一覧・元メッシュ・単位・共通変換・出力先を設定します。Notebookの `CONFIG_PATH` をそのファイルへ変更します。
3. 順番に入力検査まで実行します。`RUN_SINGLE=True` で選択パーツ、`RUN_BATCH=True` で全パーツを実行します。表示は既定で無効です。
4. 毎回新しい `batch_results/run_.../` に保存される `summary.json` / `summary.csv` を確認します。既存runを再利用して上書きする機能はありません。

CLIでも実行できます。以下はリポジトリ直下で実行します。

```sh
PYTHONPATH=python:3rdparty/MeshFEM/python .venv/bin/python python/inverse_design_batch.py python/Demos/inverse_design_batch_config.example.json --validate-only
PYTHONPATH=python:3rdparty/MeshFEM/python .venv/bin/python python/inverse_design_batch.py path/to/config.json
```

CLIの終了コードは、入力・数値処理・距離評価・要求した製作出力または再読込検証に失敗があると1です。`completed` は数値パイプラインが例外なく戻ったことを示す項目で、収束・評価・製作・再読込の成功は各項目を確認します。

## 複数の手動カットパターンを後から比較する

設定セルの `CUT_METADATA_PATH` にそのパターンの `cut_metadata.json`、`ORIGINAL_MESH_PATH` に切断前の元MSHを指定します。前者を指定するとメタデータの全パーツを選択します。NoneのままならJSONの設定を利用します。切断メタデータとpositive.msh／negative.mshは同じフォルダへ保存してください。

全パーツの逐次実行を行うと、通常のrunに加えて比較入力を `comparison_inputs/` と `comparison_inputs.json` に保存します。元MSH・切断成果物・入力形状・設定ハッシュ・実行開始時のコード／環境記録を含みます。比較入力の保存に失敗しても逆設計は継続し、理由をJSONに残します。

各パターンのrunフォルダを `CutConfigurationComparison.ipynb` の `SAVED_RUNS` に登録すれば、逆設計をやり直さず評価・暫定順位付けできます。補正済みrunでは比較時に補正前の切断パーツを再現して目標面に使います。元形状・共通変換・単位を揃えてください。frequencyなどが違うものは別グループです。詳細は [CutConfigurationComparison.md](CutConfigurationComparison.md) を参照してください。

## 入力と座標

入力はMSH 2.2の三角形曲面で、ASCII／バイナリを自動判別します。バイナリはlittle-endian／big-endianに対応し、元メッシュにも各パーツにも使用できます。MSH 4、混合要素、追加sectionは診断付きで拒否します。既存の `examples/full_sphere.msh` や `examples/ellipsoide.msh` も事前変換なしで読み込めます。入力ファイルを変換・上書きする処理はありません。

明示的な `parts: [{"id": "...", "path": "..."}]`、または `parts: []` と `metadata_path` を指定します。相対パスはJSONファイルの位置が基準です。無制限なglobや全体目標への最近点から所属を推測する処理はありません。

切断メタデータを使う設定は、例えば次の項目を既存設定へ追加します。

```json
{
  "parts": [],
  "metadata_path": "/absolute/path/to/cut_metadata.json",
  "original_mesh": "/absolute/path/to/original_ascii.msh"
}
```

`mesh_plane_cut` のメタデータは通常の切断（v1）と境界補正済みの切断（v2）に対応します。どちらも `local_to_global`、頂点由来、切断・元境界・平面接触の写像を保持します。MSHのnode/element IDとJSONの0始まりlocal indexを区別し、MSH行の並び替えにも対応します。元メッシュを指定すると、頂点と厳密な元面の対応を検証します。v2では出力三角形の接続と、両側の切断境界の逆向きの対応も照合します。元の三角形をまたぐ補正面の `source_face_index` は `-1` です。メタデータ自体がない場合も逆設計・形状距離評価は実行できます。指定されたメタデータとMSHが矛盾する場合、その入力は失敗として残します。

辺接続で複数成分を含むファイルは、メモリ上で `id__component_000` 等へ分離します。入力local頂点・面、MSH ID、metadataへの写像は `input_info.json` に残します。有限座標、参照、退化・重複面、辺向き、頂点link、境界ループを検査します。非多様体、頂点だけで接続した入力、LSCM境界のない閉曲面を黙って処理しません。穴は診断付きで扱い、処理成功は保証しません。完全な自己交差検査は未対応です。

座標設定は次の3種類です。

- `mode: "input"`：s=1、t=0。`input_unit` と `distance_unit` は同じ単位を指定します。
- `mode: "prototype"`：未分割 `original_mesh` のbboxから `utils.prototypeScaleNormalization` と同じ変換を一度計算します。`object_scale`、`place_atop_floor` を設定できます。
- `mode: "explicit"`：元メッシュがない場合も、共通の `scale`、`translation` を指定できます。式は `x'=scale*x+translation` です。

単位はラベルとして明示します。例の `design_unit` はmmを意味しません。各パーツに個別正規化やICPは適用しません。製作寸法・stripe周波数・メッシュ面積等はこの座標スケールと合わせて設定します。既存値は既定値として維持しており、すべてのサイズへの適合は保証しません。

## 元Notebookとの対応と差

確認した元Notebookは51セルでした。LGの伸張範囲1.4〜pi/2とRegularizedParametrizerの壁幅由来の範囲を区別し、LG1001反復、5段階の正則化重み、圧力0.025、`boundaries.getBoundaryVars`、SCIPY最適化2回（両方 `interiorWeight=0.05`）、最終吸引重み1e-8を既定値として維持します。反復上限・製作設定もconfigに保存します。

セル18の `triangulate_channel_walls` の結果はセル21で置き換わるため、既定では省き、`diagnostic_channel_triangulation=true` で診断として実行します。viewer・同期sleepは数値計算に必要ないため、表示無効時は呼びません。

最終再平衡は `sheet_opt.rso.targetAttractedInflation()` の実体に適用します。元Notebookのセル42が持つ別名参照への依存を避け、保存・評価対象と一致させています。`origDesignMesh`、最適化メッシュ、目標面は独立copyの意味を保持します。

チューブ体積は最終 `sheet_opt.rso.sheet()` から取得します。単位が明示的にmmの場合だけ幾何学的なmL換算を記録します。必要液量の熱力学式は材料・温度・単位の仮定が不足するため実行せず、unavailableと記録します。製作の `scale_factor` は距離評価には適用しません。

切断と境界補正の仕様は [mesh_plane_cut の説明](../../mesh_plane_cut/README.md) を参照してください。

## 評価定義

`input_target.npz` は共通変換後・細分化前の `S_input`、`design_target.npz` はLoop細分化後の `S_design` です。元ファイルのsha256、共通変換、単位は `input_info.json` に保存します。細分化後に元頂点IDを流用しません。

`final_surface.npz` の中央面は、実際の `InflatableSheet.varIdx(side, vertex, xyz)` と共有シート接続から作ります。上下膜の対応、ネイティブの位置取得API、融合頂点の共通変数を検証します。配列を半分に分ける方法は使用しません。上下膜座標・最終平衡変数も保存します。

`TargetAttractedInflation.cc` と `TargetSurfaceFitter.hh` では、既存Fitterは融合壁頂点の元シート頂点面積による重み付き二乗距離を使い、境界点は目標境界へ投影します。さらに吸引重みと無次元化scaleが掛かります。このFittingエネルギー・勾配は診断として保存し、長さのRMSとは別物として扱います。中央面全体の距離評価は今回追加した指標です。論文が同じ指標を用いるという主張はしていません。

最終再平衡は既定で吸引重み1e-8であり、無吸引ではありません。主評価は各中央面からそのパーツの `S_design` への距離です。最終形状から三角形面への最近点を毎回再計算します。MeshFEM `FieldSampler.closestElementAndPoint` を優先し、NumPyのみの三角形BVHにも対応します。頂点最近傍検索で代用しません。

面積比例の三角形選択と一様な重心座標でサンプリングし、seed・サンプル数・面積・距離単位・評価面種別を保存します。RMS、p95、サンプル最大値を方向別に出力します。逆方向 `S_design→中央面` と、細分化前の `S_input` に対する別評価も既定で保存します。サンプル最大値を厳密なHausdorff距離とは呼びません。`shape_error.png` の色・ヒストグラムは頂点距離の表示診断であり、主指標は面積サンプルの値です。

全体RMSは方向ごとの評価元面積を重みにします。同じ定義・単位・面種別だけを集計し、欠落ID・対象面積率を併記します。パーツp95の平均は計算しません。失敗パーツの `S_design` がまだ保存されていなければ面積率はnull、全パーツ無効なら全体RMSもnullです。JSONにはNaN/Infinityを保存しません。

## 保存と失敗の扱い

各runは排他的に新規作成します。パーツ名をパスへ直接使わず、`part_000/` 等を割り当てます。各パーツに設定・入力識別情報・段階診断・traceback・状態・評価を残し、終了ごとにsummaryを原子的に更新します。表示なしではC++の標準出力も `run.log` へ記録します。

LSCM直後とLocal–Globalの各反復後に、初期の主な面の向きと逆になった三角形を調べます。最初に検出した時点で `status.json` に書き込み、失敗時も `summary.json` の該当パーツの `first_uv_flip` に残します。LSCM直後の反復番号は0です。同時に複数面が反転していた場合は、その枚数と、面番号が最小の1枚の詳細を記録します。面・頂点番号は `design_target.npz` の配列に対する0始まりの行番号です。3D位置は設計座標系での面の重心で、平面上の3頂点のUV座標も記録します。細分化なしで元メッシュの面との対応が検証済みの場合は、元メッシュの面番号も記録します。

```text
batch_results/run_.../
  config.json
  summary.json / summary.csv
  part_000/
    input_info.json / input_target.npz
    run.log / status.json
    parameterization.npz / design_target.npz
    sheet_opt.pkl.gz / final_surface.npz
    reload.log / reload_verification.json
    metrics.json / metrics_input_target.json / shape_error.png
    fabrication/
```

通常の例外はパーツ単位で記録し次へ進みます。`fail_fast` も指定できます。数値処理完了、各Newtonの `success`、全体収束の `unknown`、評価の有効性、製作出力、状態再読込検証を別に保存します。SCIPYラッパーは終了メッセージしか返さないため、全体収束の成功を推測しません。製作出力だけが失敗しても、それ以前の状態・距離評価を保持します。

現在の環境では既存 `sheet_optimizer.load()` 内の `pickle.load` がSIGSEGVになりました。検証は子プロセスに隔離し、signal・ログを記録して次へ進みます。`verify_saved_state=false` でその検証を省略できます。通常の再評価・表示には安全に読めるNPZを使います。`load_final_optimizer()` は既存ローダーが動く環境で最終平衡snapshotを復元する補助APIであり、現在の環境で読込成功は確認できていません。ネイティブdeserializeは元のcommitted平衡へ戻して再計算するため、NPZが厳密な最終形状の記録です。

現在は各パーツ全体を別プロセスで実行し、異常終了を記録して次へ進みます。保存済み最終形状があれば、別のworkerで距離評価を回収します。詳細は末尾の2026-10-25の対策を参照してください。

## 検証

軽量テスト：

```sh
PYTHONPATH=python:3rdparty/MeshFEM/python .venv/bin/python -m unittest discover -s tests -p 'test_inverse_design_batch*.py' -v
```

2026-10-22（日本時間）の確認結果：34件成功。入力と所属面の対応、共通変換、成分分離後のmetadata写像、MSH行の並び替え、不正入力、三角形内部への最近点、既知平行面距離、面積重み集計、無効値・失敗継続・保存先分離・途中成果の保持を検証しました。NumPy BVHと実際のMeshFEM距離APIの比較も通過しています。Notebookのschema検証と、クリーンな名前空間で既定の全コードセルの逐次実行（入力検査まで）も通過しています。

実データの `examples/positive.msh`（5731頂点・11079面）と `negative.msh`（5273頂点・10163面）を読み、`Downloads/full_sphere_cut/cut_metadata.json` とASCII元メッシュを指定した由来検証にも成功しました。双方とも境界辺381、境界ループ1、Euler特性1です。元ファイルは変更していません。

小規模な実ネイティブ統合確認：

```sh
PYTHONPATH=python:3rdparty/MeshFEM/python MPLCONFIGDIR=/tmp/inflatables-batch-mpl .venv/bin/python tests/inverse_design_batch_native_smoke.py --output-root /tmp/inflatables-batch-smoke-results
```

合成の49頂点・72面の曲面2パーツを、表示なしで最終再平衡・状態保存・双方向評価・PNG出力まで順次処理しました。最終Newtonは両方success、目標面積の評価率は100%でした。ただしLG100回、正則化各30回、設計最適化各2回、Loop細分化なし等の縮小設定であり、既定の高精度最適化の成功・設計収束の保証ではありません。例としてRMSは約2.10と2.07 `test_unit` でした。

両パーツの再読込検証はSIGSEGVを子プロセス内で記録しました。製作出力も実行しましたが、既存Shapely/GEOS処理の `TopologyException: found non-noded intersection` により失敗しました。出力先分離と、製作失敗後も評価・次パーツを保持できることは確認済みです。SVG製作出力の完了、既存APIの状態再読込、実データ2パーツの既定予算による完全最適化は未確認です。

元Notebookとの比較も、ソースを変更せず実際の数値セルを読み出して実行しました。

```sh
PYTHONPATH=python:3rdparty/MeshFEM/python .venv/bin/python tests/inverse_design_batch_reference_check.py --repeat-batch
```

比較スクリプトは同じ合成曲面・共通変換・縮小設定を、別プロセスで実行します。表示、製作、状態再読込はこの比較では無効です。workerでは `MESHFEM_NUM_THREADS=1`、`OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1` を設定し、乱数seedも揃えます。エネルギー・UV・最終位置の許容差は絶対1e-7・相対1e-7、体積は絶対1e-6・相対1e-7です。実測では主要エネルギー、UV、三角形接続、最終中央面位置、体積の差がすべて0で、同じバッチの再実行も差0でした。元NotebookのSHA256不変も検証しました。適用したソース置換と比較値を出力ディレクトリへ保存します。

複数スレッドの初回比較では微小なパラメータ化差から生成メッシュの接続差が生じ、厳しい許容差を通過しませんでした。その結果は成功扱いしていません。通常実行のスレッド数は変更せず、厳密な数値比較時だけ上記設定を使います。

このバッチは境界固定された独立パーツを扱います。接合後の形状・接合強度・圧力連成・最適切断位置は対象外です。

## 2026-10-25：カーネル停止への対策

実際のrunでは、最終再平衡と形状・optimizer保存後、製作出力の途中でカーネルが停止しました。別のrunでは2番目のパーツが輪郭抽出中に停止しています。再読込の検証だけを別プロセスにしても、そのほかのネイティブ処理のクラッシュはNotebookへ波及していました。

現在は `execution.isolate_parts=true` を既定にし、各パーツを新しいPythonプロセスで逐次処理します。Jupyterからネイティブ処理を直接呼ばず、workerの終了コード・signal・最後の段階を記録して次のパーツへ進みます。forkではなく新しいインタープリターを起動するため、パーツ間のネイティブ状態も共有しません。`worker.log` にfaulthandlerの出力、`run.log` に計算ログを残します。任意の `execution.part_timeout_seconds` は既定null（時間制限なし）です。`pipeline.display=true` の対話viewerを使う場合だけ、明示的に隔離を無効にする必要があります。

製作前に `pipeline_result.json` を追加保存します。workerが製作中に停止しても、別workerが保存済みNPZから距離評価を回収します。`status=failed` と製作失敗は維持し、数値処理の完了・回収済み評価とは区別します。ネイティブライブラリ内部の不具合そのものを修正したという意味ではありません。OS全体のメモリ不足やNotebookプロセス自体の強制終了からの保護は保証しません。

既存の中断runの最終形状も、最適化をやり直さずに回収できます。

```python
import inverse_design_batch as batch
summary = batch.recover_saved_part("/absolute/path/to/run_.../part_000")
print(summary["run_dir"])
```

`input_target.npz`、`design_target.npz`、`final_surface.npz`、`status.json` が必要です。新しい `recovery_.../` を作り、元runは変更しません。状態pickleのロードはせず、保存した中央面の誤差評価とPNGを生成します。その後Notebookの結果一覧・可視化セルで `summary` を利用できます。

修正後は軽量テスト37件に成功しています。意図的に子プロセスをSIGSEGV終了させ、親が生存して評価を回収し、次パーツを処理する回帰テストを含みます。小規模2パーツの実ネイティブ逆設計も、新しい隔離方式で評価まで完了しました。また、実際の最新中断runのpositiveパーツを再最適化せず回収し、10000サンプルの距離評価・PNG出力に成功しました。実際の2パーツを既定予算で最初から再計算する検証は今回行っていません。

## 保存結果の統合可視化（第三弾）

`InverseDesignBatch.ipynb` の末尾に「保存結果の統合可視化」を追加しました。**この節だけを順番に実行します。前の逆設計セルは不要です。既存の `RUN_BATCH=True` は保持しているため、可視化のために全セル実行しないでください。** 既存16セルのsource・ID・設定・出力・Notebookメタデータを保持し、専用tag `integrated-visualization` を持つ10セルだけを追加しています。

最初のbootstrapセルを実行後、設定セルの `vis_run_dir` に表示したいrunフォルダを明示してください。例えば今回確認した保存結果は次です。

```python
vis_run_dir = vis_root / "python/Demos/batch_results/run_20261025T035818Z_vvk9p5tn"
```

次に読込・検査セル、統合viewerセルを実行します。1つの共有シーンでpositive/negativeと、灰色・半透明の元の未分割目標面を表示できます。パーツ別表示切替、全表示／全非表示、元目標の表示と不透明度、中心面／上下膜／片側膜、パーツ色／中心面の誤差色、カメラリセットを用意しています。表示切替では視点・相対配置・共通色範囲を変えません。狭いNotebook領域ではcanvasを表示幅へ縮小します。

保存NPZとJSONだけを使います。`run_batch`、`run_pipeline`、`sheet_optimizer.load`、`load_final_optimizer`、pickle/native状態復元、再膨張、再平衡は呼びません。欠損した形状を最適化や別runから補充する処理もありません。閉じる／再表示する場合は `vis_viewer.close()` でcallbackとwidgetを解放します。Notebookのviewerセルを再実行すると、前のviewerを閉じて置き換えます。

### 追加したPython APIと保存形式

新しい3モジュールへ処理を分離しています。

- `python/inverse_design_batch_visualization.py`：公開入口、距離キャッシュ、保存指標の照合、全体集計、新規レポート・静止プレビューの書出し。
- `python/inverse_design_batch_visualization_data.py`：明示runの読込、パーツIDと移設パスの対応、形状・段階・共通変換の検証、元目標の照合、上下膜の遅延読込。
- `python/inverse_design_batch_visualization_viewer.py`：既存のMeshFEM `TriMeshViewer`／`RawMesh`、pythreejs、ipywidgetsを使う共有シーンとUI。

公開呼出し例は次のとおりです。

```python
import inverse_design_batch_visualization as batch_vis
vis_saved = batch_vis.load_saved_run(run_dir, path_replacements={})
vis_data = batch_vis.prepare_scene_data(vis_saved, original_mesh=None,
    coordinates="design", surface_mode="mid_surface", target_kind="S_design")
batch_vis.compute_display_distances(vis_data, sample_count=None, seed=None)
vis_viewer = batch_vis.build_integrated_viewer(vis_data)
display(vis_viewer.widget)
```

`load_saved_run` はschema v1の `summary.results[].part_id/output_dir` を入口にし、行番号やディレクトリ名から論理IDを作りません。`summary.part_count` と結果一覧がrunの対象範囲です。`config.parts` の件数から表示対象を増やしません。`status=failed` でも、製作前に保存した最終NPZと最終再平衡後の根拠が有効なら利用します。段階不明の旧データは表示できても集計へ含めず、欠損・不正形状は理由付きで一覧に残します。全件無効ならエラーとして診断します。

`np.load(..., allow_pickle=False)` で、`final_surface.npz` の `vertices/faces` を中心面として読みます。中心面だけの表示では上下膜・平衡変数は展開しません。膜を要求したときに `upper_vertices/lower_vertices/fused_vertices` を読み、配列長・有限性・中心面との中点一致・融着部の一致を検査します。退化面や不正indexは黙って削除しません。最終NPZの内容が途中で変わった場合は読込し直すよう診断します。

下膜の面向きは `InflatableSheet.cc::visualizationMesh` の向き反転に合わせています。上下膜同時表示では、3頂点すべてが融着され、上下座標が厳密に一致する下膜の重複三角形だけを描画用copyから除外します。保存データの面・頂点、切断境界は変更しません。上下はsheet 0/1であり、世界座標のzで再分類しません。

### 座標・元目標・指標

保存済みの `common_transform.scale/translation` と単位・参照元を照合します。既定の `coordinates="design"` はNPZをそのまま使い、元目標に同じ保存変換を一度だけ適用します。`coordinates="input"` は全保存形状を逆変換し、距離を1/s、面積を1/s²へ換算します。bboxからの変換再推定、パーツ別正規化、ICP、製作scaleの適用はありません。意味が整合しない変換のパーツを共通シーンへ黙って混ぜません。

元目標は明示した `original_mesh` またはrunの `config.original_mesh` を使用し、保存された参照元SHA256があれば照合します。既存のASCII／バイナリMSH 2.2三角形reader `inverse_design_batch_inputs.read_msh22` を再利用します。元目標が不明・不一致なら重ね合わせを無効にして診断し、パーツ目標集合を元目標と偽りません。移設時は `path_replacements={"/old/root": "/new/root"}` を指定できます。run内の対応ファイルを使う場合も同じrunと保存part_idを照合し、採用パスを記録します。

初期表示の灰色面は全体配置を見るための未分割目標です。誤差の探索先は常に各パーツの `design_target.npz`（`S_design`）です。`target_kind="S_input"` なら細分化前のパーツ目標と別評価します。全体目標への距離へ置き換えません。

中心面の頂点ごとに、既存 `triangle_surface_closest_points(points, V, F)` の戻り値 `(closest_points, distances, face_indices)` を使って三角形面距離を再計算します。MeshFEMの幾何探索が使えなければ既存NumPy BVHを使用します。色の頂点間補間は表示用の近似であり、主指標は別途 `evaluate_shape_error` の面積一様サンプルによる双方向RMS・p95・標本最大です。膜では中心面の誤差を流用せず、パーツ色だけを提供します。

保存指標には形状ハッシュがないため、同じ保存seed・サンプル数で現在の保存形状と対応目標を再評価し、定義・単位・面種別・目標・数値を照合します。一致した値は `saved_validated`、一致しない場合や明示再評価は `recomputed` として表示します。元のmetricsを上書きしません。`sample_count/seed=None` は保存条件を採用し、保存条件がない場合は10000/0です。指定したsampling条件は色切替でも維持します。

全パーツ共通のviridisと色範囲を使います。既定は0〜全対象の有限な最大頂点距離、全距離0でも正の範囲を与えます。手動上限ではクリップされた頂点数を表示します。表示切替では色範囲と集計範囲を変更しません。集計は `aggregate_results` の方向別評価元面積による重み付きRMSで、欠落ID・評価済み目標面積率を併記します。p95の単純平均は算出しません。最適化Fittingエネルギーを距離に使いません。今回の保存状態の最終吸引重みは1e-8であり、無吸引とは呼びません。

### 任意の追加出力

`vis_export_dir` に元runの外の未使用ディレクトリを明示すると、次を保存します。

```text
visualization_results/<new_id>/
  visualization_config.json
  load_report.json
  metrics_visualization.json
  display_distances.npz
  distance_domains.json
  preview.png
```

ファイル識別情報／ハッシュ、入力run、座標・変換・単位・目標種別、選択面、色範囲、backend、表示用距離のdomain、sampling条件、欠落理由を保存します。メモリ内キャッシュのキーは頂点・接続・目標の内容、モード・座標・単位、評価実装ハッシュ、評価条件から作り、パスや更新日時だけで使い回しません。静止 `preview.png` は中心面と元目標の確認用で、対話viewerの画面保存や上下膜画像とは別です。陰影計算を使わず生成します。既存出力ディレクトリと元runへの書出しは拒否します。

### 確認結果

2026-10-25に実run `run_20261025T035818Z_vvk9p5tn` を使い、positive（12045頂点・23760面）とnegative（10786頂点・21261面）の両方を読めること、最終段階の根拠、製作失敗・収束unknownが保持されることを確認しました。元目標のSHA256も一致し、保存変換はs=120、t=[0,0,120]です。中心面forward RMSはpositive約2.601974、negative約8.629444、全体約6.116708 design_unitで保存値と一致しました。これらは今回のrunの測定値であり実装の固定値ではありません。

自動検証は既存37件＋追加28件の計65件に成功しました。新規プロセスでsolver・pickle・widgetの初期化を禁止した読込／距離評価、移設・キャッシュ無効化、指標不一致、欠損・破損・段階不明、中心面／上下膜、面積集計、元ファイルのハッシュ保護、追加節だけのクリーンな名前空間での実行を含みます。Python側widget操作とブラウザでの実描画は区別して確認しています。

```sh
PYTHONPATH=python:3rdparty/MeshFEM/python .venv/bin/python -m unittest discover -s tests -p 'test_inverse_design_batch*.py' -v
```

既存16セル、既存数値モジュール、元の `InverseDesign.ipynb`、C++、入力、元runのファイルは保持しています。今回の機能の検証のために逆設計を再実行していません。任意のOffscreenRendererがない旨の既存viewerのメッセージは、pythreejsの対話描画を妨げません。

ブラウザでの確認は、一時JupyterLabと保存済み実runの2パーツで実施しました。共有シーンへの同時表示、マウスの回転・ホイール拡大、全表示／全非表示、パーツ個別切替、元目標の表示切替、不透明度0.20→0.45、中心面／上下膜、誤差色と共通凡例、カメラリセットを実操作しました。上下膜では中心面の誤差色が選べないことも確認しています。出力領域の狭い画面でもcanvas全体が収まる表示を確認しました。既存backendの任意OffscreenRendererの不足以外に、描画を妨げる依存不足はありませんでした。
