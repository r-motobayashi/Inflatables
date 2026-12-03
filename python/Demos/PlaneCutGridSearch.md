# 平面切断のグリッド探索

[PlaneCutGridSearch.ipynb](PlaneCutGridSearch.ipynb) で、入力MSHを指定した平面の集合で切断し、膨張後の中央面の形状誤差を比較します。

## 準備と実行

- Inflatablesの作業ディレクトリからJupyterを起動し、ネイティブ依存が入った `Inflatables Python 3.10` カーネルを選びます。既存の環境とカッターの準備は [InverseDesignBatch.md](InverseDesignBatch.md) と [mesh_plane_cut/README.md](../../mesh_plane_cut/README.md) を参照してください。
- 3D散布図とヒートマップを表示する場合は、使用するカーネルの環境にPlotlyを追加します。リポジトリの仮想環境では `uv pip install --python .venv/bin/python plotly` を実行し、カーネルを再起動します。Plotlyがない環境でも、順位・診断表とSVGの確認を利用できます。形状ビューは既存の `ipywidgets` と `pythreejs` を使います。
- [例示JSON](../../experiments/plane_cut_grid_settings.example.json) をコピーし、`SETTINGS_PATH` に指定します。三角形MSH、`phi_deg`、`psi_deg`、`offset.values` を指定します。オフセットの `input_length` は入力メッシュの長さ単位、`bbox_fraction` は入力bbox対角長に対する比です。例示JSONはオフセットを0に固定し、重複を除いた6候補を試します。
- 相対パスは、設定またはテンプレートのうちパスを書いたファイルの位置が基準です。`campaign_overrides` で共通変換、パラメータ化、逆設計、計算予算、タイムアウト、サンプル数、評価seedを調整できます。製作出力は新規Experimentで有効です。
- プレビューを確認し、`PREPARE` を有効にして切断・境界補正・事前検査を行います。新しいExperimentのパスを `EXPERIMENT_DIR` に入れ、`EXECUTION = "run"` で逆設計します。同じExperimentの中断分は `"resume"` で再開します。実パーツ数が予算を超えた場合は、小さい格子または調整した予算で新しいExperimentを作成します。
- `REPORT_EXPERIMENT_DIR` を指定して `COMPARE` を有効にすると、評価と比較表が新しいレポートに保存されます。

## 切断境界の補正

新しいグリッド探索では、`campaign_overrides.cutter.repair_boundary` の既定は `true` です。設定を `false` にすると、元の切断メッシュを使って逆設計します。補正の有無を変える場合は、新しいExperimentを作成してください。

事前検査では、候補ごとに正側・負側の共有境界を補正し、補正前後でパーツが一対一に対応することを確認します。**補正後のメッシュを事前検査と逆設計に使い、補正前のメッシュを誤差評価の目標面として保存**します。補正やパーツ照合に失敗した候補は理由付きで棄却します。

## 保存結果を開く

共通セットアップを実行し、`RESULT_EXPERIMENT_DIR` と `REPORT_PATH` を指定します。保存済みレポートから、比較グループと `OFFSET_INDEX` を選びます。主指標は、目標面と最終中央面の面積重み付き双方向RMSを設計座標での元bbox対角長で割った値です。Observedは完全な形状と被覆が確認できた候補の暫定順位です。Verifiedには平面展開・設計パスの収束と保存済み実行条件の根拠も必要です。

候補を選ぶと、パーツを同じ座標系に配置した統合ビューが開きます。中央面・上下膜と目標面を切り替えられます。`EXPORT = True` のセルで対象候補の全パーツの製作用SVGをZIPに収めます。採用したパーツのSVGが欠けている場合は、該当パーツと理由を確認できます。ZIPには切断面、正負の対応、設定、採用元、各SVGのSHA-256を含めます。

選択対象は指定した有限グリッドです。等角間隔では極付近に法線が密集します。統合ビューは各パーツの独立逆設計を同じ座標に表示します。接合後の平衡や継ぎ目の品質は別途検証が必要です。

## 小規模な動作確認

リポジトリのルートで次を実行します。出力先には新しいディレクトリ名を指定してください。9×9の曲面に2つの有効な切断と1つの範囲外の切断を指定し、逆設計、レポート、SVG出力、部分再開を確認します。実測結果と各成果物のパスは出力先の `verification.json` に保存されます。

```sh
PYTHONPATH=python:3rdparty/MeshFEM/python .venv/bin/python \
  tests/plane_cut_grid_search_native_check.py \
  --output-root experiments/results_plane_grid_smoke --partial-resume
```

`--geometry-cache` を加えると、製作を無効にして計算したキャッシュを再利用し、順位とSVGの完備判定を確認します。`--worker-failures` を加えると、候補プロセスのシグナル終了・タイムアウトと再試行を確認します。後者では `ps` でプロセスの終了状態を調べます。
