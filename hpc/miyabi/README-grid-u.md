# 投影比 u でグリッド探索を行う

Miyabi-Cで `u` を使う場合は、`hpc/miyabi/grid-all-u.pbs` を投入します。切断、境界補正、事前検査、逆設計、製作用SVG、比較レポートの処理は既存の一括ジョブと共通です。

## 設定

`experiments/plane_cut_grid_u_settings.example.json` の `grid.offset` を使います。

```json
"offset": {"mode": "projection_fraction", "values": [0.5]}
```

`u` はBOと同じ、メッシュを切断面の法線方向に投影した範囲内での位置です。`[0.5]` なら、方位角と仰角の組ごとに投影範囲の中央で切ります。複数のオフセット断面を探索するには、`[0.25, 0.5, 0.75]` のように指定します。設定できる範囲は `0 ≤ u ≤ 1` です。両端では有効な分割が得られず、事前検査で棄却されることがあります。

BOと角度を揃えて比較する場合は、グリッド側の角度も `0 ≤ φ < 360°`、`0 ≤ ψ ≤ 90°` に揃えます。比較したい固定 `u` は、BO側の `u_bounds` に含めます。BOの既定値は `[0.05, 0.95]` です。

## 投入と再開

転送用アーカイブには `u` 版ジョブと設定が含まれます。Macのリポジトリ直下からIpomoea-01へ送ります。

```bash
scp results-miyabi/inflatables-grid-u.tar.gz w14007@ipomoea01.cc.u-tokyo.ac.jp:
```

アーカイブを作り直すときは、別名の出力先を `pack-source.sh` に渡します。

```bash
bash hpc/miyabi/pack-source.sh results-miyabi/inflatables-grid-u-next.tar.gz
```

Miyabi-Cで `d` 版とは別の作業ディレクトリに展開します。`PROJECT` は `show_token` に表示されるプロジェクトコードです。

```bash
PROJECT=gw14
WORK="/work/$PROJECT/$USER/Inflatables-grid-u"
ARCHIVE="/common1/home/$USER/inflatables-grid-u.tar.gz"
test -f "$ARCHIVE" && mkdir "$WORK" && cd "$WORK" && tar -xzf "$ARCHIVE"
```

展開したディレクトリでPython環境と切断・逆設計モジュールをビルドします。 [ビルド手順](README.md#2-miyabi-c-で展開してビルド)

Miyabi-Cでビルドしたリポジトリの直下から投入します。

```bash
qsub -W "group_list=$PROJECT" hpc/miyabi/grid-all-u.pbs
```

別名の設定ファイルを使う場合は、`MIYABI_INPUT` でそのファイルを指定します。既定の実験保存先は `experiments/plane_cut_grid_u/` です。

```bash
qsub -W "group_list=$PROJECT" \
  -v "MIYABI_INPUT=experiments/my_grid_u_settings.json" hpc/miyabi/grid-all-u.pbs
```

中断した実験を再開するときは、前のジョブが終わったことを確認し、ログに記載された実験ディレクトリを `FULL` に指定します。

```bash
FULL=experiments/plane_cut_grid_u/experiment_実際の名前
qsub -W "group_list=$PROJECT" -v "MIYABI_EXPERIMENT=$FULL" hpc/miyabi/grid-all-u.pbs
```

## レポートの閲覧

ログ `results-miyabi/jobs/<ジョブID>/job.log` の `report_dir` で、レポートの保存先を確認します。Macに回収した実験を閲覧する場合は [PlaneCutGridSearchUReadOnly.ipynb](../../python/Demos/PlaneCutGridSearchUReadOnly.ipynb) を使います。オフセット断面は `u` で選べます。Macで新しく実験する場合は [PlaneCutGridSearchU.ipynb](../../python/Demos/PlaneCutGridSearchU.ipynb) を使います。 [実験データの回収手順](README.md)
