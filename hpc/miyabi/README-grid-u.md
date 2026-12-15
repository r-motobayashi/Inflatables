# Miyabi-Cで u のグリッド探索を実行する

Macで更新した設定JSONを転送し、Miyabi-Cで候補並列数を指定して一括ジョブを投入し、完成した実験フォルダをMacに回収します。既に展開・ビルド済みの `/work/gw14/w14007/Inflatables-grid-u` を使います。一括ジョブは、切断・境界補正と事前検査、逆設計、製作用SVGの出力、比較レポート作成を行います。

> **毎回置き換える値**
>
> - `__RUN_TAG__` は今回の設定を識別する名前です。例は `20261215-u05-w24` です。半角英数字・ハイフン・アンダースコアを使い、MacとMiyabi-Cで同じ値を指定します。
> - `WORKERS=24` の `24` は、同時に逆設計する候補数の例です。使いたい数に変更します。
> - `__JOB_ID__` と `__TRANSFER_NAME__` は、各コマンドが表示した実際の値に置き換えます。

## 1. Macで設定JSONを編集して転送する

Macの [設定JSON](../../experiments/plane_cut_grid_u_settings.example.json) を編集・保存します。`grid.offset.mode` は `projection_fraction` にし、`grid.offset.values` に使いたい `u` を入れます。`[0.5]` なら、方位角・仰角の組ごとに法線方向の投影範囲の中央で切ります。複数断面を調べる場合は `[0.25, 0.5, 0.75]` のように指定します。範囲は `0 ≤ u ≤ 1` です。

BOのGP断面と比較する場合は、同じ元メッシュを使い、方位角・仰角もBO側の範囲に揃えます。固定する `u` はBO側の `u_bounds` に含めます。

**Macのターミナル**

```bash
cd /Users/ryosukemotobayashi/Inflatables

RUN_TAG='__RUN_TAG__'
SETTINGS_NAME="plane_cut_grid_u_settings.${RUN_TAG}.json"

scp experiments/plane_cut_grid_u_settings.example.json \
  "w14007@ipomoea01.cc.u-tokyo.ac.jp:$SETTINGS_NAME"
```

この操作で、その時点のJSONが転送されます。条件を変えてもう一度投入するときは、新しい `RUN_TAG` を使います。既に待機中のジョブが読む設定ファイルを上書きする心配がありません。

## 2. Miyabi-Cで配置し、探索計画を確認する

**Miyabi-Cのターミナル**。Macと同じ `RUN_TAG` を指定します。

```bash
cd /work/gw14/w14007/Inflatables-grid-u

RUN_TAG='__RUN_TAG__'
SETTINGS_NAME="plane_cut_grid_u_settings.${RUN_TAG}.json"
SETTINGS="experiments/$SETTINGS_NAME"

test ! -e "$SETTINGS" &&
  cp "/common1/home/w14007/$SETTINGS_NAME" "$SETTINGS" &&
  PYTHONPATH="$PWD/python:$PWD/3rdparty/MeshFEM/python" \
  .venv/bin/python hpc/miyabi/grid.py plan "$SETTINGS"
```

設定を `experiments/` に置くのは、`original_mesh` や `campaign_template` の相対パスを保つためです。コマンドは既存の同名JSONがある場合にコピーを止めます。その場合は、新しい `RUN_TAG` で手順1から進めます。

`plan` の `settings_path`、`original_mesh`、`raw_grid_points`、`unique_candidates` を確認します。方位角36 × 仰角19、`u=0.5` 固定の設定例では、**684格子点、重複整理後631候補**です。設定を変更した場合は、変更後の件数と照合してください。`plan` は切断や逆設計を開始しません。

## 3. 候補並列数を指定して新規投入する

**手順2と同じMiyabi-Cのターミナル**

```bash
WORKERS=24

JOB_ID=$(qsub -W group_list=gw14 \
  -v "MIYABI_INPUT=$SETTINGS,MIYABI_CANDIDATE_WORKERS=$WORKERS" \
  hpc/miyabi/grid-all-u.pbs) &&
  printf 'JOB_ID=%s\n' "$JOB_ID"
```

- `MIYABI_CANDIDATE_WORKERS` は、**1ノード内で同時に逆設計する候補数の上限**です。省略時は16候補です。候補の総数はJSONのグリッド設定で決まります。
- JSONの `campaign_overrides.execution.threads` は、**1候補あたりの計算用スレッド数**です。現在のサンプル設定は1です。
- 投入前の仮想環境の有効化は不要です。ジョブは作業ディレクトリの `.venv/bin/python` を使います。JSONや候補並列数だけを変える場合は、再ビルドも不要です。
- 全候補がノードのメモリを共有します。`24` は指定方法の例なので、用いる値は実行条件に合わせて決めます。

表示された `JOB_ID` は `.opbs` まで含めて控えます。ジョブが実行を開始すると、ログに `Designing ... with up to 24 concurrent candidates` のように設定した並列数が表示されます。

## 4. ジョブ終了とレポートの保存先を確認する

**Miyabi-C**。再ログインした場合は作業ディレクトリに移動し、`JOB_ID='__JOB_ID__'` を設定します。

```bash
qstat "$JOB_ID"
LOG="$PWD/results-miyabi/jobs/$JOB_ID/job.log"
```

待機中はログファイルがまだないことがあります。ジョブ開始後は `tail -F "$LOG"` で経過を確認できます。`Ctrl+C` でログの追跡を終えても、ジョブはMiyabi-Cで続きます。終了済みのジョブは `qstat -H` で履歴を確認できます。

```bash
tail -n 50 "$LOG"

FULL=$(sed -n 's/^[[:space:]]*"experiment_dir":[[:space:]]*"\([^"]*\)".*/\1/p' "$LOG" | tail -n 1)
REPORT_DIR=$(sed -n 's/^[[:space:]]*"report_dir":[[:space:]]*"\([^"]*\)".*/\1/p' "$LOG" | tail -n 1)
printf 'Experiment: %s\nReport: %s\n' "$FULL" "$REPORT_DIR"

test -n "$REPORT_DIR" && ls -lh "$REPORT_DIR/GRID_COMMITTED" "$REPORT_DIR/grid_summary.csv"
```

完了時はログに `report_dir` が表示され、その中に `GRID_COMMITTED` と `grid_summary.csv` があります。保存先の既定は `experiments/plane_cut_grid_u/experiment_...` です。順位や3D形状を見るには、`campaign_...` と `report_...` を含む **`experiment_...` フォルダ一式**を回収します。

### 時間上限で途中停止した場合

`Design paused` または `exit_code=130` が出た場合は、前のジョブの終了を確認し、ログの `experiment_dir` に出た絶対パスを `FULL` に設定します。同じ実験を再開するときも、候補並列数を変更できます。新規投入用の `MIYABI_INPUT` の代わりに `MIYABI_EXPERIMENT` を指定します。

```bash
FULL='__EXPERIMENT_ABSOLUTE_PATH__'
WORKERS=24

test -f "$FULL/campaign_ref.json" &&
  qsub -W group_list=gw14 \
    -v "MIYABI_EXPERIMENT=$FULL,MIYABI_CANDIDATE_WORKERS=$WORKERS" \
    hpc/miyabi/grid-all-u.pbs
```

再開後は **新しいジョブID** のログを確認します。`campaign_ref.json` の作成前に停止した場合は、手順3の新規投入を使います。途中版のレポートだけを作りたい場合は、同じ実験の逆設計ジョブが終了してから `grid-report` を投入します。 [途中版レポート・再開の詳細](README.md)

## 5. 実験フォルダをMacにダウンロードする

### Miyabi-CでIpomoea-01にコピー

ジョブ終了後、手順4の `FULL`、`LOG`、`JOB_ID` を設定した状態で実行します。途中までの実験を退避する場合もコピーできますが、ノートブックで結果を見るには完成したレポートが必要です。

```bash
test -n "$FULL" && test -d "$FULL" && du -sh "$FULL"
```

```bash
test -n "$FULL" && test -d "$FULL" && test -f "$LOG" &&
  STAGE=$(mktemp -d "/common1/home/w14007/miyabi-u-${JOB_ID}-XXXXXX") &&
  cp -r "$FULL" "$STAGE/" &&
  cp -p "$LOG" "$STAGE/" &&
  printf 'TRANSFER_NAME=%s\n' "${STAGE##*/}"
```

`TRANSFER_NAME=...` が表示されたらコピー完了です。`=` の右側だけを控えます。

### Macでダウンロード

```bash
cd /Users/ryosukemotobayashi/Inflatables

TRANSFER_NAME='__TRANSFER_NAME__'
mkdir -p results-miyabi &&
  test ! -e "results-miyabi/$TRANSFER_NAME" &&
  scp -r "w14007@ipomoea01.cc.u-tokyo.ac.jp:$TRANSFER_NAME" results-miyabi/
```

回収先は `results-miyabi/<転送フォルダ名>/experiment_...` です。`test ! -e` は同名の回収先への上書きを防ぎます。再度回収するときは、Miyabi-C側で新しい転送フォルダを作れば別名で取得できます。

[PlaneCutGridSearchUReadOnly.ipynb](../../python/Demos/PlaneCutGridSearchUReadOnly.ipynb) の `RESULT_EXPERIMENT_DIR` に回収した実験の絶対パスを、`REPORT_PATH` に `report_dir` の末尾にある `report_...` の名前を指定します。3Dビューで目標形状を重ねる場合は、`ORIGINAL_MESH_PATH` に同じ元メッシュのMac上のパスを入れます。Macで新しい実験を実行する場合は [PlaneCutGridSearchU.ipynb](../../python/Demos/PlaneCutGridSearchU.ipynb) を使います。

## 初回の展開・ビルドが必要な場合

**Macのリポジトリ直下**から初回用アーカイブを転送します。

```bash
scp results-miyabi/inflatables-grid-u.tar.gz w14007@ipomoea01.cc.u-tokyo.ac.jp:
```

アーカイブを作り直す場合は、別名の出力先を指定できます。

```bash
bash hpc/miyabi/pack-source.sh results-miyabi/inflatables-grid-u-next.tar.gz
```

**Miyabi-C**で転送したアーカイブを展開します。別名で転送した場合は `ARCHIVE` を合わせます。

```bash
WORK=/work/gw14/w14007/Inflatables-grid-u
ARCHIVE=/common1/home/w14007/inflatables-grid-u.tar.gz
test -f "$ARCHIVE" && mkdir "$WORK" && cd "$WORK" && tar -xzf "$ARCHIVE"
```

展開先で `.venv` を作り、`hpc/miyabi/build.sh` を実行します。 [展開・ビルド手順](README.md#2-miyabi-c-で展開してビルド)
