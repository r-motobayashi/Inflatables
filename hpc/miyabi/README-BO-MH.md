# Miyabi-CでバッチBOとMH候補探索を実行する

## 1. Macで設定とアーカイブを準備する

Inflatables直下で設定例をコピーし、コピーを編集します。コピーと設定例は同じ `experiments` ディレクトリに置くと、入力ファイルへの相対パスをそのまま使えます。

```bash
SETTINGS=experiments/plane_cut_bayesian_optimization_mh_settings.json
cp -n experiments/plane_cut_bayesian_optimization_mh_settings.example.json "$SETTINGS"
```

| 設定 | 意味 |
| --- | --- |
| `max_attempts` | BOの試行予算 |
| `batch_size`、`parallel_candidates` | BOの提案バッチサイズ、逆設計の同時実行上限 |
| `mh.top_start_points` | BOで得た有効な実測RMSから、小さい順に選ぶ出発点数 |
| `mh.max_attempts` | MHで新しく選んだ平面の逆設計予算。逆設計に失敗した試行も数える |
| `mh.parallel_candidates` | MHで同時に逆設計する候補数の上限 |
| `threads` | 1候補あたりのスレッド数 |

方位角・仰角・`u` を探索するため、`fixed_parameters` は `{}` にします。第2段階をMHにする設定では `local_grid` を省略します。候補選定時は正規化した3変数の箱全体から一様に提案します。GPの予測平均RMSの空間標準偏差を固定seedで生成した1,024点から見積もり、対数密度の尺度に使います。出発点には利用できる観測数までを使います。最終GPを作れない場合は、BO段階の結果まで保存します。候補の選定には有限の提案上限があり、予算に届かなかった場合は集まった候補を評価します。理由と計画は `mh_plan.json` に保存します。

編集を保存したら、アーカイブを作成し、表示されたSHA-256を控えます。

```bash
ARCHIVE=inflatables-bo-mh-miyabi-c.tar.gz
mkdir -p results-miyabi
bash hpc/miyabi/pack-source.sh "results-miyabi/$ARCHIVE" --bo-settings "$SETTINGS" &&
  shasum -a 256 "$SETTINGS"
```

既存のBO手順に沿ってアーカイブを転送し、新しいMiyabi-C作業ディレクトリへ展開します。環境が未準備の場合はBO手順の環境作成とビルドを済ませます。 [転送・環境作成手順](README-BO.md)

## 2. Miyabi-Cでemceeを追加し、設定を確認する

Miyabi-Cの作業ディレクトリ直下で実行します。emceeはBO用Pythonに入れます。

```bash
BO_ENV="$PWD/experiments/plane_cut_bo_env"
"$BO_ENV/bin/python" -m pip install --no-deps 'emcee==3.1.6' &&
  "$BO_ENV/bin/python" -c 'from emcee.moves import MHMove; print(MHMove.__name__)'
```

`PROJECT` を所属グループ、`SETTINGS_SHA` をMacで控えた値に設定します。

```bash
PROJECT=YOUR_PROJECT
SETTINGS=experiments/plane_cut_bayesian_optimization_mh_settings.json
SETTINGS_SHA=YOUR_MAC_SETTINGS_SHA256
BO_INPUT="MIYABI_BO_SETTINGS=$SETTINGS,MIYABI_BO_SETTINGS_SHA256=$SETTINGS_SHA"
printf '%s  %s\n' "$SETTINGS_SHA" "$SETTINGS" | sha256sum --check -
```

ジョブ投入時にMHの並列数を上書きする場合は、チェック用と本番の両方で以下のように同じ値を使います。JSONの値を使う場合は上の `BO_INPUT` を使います。CPU割り当ては各段階で実際に使う最大候補数に `threads` を掛けた値と照合されます。

```bash
MH_WORKERS=4
BO_INPUT="MIYABI_BO_SETTINGS=$SETTINGS,MIYABI_BO_SETTINGS_SHA256=$SETTINGS_SHA,MIYABI_BO_MH_PARALLEL_CANDIDATES=$MH_WORKERS"
```

## 3. 実行するときのコマンド

```bash
qsub -W "group_list=$PROJECT" -q debug-c -l walltime=00:30:00 \
  -v "$BO_INPUT,MIYABI_BO_CHECK_ONLY=1,MIYABI_BO_WALLTIME_SECONDS=1800,MIYABI_BO_STOP_RESERVE_SECONDS=300" \
  hpc/miyabi/bo.pbs
```

表示されたジョブIDを指定して、チェックの結果を読みます。

```bash
JOB_ID=YOUR_CHECK_JOB_ID
grep -E 'check_only=passed|exit_code=' "results-miyabi/bo-jobs/$JOB_ID/job.log"
```

`check_only=passed` と `exit_code=0` を確認してから、同じ `BO_INPUT` で本番を投入します。

```bash
qsub -W "group_list=$PROJECT" -v "$BO_INPUT" hpc/miyabi/bo.pbs
```

停止・再開は既存のBOと同じ手順です。確定済みの候補は保存し、MHの候補リストを保存済みなら再開時に引き継ぎます。再開は最初のジョブで確定した設定を使うため、並列数の上書きは新規ジョブで指定します。 [停止・再開手順](README-BO.md#3-投入と進捗確認)

## 4. Macに戻して結果を見る

本番の `job.log` の `portable_run=` に表示された `bo_…` フォルダを、既存のBO手順でフォルダごとMacにダウンロードします。閲覧用Notebookの **BO run** に、その絶対パスを指定して **Browse results** を押します。 [ダウンロード手順](README-BO.md#4-macに戻して閲覧する) · [BO＋MH閲覧用Notebook](../../python/Demos/PlaneCutBayesianOptimizationMHReadOnly.ipynb)
