# 非対称ひょうたんのグリッド探索を Miyabi-C で実行する

ベイズ最適化の投入と結果回収には [平面切断BOの手順](README-BO.md) を使います。

本番ジョブ `hpc/miyabi/grid-all.pbs` は、非対称ひょうたんの `examples/asymmetric_gourd.msh` と `experiments/plane_cut_grid_settings.example.json` を使います。格子点7,581個から重複を除いた3,234候補の切断と境界補正 `qem-flip` を行い、事前検査を通った候補の逆設計と製作用SVGの生成、比較レポートの作成までを順に進めます。1候補に割り当てるスレッド数は1です。

この手順は Mac から Ipomoea-01 にファイルを転送し、Miyabi-C のログインノードで `/common1` から `/work` に展開する構成です。計算ジョブと環境は Miyabi の `/work` に置きます。[Ipomoea-01 のアクセス表](https://www.cc.u-tokyo.ac.jp/supercomputer/ipomoea01/service/access.php) · [Miyabi のファイルシステム](https://www.cc.u-tokyo.ac.jp/public/VOL27/No1/90_202501-all.pdf)

## 1. Mac から転送

Macのターミナルで、Inflatablesの直下から実行します。公開鍵接続で別名の秘密鍵を使っている場合は、`scp -i` にその鍵を指定します。

```sh
ARCHIVE=results-miyabi/inflatables-gourd-20261201-miyabi-fixed.tar.gz
scp "$ARCHIVE" w14007@ipomoea01.cc.u-tokyo.ac.jp:
```

## 2. Miyabi-C で展開してビルド

Miyabi-C の SSH 接続、またはブラウザの Open OnDemand にある **Shell Access → Miyabi-C** を使います。Open OnDemand は Miyabi 利用支援ポータルと同じパスワードと OTP を使います。[公式のブラウザ接続手順](https://www.cc.u-tokyo.ac.jp/events/lectures/282/20261009_OnlineClass.pdf#page=5)

以下は **Miyabi-Cのターミナル**で実行します。`YOUR_PROJECT` は `show_token` の `Project` に表示される対象グループ名に置き換えます。旧版のソースと実験を保つため、新しい `WORK` に展開して切断ツールと逆設計モジュールをビルドします。

```sh
show_token
PROJECT=YOUR_PROJECT
ARCHIVE=inflatables-gourd-20261201-miyabi-fixed.tar.gz
WORK="/work/$PROJECT/$USER/Inflatables-gourd-20261201-miyabi-fixed"

ls -lh "/common1/home/w14007/$ARCHIVE" &&
  mkdir -p "/work/$PROJECT/$USER" &&
  mkdir "$WORK" && cd "$WORK" &&
  tar -xzf "/common1/home/w14007/$ARCHIVE"
```

`conda` が見つからない場合は `show_module | grep -i -A 5 miniforge` で Miyabi-C ログイン側のモジュール名を確認し、表示された名前を `module load` します。初回の環境作成では conda-forge への接続が必要です。ビルド時の CMake 依存ソースはアーカイブに同梱されています。[Miyabi の提供ソフトウェア](https://www.cc.u-tokyo.ac.jp/supercomputer/miyabi/system.php)

```bash
eval "$(conda shell.bash hook)"
mkdir -p results-miyabi
conda env create --prefix "$PWD/.venv" --file hpc/miyabi/environment.yml &&
  conda activate "$PWD/.venv" &&
  conda list --explicit > results-miyabi/conda-linux-64.txt &&
  bash hpc/miyabi/build.sh > results-miyabi/build.log 2>&1
tail -n 25 results-miyabi/build.log
```

以降の `qsub` は `WORK` 直下から実行します。新しい接続を開いたら `PROJECT` と `WORK` を設定し直します。`results-miyabi/jobs/<ジョブID>/job.log` に各ステップの結果と終了コードが出ます。

## 3. 切断面1つで一連の処理を試す

修正版のMiyabi-C実機での動作確認には、この1候補ジョブを使います。同じ非対称ひょうたんを角度 `(0°, 0°)`、オフセット `0` で切断し、本番と同じ処理を1ノード、1候補並列、上限2時間で実行します。

```sh
qsub -W "group_list=$PROJECT" -q short-c -l walltime=02:00:00 \
  -v MIYABI_INPUT=hpc/miyabi/gourd-pilot.json,MIYABI_CANDIDATE_WORKERS=1,MIYABI_WALLTIME_SECONDS=7200,MIYABI_REPORT_RESERVE_SECONDS=600 \
  hpc/miyabi/grid-all.pbs
```

`job.log` に出る `accepted`、`selected_parts`、`parts_with_svg`、`report_dir` で、事前検査、逆設計、製作用SVG、比較レポートを順に確認できます。実験は `results-miyabi/gourd-pilot/` に保存されます。

## 4. 全3,234候補を一括で実行する

同じ `WORK` の直下から次の1コマンドで、事前検査、逆設計、レポート作成を順に実行します。

```sh
qsub -W "group_list=$PROJECT" hpc/miyabi/grid-all.pbs
```

既定は `regular-c` の1ノード、上限48時間、逆設計は最大16候補並列です。レポート用の2時間を見込み、事前検査を含むジョブ実行開始から約46時間で逆設計の停止処理に入ります。並列候補は同じノードのメモリを共有します。並列数を下げる場合は `-v MIYABI_CANDIDATE_WORKERS=8` を追加します。本番全件が1回の割り当て内で終わるかは、切断・逆設計・レポート作成の実測時間に依存します。[Miyabi-Cのキュー上限](https://www.cc.u-tokyo.ac.jp/supercomputer/miyabi/service/job.php#bc)

`qsub -l walltime=...` で時間上限を変更する場合は、`MIYABI_WALLTIME_SECONDS` に同じ時間を秒で指定し、`MIYABI_REPORT_RESERVE_SECONDS` にレポートへ残す秒数を指定します。

事前検査を通過した候補が0件の場合、エラーを出して終了します。逆設計後の採用パーツまたは製作用SVGが0件の場合、比較レポートを診断用に保存し、終了コード `2` を返します。個別の候補の棄却や失敗は、`candidates.csv`、候補ごとの `candidate_result.json`、比較レポートで確認できます。

### 時間上限で停止した実験を続ける

`qstat` で前のジョブの終了を確認し、ログの `experiment_dir` を `FULL` に指定して再投入します。確定済みのパーツを引き継ぎ、逆設計の処理が終了済みならレポート作成から実行します。`campaign_ref.json` が作られる前に中断した場合は、新規実験として通常の一括コマンドで実行します。

```sh
FULL=experiments/plane_cut_grid/experiment_実際の名前
qsub -W "group_list=$PROJECT" -v "MIYABI_EXPERIMENT=$FULL" hpc/miyabi/grid-all.pbs
```

実験中は、作業ディレクトリ、ソース、ビルド、設定、入力を固定します。旧版の切断ツールで作成した実験を計算し直す場合は、修正版で新規実験を作成します。同じ実験に対しては前のジョブが終了してから次のジョブを投入します。ノード障害などでロックが残った場合は、元のジョブとワーカーの終了を確認してから復旧します。別ノードが所有するロックは自動解除されません。継続時は、時間切れで中断したパーツと未着手パーツが処理対象になります。

ジョブは `qstat <ジョブID>`、過去のジョブは `qstat -H` で確認できます。実験の進捗は次のコマンドで参照できます。[PBS操作の公式資料](https://www.cc.u-tokyo.ac.jp/events/seminar/files/20250116-5.pdf#page=10)

```sh
PYTHONPATH=python .venv/bin/python hpc/miyabi/grid.py status "$FULL"
```

従来の個別ジョブも利用できます。`inflatables.pbs` の `MIYABI_TASK` で `grid-prepare`、`grid-run`、`grid-resume`、`grid-report` を指定します。準備ジョブのIDから逆設計とレポート作成を続ける旧方式は `grid-run-report.pbs` の `MIYABI_PREP_JOB` を使います。

## 5. 結果を回収してMacで閲覧する

比較レポートのパスは `job.log` の `report_dir` に出ます。3D表示には各候補の保存済み形状も必要なので、実験フォルダ一式をMiyabi-CのログインノードからIpomoea-01へ戻します。コピー前に `du -sh "$FULL"` で容量を確認できます。

```sh
# Miyabi-C のログインノード
cp -r "$FULL" /common1/home/w14007/
```

```sh
# Mac。experiment_実際の名前を置き換える
scp -r w14007@ipomoea01.cc.u-tokyo.ac.jp:experiment_実際の名前 .
```

Macでは、元の `experiment_…` と `report_…` のフォルダ名を保ち、[PlaneCutGridSearchReadOnly.ipynb](../../python/Demos/PlaneCutGridSearchReadOnly.ipynb) を開きます。`RESULT_EXPERIMENT_DIR` にコピー先の実験フォルダ、`REPORT_PATH` にレポートフォルダ名または絶対パスを指定します。3Dビューで目標形状も重ねる場合は、`ORIGINAL_MESH_PATH` にMiyabiで使ったのと同じ `asymmetric_gourd.msh` のMac上のパスを指定します。評価設定を変えて比較レポートを作り直す場合はMiyabi上で実行します。
