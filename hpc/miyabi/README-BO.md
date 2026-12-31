# 平面切断のBO・局所グリッド探索を Miyabi-C で実行する

`hpc/miyabi/bo.pbs` は `PlaneCutBayesianOptimization.ipynb` と同じコントローラーを使います。まず実測RMSを使うバッチBOで有望な範囲を絞り、次にその範囲で局所グリッド探索を行います。両段階で同じ切断、逆設計、RMS評価、製作用SVG保存の処理を使います。

## 二段階探索の設定

バッチBOの後にMH法で候補を選ぶ手順は [BO＋MHの実行手順](README-BO-MH.md) を参照してください。

付属の `experiments/plane_cut_bayesian_optimization_settings.example.json` では、方位角・仰角・切断位置 `u` の3変数を探索します。`local_grid` を設定する場合は `fixed_parameters` を空のオブジェクトにします。次の例は設定JSONの関連項目を抜粋したものです。

```json
{
  "fixed_parameters": {},
  "max_attempts": 100,
  "batch_size": 4,
  "parallel_candidates": 4,
  "threads": 4,
  "local_grid": {
    "alpha": 0.2,
    "angle_radius_degrees": 15.0,
    "u_radius": 0.05,
    "max_attempts": 36,
    "parallel_candidates": 4,
    "max_centers": 3,
    "min_points_per_region": 2,
    "prediction_resolution": 11
  }
}
```

| 設定 | 意味 |
| --- | --- |
| `max_attempts` | BOで試す候補数の上限。失敗した候補も数えます |
| `batch_size` | BOで一度に提案する候補数の上限 |
| `parallel_candidates` | BOで同時に評価する候補数の上限 |
| `threads` | 両段階における1候補あたりのスレッド数 |
| `local_grid.alpha` | 粗い格子で、予測平均RMSの最小値から95パーセンタイルまでの幅のうち、どこまでを有望領域に含めるか |
| `local_grid.angle_radius_degrees`、`local_grid.u_radius` | 実測上位の平面を中心とする近傍の法線角度差と `u` の差の上限 |
| `local_grid.max_attempts` | 局所グリッドで新たに評価する候補数の上限 |
| `local_grid.parallel_candidates` | 局所グリッドで同時に評価する候補数の上限 |
| `local_grid.max_centers`、`local_grid.min_points_per_region` | 実測RMSから選ぶ近傍の中心数の上限と、予算配分時に各領域へ先に割り当てる点数 |
| `local_grid.prediction_resolution` | グリッド領域の選定に使う粗い予測格子の解像度 |

BOでは現行の `Observed` 条件を満たす実測RMSを使い、バッチが確定するごとにGPを更新します。失敗した候補は台帳に残し、学習と領域選定から除外します。BO終了後は、予測平均RMSが低いセルと実測上位点の近傍の和集合を作り、評価予算をエリアへ配分します。最終結果は、BOとグリッドの有効な実測RMSが最小の平面です。

上の例では各段階とも最大16スレッド分のCPU割り当てが必要です。BOとグリッドは順番に走るので、起動時には両段階の必要スレッド数の大きい方をCPU割り当てと照合します。同時に評価する候補が増えると、逆設計用のメモリ使用量も重なります。BOだけを実行する設定では `local_grid` を省略します。

## セットアップ済みで設定JSONだけを変更する場合

二段階探索を使うには、Miyabi-Cの作業ディレクトリにも対応版のソースが必要です。旧版で開始したrunは、そのrunを開始したバージョンの作業ディレクトリから再開します。

試行数、並列数、乱数シード、評価条件などを変更したら、既存の `WORK` とビルド環境を使って新しいrunを投入できます。先行ジョブの終了を `qstat` で確認してから、設定ファイルを更新します。

MacのInflatables直下で設定を保存してから実行します。`MIYABI_USER` は利用者IDです。

```bash
SETTINGS=experiments/plane_cut_bayesian_optimization_settings.json
MIYABI_USER=YOUR_USER_ID
shasum -a 256 "$SETTINGS" &&
  scp "$SETTINGS" "$MIYABI_USER@ipomoea01.cc.u-tokyo.ac.jp:"
```

Miyabi-Cのログインノードで、転送したJSONを照合してから既存の作業ディレクトリに反映し、新規ジョブを投入します。`SETTINGS_SHA` には今回Mac側に表示された値を入れます。

```bash
PROJECT=YOUR_PROJECT
WORK="/work/$PROJECT/$USER/Inflatables-bo"
SETTINGS=experiments/plane_cut_bayesian_optimization_settings.json
SETTINGS_SHA=MACで表示された今回のSHA256
UPLOADED="/common1/home/$USER/$(basename "$SETTINGS")"

cd "$WORK" &&
  printf '%s  %s\n' "$SETTINGS_SHA" "$UPLOADED" | sha256sum --check - &&
  cp "$UPLOADED" "$SETTINGS" &&
  qsub -W "group_list=$PROJECT" \
    -v "MIYABI_BO_SETTINGS=$SETTINGS,MIYABI_BO_SETTINGS_SHA256=$SETTINGS_SHA" hpc/miyabi/bo.pbs
```

新しい元メッシュや設定テンプレートを参照する場合は、Miyabi-Cにも同じ相対パスで置いてください。`Resume` は既存runの確定済み設定を使います。変更したJSONで探索する場合は、上の新規投入を使います。

## 1. 初回セットアップ用のアーカイブをMacから転送する

`results-miyabi/inflatables-bo-miyabi-c-bo-grid.tar.gz` には、バッチBOと局所グリッド探索を有効にした設定例が入っています。設定例を使う場合は、展開時の `ARCHIVE` にこのアーカイブのファイル名を、投入時の `SETTINGS` に `experiments/plane_cut_bayesian_optimization_settings.example.json` を指定します。`shasum -a 256 "$SETTINGS"` で投入に使う値を確認します。編集済みの設定を一緒に転送する場合は、下の手順で梱包します。

Inflatablesの直下から実行します。すでに使っている設定JSONがある場合は、そのパスを `SETTINGS` に指定します。

```bash
SETTINGS=experiments/plane_cut_bayesian_optimization_settings.json
cp -n experiments/plane_cut_bayesian_optimization_settings.example.json "$SETTINGS"
```

`SETTINGS` のJSONを編集してから、次を実行します。アーカイブがすでにある場合は、新しい名前を `ARCHIVE` に指定します。`MIYABI_USER` は利用者IDです。

```bash
ARCHIVE=results-miyabi/inflatables-bo-miyabi-c-custom.tar.gz
MIYABI_USER=YOUR_USER_ID
mkdir -p results-miyabi
bash hpc/miyabi/pack-source.sh "$ARCHIVE" --bo-settings "$SETTINGS" &&
  shasum -a 256 "$SETTINGS" &&
  scp "$ARCHIVE" "$MIYABI_USER@ipomoea01.cc.u-tokyo.ac.jp:"
```

表示されたSHA-256を控えます。アーカイブには選んだJSONと、参照する元メッシュ、切断設定テンプレート、逆設計のバッチ設定テンプレートが入ります。入力ファイルはInflatables内に置き、各JSONからの相対パスで指定します。例のJSONをそのまま使う場合、`SETTINGS` は `experiments/plane_cut_bayesian_optimization_settings.example.json` です。

## 2. Miyabi-Cで展開して準備する

以下はMiyabi-Cログインノードの操作です。`PROJECT` は `show_token` で確認したグループ名、`ARCHIVE` はMacで転送したファイル名です。ビルド環境が混ざらないように、新しい作業ディレクトリに展開します。[Ipomoea-01とMiyabiの共有パス](https://www.cc.u-tokyo.ac.jp/supercomputer/ipomoea01/service/access.php)

```bash
show_token
PROJECT=YOUR_PROJECT
ARCHIVE=inflatables-bo-miyabi-c-custom.tar.gz
WORK="/work/$PROJECT/$USER/Inflatables-bo"
mkdir -p "$(dirname "$WORK")" && mkdir "$WORK" && cd "$WORK" &&
  tar -xzf "/common1/home/$USER/$ARCHIVE"
```

旧版のアーカイブで `Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.provenance'` と表示される場合、Miyabi-Cの `tar` はMacの拡張属性を読み飛ばしています。展開の終了コードが `0` で、展開した設定JSONの `sha256sum` がMacで控えた値と一致すれば、そのまま続けられます。新版の梱包スクリプトではこの属性をアーカイブから除外します。

Miyabi-Cのログイン側で `conda` が利用できる状態にします。見つからない場合は `show_module | grep -i -A 5 miniforge` でモジュール名を確認し、`module load` します。初回の環境作成には conda-forge への接続が必要です。[Miyabiの提供ソフトウェア](https://www.cc.u-tokyo.ac.jp/supercomputer/miyabi/system.php)

```bash
eval "$(conda shell.bash hook)"
mkdir -p results-miyabi
conda env create --prefix "$PWD/.venv" --file hpc/miyabi/environment.yml &&
  conda activate "$PWD/.venv" &&
  bash hpc/miyabi/build.sh > results-miyabi/build.log 2>&1
```

切断器と逆設計のライブラリはMiyabiのLinux上でビルドします。ビルドにはGridSearchで修正したLustre対応の切断器を使います。ビルドスクリプトは同梱TBBと競合したoneAPIのヘッダー検索パスを外します。計算ジョブでは画面を開かずに処理します。失敗した場合は `results-miyabi/build.log` でビルドの終了箇所を確認できます。

同じ作業ディレクトリでBO用環境を作ります。CondaでPython 3.11とpipを用意し、公式のCPU版PyTorchとBoTorchをpipでインストールします。ログインノードから conda-forge、PyTorchの配布サイト、PyPIに接続できる必要があります。[PyTorch公式のCPU版配布先](https://download.pytorch.org/whl/cpu/torch/)

```bash
BO_ENV="$PWD/experiments/plane_cut_bo_env"
conda env create --prefix "$BO_ENV" --file hpc/miyabi/environment-bo.yml &&
  "$BO_ENV/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu' &&
  "$BO_ENV/bin/python" -m pip install 'torch==2.15.0+cpu' 'gpytorch==1.15.2' 'botorch==0.18.1' numpy &&
  "$BO_ENV/bin/python" -m pip check &&
  "$BO_ENV/bin/python" -c 'import torch, gpytorch, botorch; print(torch.__version__, gpytorch.__version__, botorch.__version__)'
```

旧版の `environment-bo.yml` でCondaが依存関係の競合を報告した場合は、上の `conda env create` の行を `conda create -y --prefix "$BO_ENV" --override-channels -c conda-forge python=3.11 pip &&` に置き換えます。すでにBO用Pythonが作成済みなら、最初のCondaの行を省いてpipから再試行できます。

設定例の実行環境は上の手順と一致します。編集したJSONにMac固有の実行ファイルのパスがある場合は、新規投入時の `-v` に下記を追加してMiyabiのパスを指定できます。相対パスは投入時のInflatables直下から解釈します。探索・評価の設定は転送したJSONの値を使います。

| PBS変数 | 上書きできるパス |
| --- | --- |
| `MIYABI_BO_PYTHON` | BO用Python |
| `MIYABI_BO_EVALUATION_PYTHON` | 逆設計・評価用Python |
| `MIYABI_BO_CUTTER` | 切断器 |
| `MIYABI_BO_OUTPUT_ROOT` | `bo_…` の親フォルダ |

## 3. 投入と進捗確認

Miyabi-C側のInflatables直下で、Macと同じJSONパスと控えたSHA-256を指定します。

```bash
SETTINGS=experiments/plane_cut_bayesian_optimization_settings.json
SETTINGS_SHA=MACで控えたSHA256
BO_INPUT="MIYABI_BO_SETTINGS=$SETTINGS,MIYABI_BO_SETTINGS_SHA256=$SETTINGS_SHA"
```

本番ジョブは開始時に転送したJSONのSHA-256、計算ノード上のライブラリと切断器、CPU割り当て、結果保存先でのロックと状態ファイル保存を検査します。同じ検査だけを先に実行する場合は `debug-c` に投入できます。検査のみのジョブは `bo_…` フォルダを作りません。

```bash
qsub -W "group_list=$PROJECT" -q debug-c -l walltime=00:30:00 \
  -v "$BO_INPUT,MIYABI_BO_CHECK_ONLY=1,MIYABI_BO_WALLTIME_SECONDS=1800,MIYABI_BO_STOP_RESERVE_SECONDS=300" \
  hpc/miyabi/bo.pbs
```

本番は `regular-c` の1ノード、上限48時間です。ジョブ開始から約47時間でコントローラーに停止を要求し、残りの時間で試行状態の確定と保存を行います。`-l walltime` で上限を変える場合は、`MIYABI_BO_WALLTIME_SECONDS` に同じ秒数を、`MIYABI_BO_STOP_RESERVE_SECONDS` に停止処理用の秒数を指定します。[Miyabi-Cのキュー上限](https://www.cc.u-tokyo.ac.jp/supercomputer/miyabi/service/job.php#bc)

```bash
qsub -W "group_list=$PROJECT" -v "$BO_INPUT" hpc/miyabi/bo.pbs
```

局所グリッドの並列候補数を投入時に変更する場合は、新規ジョブの `-v` に `MIYABI_BO_GRID_PARALLEL_CANDIDATES` を追加します。たとえば局所グリッドだけを最大8候補並列にするコマンドは次のとおりです。必要なCPUスレッド数は `threads=4` なら最大32です。同じ値で事前検査するときは、検査ジョブの `-v` にもこの指定を入れます。

```bash
qsub -W "group_list=$PROJECT" \
  -v "$BO_INPUT,MIYABI_BO_GRID_PARALLEL_CANDIDATES=8" hpc/miyabi/bo.pbs
```

この指定は、転送したJSONの `local_grid.parallel_candidates` の上書きとして、そのジョブの `effective_settings.json` と設定記録に保存されます。再開時には確定済みの設定が適用されます。

`qstat` でジョブの状態を確認できます。`results-miyabi/bo-jobs/<ジョブID>/job.log` の `run_dir` にrunの保存先、`controller_log` に試行の進捗ログ、`portable_run` に転送できる状態に達したrunのパスが出ます。同じジョブフォルダの `effective_settings.json` と `settings_receipt.json` には、実行時の設定とMacの設定のSHA-256が保存されます。

実行中に手動で一時停止する場合は、`job.log` の `controller_log=` に示されるログに試行番号が出たことを確認し、作業ディレクトリから停止を要求します。以下の `JOB_ID` は本番ジョブのIDです。

```bash
JOB_ID=1234567.opbs
touch "results-miyabi/bo-jobs/$JOB_ID/STOP_REQUESTED"
```

時間上限の前に停止処理へ入った場合も、手動で停止を要求した場合も、先行ジョブの終了とログの `portable_run=` を確認してから、同じMiyabiの作業ディレクトリで再投入します。再開時には最初のジョブで確定した設定と、結果が確定した候補を引き継ぎ、バッチに残った候補の評価を続けます。強制終了などで停止を確認できない場合、別ノードからの自動再開は止まります。

```bash
RUN=experiments/plane_cut_bo/bo_実際の名前
qsub -W "group_list=$PROJECT" -v "MIYABI_BO_RUN=$RUN" hpc/miyabi/bo.pbs
```

## 4. Macに戻して閲覧する

ジョブ終了後、`job.log` の `portable_run` に出たフォルダ一式を回収します。`bo_…` の名前と中の構成を保ちます。

```bash
# Miyabi-Cログインノード
RUN=experiments/plane_cut_bo/bo_実際の名前
cp -a "$RUN" "/common1/home/$USER/"
```

```bash
# MacのInflatables直下
MIYABI_USER=YOUR_USER_ID
RUN_NAME=bo_実際の名前
mkdir -p results-miyabi
DOWNLOAD=$(mktemp -d "$PWD/results-miyabi/miyabi-bo.XXXXXX")
scp -r "$MIYABI_USER@ipomoea01.cc.u-tokyo.ac.jp:$RUN_NAME" "$DOWNLOAD/" &&
  printf '%s\n' "$DOWNLOAD/$RUN_NAME"
```

Macで [PlaneCutBOGridSearchReadOnly.ipynb](../../python/Demos/PlaneCutBOGridSearchReadOnly.ipynb) を開き、操作セルを実行します。**BO run** にダウンロードしたフォルダの絶対パスを入力し、**Browse results** を押します。BOのGP予測平均・標準偏差・候補1点のLogEI、グリッドの実測RMSカラーマップ、試行台帳、最終候補の3D形状を確認できます。元形状はrunに同梱したメッシュから表示します。**Export selected** で選んだ候補のSVGをrunの隣にZIPとして出力できます。
