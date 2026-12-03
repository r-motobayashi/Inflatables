# Mesh Plane Cut — 第一弾

3次元の三角形曲面を1平面で分割するC++/EigenライブラリとCLI。
元曲面のpositive/negative側を保存し、元頂点・元辺・元faceへの由来情報と、正負の境界対応をJSONに保存します。
切断面をふさぐcapは追加しません。

## ビルド

CMake 3.16以上、C++17コンパイラ、Eigen、libigl、テスト用Python 3が必要です。
macOS / Linuxを対象とします。新しいGmshやJSONライブラリのインストールは不要です。
既存Inflatables配下では同梱Eigenとlibiglを自動的に使います。

```sh
cd /Users/ryosukemotobayashi/Inflatables
cmake -S mesh_plane_cut -B mesh_plane_cut/build -DCMAKE_BUILD_TYPE=Release
cmake --build mesh_plane_cut/build -j 4
ctest --test-dir mesh_plane_cut/build --output-on-failure
```

Inflatables本体のCMakeにも`INFLATABLES_BUILD_MESH_PLANE_CUT`オプションで組み込まれます
（既定ON）。その場合のターゲットも`mesh_plane_cut`です。既存の本体・第三者ライブラリを
再ビルドする必要のない上記の単独ビルドを推奨します。

別の配置では`-DMESH_PLANE_CUT_EIGEN_INCLUDE_DIR=/path/to/eigen`で指定できます。
指定場所にEigenがない場合は、インストール済みのEigen CMake packageを探します。
libiglのヘッダーを別の場所に置く場合は `-DMESH_PLANE_CUT_LIBIGL_INCLUDE_DIR=/path/to/libigl/include` で指定できます。
本実装はInflatables同梱EigenおよびローカルのEigen 5でコンパイルを確認しました。
テストが不要な組み込みでは`-DMESH_PLANE_CUT_BUILD_TESTS=OFF`を指定できます。

## 実行例

### ブラウザで切断面を選ぶ（推奨）

Finderで次のファイルをダブルクリックすると、ローカルサーバーが起動してブラウザUIが開きます。

```text
/Users/ryosukemotobayashi/Inflatables/mesh_plane_cut/web/mesh_plane_cut_web.command
```

macOSで初回だけ実行が拒否された場合は、ファイルをControlキーを押しながらクリックし、
「開く」を選択してください。ターミナルから起動する場合は次のコマンドを使います。

```sh
cd /Users/ryosukemotobayashi/Inflatables
.venv/bin/python mesh_plane_cut/web/server.py
```

ブラウザでMSH 2.2ファイル（ASCII／バイナリ）を選択またはドロップし、スライダーで方位角・仰角・位置を調整します。
3Dビューはドラッグで回転、Shift+ドラッグで平行移動、ホイールで拡大縮小できます。
「この平面で切断」を押すと、`positive.msh`、`negative.msh`、`cut_metadata.json`を含むZIPをダウンロードします。

サーバーは`127.0.0.1`だけで待ち受け、起動ごとにランダムなセッショントークンを生成します。
入力と結果は一時ディレクトリに置かれ、サーバー終了時に削除されます。外部CDNやインターネット接続は使いません。
ブラウザを閉じた後、起動時のターミナルでControl+Cを押すとサーバーも終了します。

### GUIで切断面を選ぶ

Finderで次のファイルをダブルクリックするとGUIが起動します。

```text
/Users/ryosukemotobayashi/Inflatables/mesh_plane_cut/mesh_plane_cut_gui.command
```

macOSで初回だけ実行が拒否された場合は、ファイルをControlキーを押しながらクリックし、
「開く」を選択してください。ターミナルから起動する場合は次のコマンドを使います。

```sh
cd /Users/ryosukemotobayashi/Inflatables
.venv/bin/python mesh_plane_cut/mesh_plane_cut_gui.py
```

入力ファイルをコマンド末尾へ指定して、起動時に開くこともできます。

```sh
.venv/bin/python mesh_plane_cut/mesh_plane_cut_gui.py mesh_plane_cut/examples/full_sphere.msh2
```

GUIではマウスドラッグで視点を回転し、左側のスライダーで次を調整します。

- 方位角: XY平面内における法線の向き。
- 仰角: 法線を上下へ傾ける角度。
- 中心からの距離: 法線方向に切断面を平行移動する距離。

赤はpositive側、青はnegative側、黄色は切断面を横切る入力三角形、半透明の緑は切断面です。
プレビュー上の色分けは入力三角形の分類表示です。保存時にはC++実装が厳密なclip・再三角形化・検証を行います。
「保存先を選ぶ…」では、まだ存在しない出力フォルダの名前を指定してください。
保存後はpositive.msh、negative.msh、cut_metadata.jsonがそのフォルダに作られます。

GUIは既存のInflatables `.venv`に入っているPython、NumPy、Matplotlib、Tkを利用します。
切断算法やMSH保存処理をGUI側に複製せず、確定したpoint/normalを既存の`mesh_plane_cut`へ渡します。

### CLIで数値を指定する

```sh
cd /Users/ryosukemotobayashi/Inflatables
mesh_plane_cut/build/mesh_plane_cut \
  --input mesh_plane_cut/examples/square.msh \
  --point 0 0 0 --normal 1 0 0 \
  --output-dir mesh_plane_cut/example_output --epsilon 1e-9
```

出力先は**存在しないディレクトリ**を指定してください。上書きオプションはありません。
繰り返し実行するときは別の名前を指定します。成功時の終了コードは0、異常時は1です。
`--help`で引数を確認できます。

- `positive.msh`: 単位法線方向の側。`d >= -epsilon`。
- `negative.msh`: 反対側。`d <= epsilon`。
- `cut_metadata.json`: パラメータ、由来、境界、接触、面積・成分数・検証結果。
- 空側はMSHを作らず、JSONに`empty: true, file: null`と記録します。
- 非連結でも各側は1ファイルです。ライブラリの空側はV/Fとも0×3です。

全計算・検証の後、同じ親ディレクトリ内の一時ディレクトリに保存し、ファイルを閉じてから
排他的renameで一括公開します。LinuxでLustreなどが排他的renameに対応していない場合は、
空ディレクトリを排他的に作って出力名を確保し、その直後にrenameで確保済みの場所へ移します。
既存のディレクトリ・シンボリックリンクを置換しません。出力ファイルの読み込みは、終了コード0を
確認してから行ってください。例外発生時は一時ディレクトリを削除します。プロセス強制終了や
電源断では、隠し一時ディレクトリや出力名を確保するための空ディレクトリが残る可能性があります。
これはfsyncによる電源断耐久性を保証する仕組みではありません。

## 入力契約

CLI・GUI・ブラウザとも、Gmsh MSH 2.2のASCII／バイナリの最小構成を扱います。
形式はファイル内のヘッダから自動判定するため、事前変換や追加設定は不要です。

1. `$MeshFormat`の内容はASCIIなら`2.2 0 8`、バイナリなら`2.2 1 8`。バイナリは32-bit整数・64-bit座標を使い、little-endian／big-endianの両方に対応します。
2. `$Nodes`のIDは出現順に1から連番。
3. `$Elements`はtype 2の3頂点三角形のみ。element IDも出現順に1から連番。
4. 非負のtag数と整数tagsを読み飛ばします。保存時にtagsは破棄されます。
5. 上記以外のsection、MSH 4、混合要素、空入力は拒否します。

バイナリでは複数の三角形要素ブロックを読み込めます。途中で切れたデータ、不正なバイト順マーカー、
要素数・tag数・頂点参照の不整合はエラーになります。
出力の`positive.msh`／`negative.msh`は、入力形式によらず従来どおりMSH 2.2 ASCIIです。

境界付き・複数成分の2-manifoldを許容します。頂点linkが単一cycle/pathであることまで検査します。
有限座標、頂点参照、重複頂点参照、重複face、退化、共有辺の向きも検証します。
未使用頂点は入力では許容し、出力では除去します。入力meshは変更しません。
自己交差の検出・修復は行いません。

入力契約はMSH一般より狭く、MeshFEMとの互換性と第一弾の仕様に合わせたものです。
[Gmsh公式のMSH 2形式](https://gmsh.info/doc/texinfo/gmsh.html#MSH-file-format-version-2)と、
既存の`3rdparty/MeshFEM/src/lib/MeshFEM/MeshIO.cc`および
`3rdparty/MeshFEM/src/python_bindings/mesh.cc`を確認しています。

## 数値規約と限界

法線は最大絶対成分でスケーリングしてから正規化します。
頂点ごとのsigned distanceと分類を一度だけ計算します。
`--epsilon`はメッシュと同じ単位の絶対距離で、有限・正の値が必要です。
未指定なら参照される頂点のbounding box対角長Lに対して`epsilon = 1e-9*L`。
この係数は本仕様の設計判断で、論文で保証された値ではありません。

`|d| <= epsilon`のON頂点は投影しません。したがって境界は真の平面からepsilon以内で
ずれる場合があります。全頂点がONのfaceは、厳密な共面でなくても元face ID付きで拒否します。
ON端点を再利用し、strictな正負の辺だけで交点を生成します。
元辺indexの小さい側からのtをキャッシュし、全faceと正負両側で共有します。
四角形は巡回順を保持した固定fanで2三角形に分けます。

退化条件は距離epsilonとは独立に`2*area <= 64*u*ell^2`です
（uはdoubleのmachine epsilon、ellは最長辺長）。辺ベクトルをスケーリングして判定します。
生成面を無言で削除せず、元face index・MSH element ID・epsilon・距離を添えて失敗します。
各元faceの面積保存を相対1e-10で確認し、生成面の向き、各側の所属、manifold性も検査します。
この許容値を極端に悪条件なメッシュまで保証するものではありません。

有限のdouble座標であっても、座標差・距離・L・面積が有限なdoubleとして表現できない場合や、
tが厳密に0と1の間に表現できない場合は診断付きで拒否します。長さ約1e±100の一様スケーリングを
テストしていますが、任意のダイナミックレンジを扱うexact arithmeticではありません。

## 切断境界の補正

切断と検証の後、既定で切断境界の短辺を調べます。元メッシュの辺長の中央値の1/4未満を候補とし、
両側で同じ端点に縮約します。次に、境界から内側に伸びる短辺も検査し、境界頂点を動かさずに縮約します。
局所の最小角が改善し、面の向きとトポロジーを保てる操作だけを採用します。元の開境界と接触点・接触辺は保持します。
条件を満たす操作がない場合は、切断結果のまま保存します。

補正後は両側の切断境界を再検証します。座標と辺の分割は共通で、面に沿った辺の向きは互いに逆です。
短辺を除くと切断輪郭の一部と周辺の曲面は変わり得ます。この処理は細長い面全般を除去するものではありません。
元の各三角形に対して厳密な面積分割が必要な場合は、CLIで `--no-repair`、C++では
`options.repair_boundary = false` を指定します。

CLIで `--repair-method qem-flip`、C++で `options.repair_method = meshcut::BoundaryRepairMethod::QemFlip`
を指定すると、新しい補正方式を選べます。既定値は従来方式（`short-edge`）です。

1. libiglで補正前の面からQEMの二次形式を作り、短辺を既存端点に統合するコストを評価します。
   共有境界の縮約は両側のコストの合計が小さい順に試し、元の切断輪郭からのずれ、最小角、
   面の向き、接続を確認したうえで両側を同じ端点に縮約します。
2. 縮約後の境界の座標と辺を固定し、各パーツの境界近傍の内部辺を `igl::flip_edge()` で張り替えます。
   実際の3D三角形の最小角が改善し、重複辺・退化・反転を生じず、曲面のずれが許容範囲内の
   フリップだけを採用します。

`--repair-boundary-tolerance` は補正前の切断輪郭からのずれを制限します。
`--repair-flip-tolerance` は縮約直後の曲面からのフリップによるずれを制限します。
いずれも入力メッシュの座標単位で指定し、既定値は元メッシュの辺長中央値の1%です。
C++では `repair_boundary_tolerance` と `repair_flip_tolerance` に対応します。
新方式では `cut_metadata.json` の `diagnostics.boundary_repair` に操作数、補正段階ごとの最小角、
ずれの上界、個別操作の採否と理由、評価できたQEMコストを記録します。辺と端点のIDはグローバルIDです。

出力の `positive.msh`、`negative.msh`、`cut_metadata.json` は同じフォルダに置きます。
`InverseDesignBatch.ipynb` の設定セルで `CUT_METADATA_PATH` にそのJSON、
`ORIGINAL_MESH_PATH` に切断前のMSHを指定します。比較ノートブックに補正済みrunを登録すると、比較時に同じ平面で補正前の目標面を再現します。

saddle状の頂点を通る切断で出力が非多様体になる場合は失敗します。
頂点fanの複製修復、disk topologyの保証、連結性の保証、最適cut、平面化・逆設計は対象外です。
**MeshFEMで読めることは、その後のflatteningやinverse designの成功を保証しません。**

## ライブラリ構成

公開ヘッダは`include/mesh_plane_cut/mesh_plane_cut.hh`、namespaceは`meshcut`です。

```cpp
TriangleMesh mesh = readMSH22("input.msh");
Plane plane{{0, 0, 0}, {0, 0, 1}};
CutOptions options;
options.epsilon = 1e-9; // 省略すればLから決定
SplitResult result = splitByPlane(mesh, plane, options);
saveResult(result, "input.msh", "new_output_directory");
```

- `MSH22Reader.cc` / `MSH22Writer.cc`: MSHと内部indexの変換。writerはmax_digits10で保存。
- `PlaneCutter.cc`: I/Oを持たない切断・交点共有・再三角形化・由来・境界生成。
- `Reindexer.cc`: 使用global IDの昇順で圧縮し、各側のlocal/global対応を作成。
- `Validation.cc`: 入出力共通の幾何・位相・向き検証。
- `Metadata.cc` / `main.cc`: JSON、出力トランザクション、CLI。

## メタデータ

補正で形状が変わった場合は schema_version=2、それ以外は1です。
どちらも index_base=0 で、**JSONのlocal indexに1を足すとMSHのID**です。

- `vertices`: 全元頂点と生成交点の共通pool。未使用の元頂点も由来情報として含みます。
  `kind`は`OriginalVertex` / `EdgeIntersection`。交点には`original_edge`, `t`, `position`。
- `parts`: positive/negativeの配列。`local_to_global[local_vertex]`と
  `source_face_index[local_face]`、`file`、`empty`を保持します。
  同じglobal IDが複数localに対応しても表現できる配列です（第一弾では各側1個）。
  v2では `face_vertices` に出力三角形の接続を保存し、厳密な元面が対応しない補正面は
  `source_face_index` に `-1` を記録します。
- `cut_boundary`: `global_vertices`は昇順の共通端点。`positive_edge` / `negative_edge`は
  それぞれの面の向きに沿ったlocal有向辺。両側で方向は逆になります。
- `original_boundary`: `side`, `local_edge`, `original_edge`。
  元境界辺の分割片も元の辺に対応します。
- `plane_contact`: cut境界に属さないON元頂点・元辺。
  `original_vertices`と`output_references`（side/local_vertices）を持ちます。
  メッシュで使われない点は出力に追加せず、参照を空にします。
- `diagnostics`: 入出力face数、面積、成分数、境界辺数、交点数と検証結果。
  `boundary_repair` には共有短辺と片側の短辺の縮約数、補正前後の最小角を記録します。

cut境界の組み立てはedge集合までです。閉ループとは限らず、開いた鎖も許容します。
独自sectionやline/point要素をMSHへ埋め込みません。

## MeshFEMでの実際の再読み込みテスト

```sh
cd /Users/ryosukemotobayashi/Inflatables
cmake -S mesh_plane_cut -B mesh_plane_cut/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DMESH_PLANE_CUT_MESHFEM_PYTHON="$PWD/.venv/bin/python" \
  -DMESH_PLANE_CUT_MESHFEM_MODULE_DIR="$PWD/3rdparty/MeshFEM/python" \
  -DMESH_PLANE_CUT_REAL_INPUT="$PWD/examples/part_sphere.msh"
cmake --build mesh_plane_cut/build -j 4
ctest --test-dir mesh_plane_cut/build --output-on-failure -V
```

Python executable/module dirを両方指定したときに統合テストを登録します。
指定がない場合は幾何・CLIの2テストだけになり、MeshFEM互換性を確認済みとは扱いません。
統合テストはimport失敗を成功やskipに置き換えません。

合成fixtureの全非空出力と実データの両側を、既定の`mesh.Mesh(path)`と
`mesh.Mesh(path, embeddingDimension=3)`で読みます。
座標、接続、頂点・面数を比較します。既定で2Dになった場合はz=0を補い、
MeshFEMのembedding判定閾値1e-10の範囲を確認します。明示3Dでは座標も完全一致を要求します。
MSHの自作readerによるround tripは別に検査しています。

`tests/test_cutter.cc`は全27符号分類と全頂点順、閾値、共有辺、接触、octahedron、
saddle、複数成分、スケーリング、150個の固定seedによる平面切断などを確認します。
`tests/test_cli.py`は不正形式、空側、JSON対応、決定性、既存結果の保護、同時書き込みを確認します。
テストはReleaseでも無効化されない明示的なチェックを使います。

確認対象checkout: Inflatables `1ec162244a85352cb1544e534bfc282a9541e9d4`、
MeshFEM `d390df72bfa3dca2fcfdf2b6c7cefa9317dc379f`。
背景研究はPanetta et al. (2021), DOI [10.1145/3450626.3459789](https://doi.org/10.1145/3450626.3459789)。
本ツールは前処理の実装であり、同論文のoptimal cutや逆設計を実装したものではありません。
