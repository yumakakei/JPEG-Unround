<!--
SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
SPDX-License-Identifier: GPL-3.0-or-later

このファイルは README.md の日本語版で，JPEG-Unround の一部です．SPDX の行は，著作権者とライセンス（GNU General Public License バージョン 3 またはそれ以降のバージョン，LICENSES/GPL-3.0-or-later.txt）を，REUSE 仕様に沿った機械可読な形式で示しています．
-->

# JPEG-Unround

機械学習を使わず，数理最適化によって圧縮アーティファクトを取り除く JPEG デコーダーです．JPEG ファイルには，画像の DCT 係数がそれぞれ量子化ステップの倍数に丸めて保存されています．JPEG-Unround は，各係数を丸める前の値がとりうる区間として扱い，すべての係数が区間に収まる画像の集合（量子化制約集合）から最も自然な画像を求めます．正則化には TGV（Total Generalized Variation）を使い，Chambolle–Pock の主双対アルゴリズムで解きます．出力する画像は binary64 で，その DCT 係数はファイルが示す区間に厳密に収まります．つまり，この画像を元の画像とみなしても，ファイルの内容とは矛盾しません．

[English](README.md) | 日本語

## 特徴

- **量子化区間を厳密に守る．** 結果の DCT 係数は，すべて量子化区間 `[(q - 1/2) Q, (q + 1/2) Q]` に収まります（`--slack` を指定した場合は，その分だけ広げた区間に収まります）．この判定は binary64 で行います．有理数で表せる量（レベル，量子化ステップ，スラックなしの区間）は厳密に計算するので，どの環境でも最後のビットまで一致します（[docs/MATH.md](docs/MATH.md) の Arithmetic）．
- **ソルバーの値をそのまま出力する．** 結果は binary64 のサンプルからなる TIFF で，ソルバーが求めた値を丸めもクリップもせずに書き出します．カラー画像は YCbCr で解き，JFIF の変換式で RGB に変換したものを結果とします．YCbCr のまま出力することもできます．8 ビットと 16 ビットの PNG や PNM は，この値からブルーノイズのオーダードディザ，または単純な丸めによって作ります．
- **T.81 のほぼすべての方式を読み込む．** 読み込みを担うクレート `unround-jpeg` は，ITU-T T.81 の符号化方式のうち，階層型と算術符号のロスレスを除くすべてに対応しています．8 ビットまたは 12 ビットのシーケンシャル DCT とプログレッシブ DCT（ハフマン符号，算術符号）に加え，2〜16 ビットのロスレスも扱います．破損したデータも，読める部分までは読み込みます．すべての方式を含む 7,900 個のファイルで，読み込んだ結果を libjpeg-turbo と照合しています．DCT のファイルは，8 ビットと 12 ビットのどちらでも，グレースケール，YCbCr，RGB，CMYK，YCCK のいずれも，サンプリング係数を問わずサンプルの値そのものの単位で再構成します．CMYK と YCCK はインクとして CMYK の TIFF に書き出します．ロスレスのファイルと PNG ファイルは，丸められたサンプルの区間の中で同じように再構成します．
- **すべての値を調整できる．** モデルとソルバーが使う値には，どれも既定値を文書化したオプションがあります．手法（TGV，TV，MMSE デコーダー，jpeg2png と同種の劣勾配法）をはじめ，重み，ソルバーのステップ幅，反復を止める条件に至るまで，用途に合わせて変えられます（[docs/CLI.md](docs/CLI.md)）．
- **ベクトル命令とマルチスレッドで速く解く．** ソルバーのループは，ビルドごとにベクトルレジスタの幅をすべて使うように書いています．x86-64 では AVX2 と FMA（x86-64-v3）を使い，AVX-512 には専用のビルドを用意しています．AArch64 では NEON を使います．複数のスレッドで解いても，結果は 1 スレッドで解いたときと最後のビットまで一致します．

1,512 個のテストファイルで jpeg2png，jpegqs，Knusperli と比べたところ，ほとんどのファイルで 8 ビットの PSNR が最も高くなりました．libjpeg-turbo が 4:2:0 でエンコードした写真では 288 枚中 286 枚，グレースケールの写真では 288 枚中 285 枚にのぼります（[experiments/results/comparison.md](experiments/results/comparison.md)）．

## 現状

リファレンス実装は Rust のワークスペースで，ライブラリ，コマンドライン `unround`，C インターフェースからなります．C や C++ のプログラムはヘッダー `crates/unround-capi/include/unround.h` をインクルードして C インターフェースを使い，Python パッケージ（`python/`，`import unround`）は ctypes を通じて同じ C インターフェースを呼び出します．

| クレート | 役割 |
| --- | --- |
| `unround-jpeg` | JPEG ファイルを量子化された DCT 係数（ロスレスではサンプル）として読み込みます．サンプリング係数，色空間，ICC プロファイル，EXIF の向きも読み取ります |
| `jpeg-unround` | 再構成を担います．モデル，ソルバー，TIFF・PNG・PNM の出力，コマンドライン `unround` を含みます |
| `unround-capi` | C インターフェース `unround.h` を提供します．unsafe なコードはすべてこのクレートにあります |

## 仕様

- [docs/MATH.md](docs/MATH.md)：モデルとアルゴリズムを定める唯一の文書です．コードはこの文書に従い，数式を変えるときはまずこの文書を更新します．
- [docs/CLI.md](docs/CLI.md)：コマンドラインの仕様．オプションはライブラリと共通です．
- [conformance/](conformance/README.md)：適合テスト．どの実装も再現すべきケースと，丸め誤差の上界から導いた許容誤差，厳密な参照値をまとめています．
- [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md)：依存しているもの，それぞれの理由，ライセンス，バージョン．
- [experiments/results/](experiments/results/)：既定値を選ぶために行った計測と，ほかのツールとの比較．

## ビルドとテスト

ビルドには，最新の安定版 Rust と，Clang および LLD が必要です．どのシステムでも Clang をリンカーのドライバーとして使い，LLD でリンクします（`.cargo/config.toml`）．CI では LLVM を 23.1.5 に固定しています（`ci/setup.sh`）．x86-64 では x86-64-v3（AVX2，FMA）を対象にビルドし，macOS では Apple シリコンと macOS 26.0 以降を対象にしています．

```bash
cargo build --release --locked
```

```bash
target/release/unround photo.jpg photo.tif
```

```bash
bash ci/rust.sh
```

`ci/rust.sh` は rustfmt によるフォーマットと clippy（警告はすべてエラー扱い）を検査し，dev と release の両プロファイルでテストを実行します．`ci/header.sh` は C インターフェースのヘッダーを C23 と C++17 としてコンパイルします．`ci/vectorization.sh` はループがベクトル化されていることを確かめ，`ci/avx512.sh` は AVX-512 向けにビルドします．`ci/python.sh` は `environment.yml` の micromamba 環境で Python パッケージをテストします．`ci/fuzz.sh setup` はファジング用に固定した nightly のツールチェーンと cargo-fuzz をインストールします．`ci/fuzz.sh <秒数> <コーパス> <クラッシュ>` は，JPEG の読み込みと PNG の読み書きを，x86-64 の Linux 上で libFuzzer によってそれぞれ指定した秒数だけファジングします．CI では push のたびに 1 分ずつ，さらに毎日 30 分ずつファジングしています．`scripts/comparison-tools.sh` は，比較の相手となるツールと，テストデータを作る libjpeg-turbo と mozjpeg のエンコーダーをビルドします．

## ライセンス

JPEG-Unround は，GNU General Public License バージョン 3 またはそれ以降のバージョン（`LICENSES/GPL-3.0-or-later.txt`）のもとで配布するフリーソフトウェアです．各ファイルは [REUSE](https://reuse.software/) 仕様に沿って著作権者とライセンスを示しており，`reuse lint` で検査しています．
