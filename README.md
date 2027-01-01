# AMT app — 単旋律の自動採譜

音声ファイルを受け取り、基本周波数 (f0) を推定して note 列と MIDI ファイルに変換する Web アプリケーションである。対象は単旋律 (monophonic) に限定し、多重音の分離は扱わない。

筆者自身のトランペット演奏を採譜対象として開発している。

![demo](docs/screenshot.png)

## 動作例

```
$ uv run amt-app data/raw/sample1_pretty.wav
data/raw/sample1_pretty.wav  (9.49 s, analysed in 1.45 s)
12 notes
  start     end    dur  pitch name  conf
  0.395   1.161  0.766     62 D4    0.74
  ...
wrote data/raw/sample1_pretty.mid
```

BPM を与えると、note をリズム grid に量子化し、テンポと拍子記号を書き込んだ MIDI を出力する。

```
$ uv run amt-app data/raw/sample1_pretty.wav --bpm 120 --time-signature 4/4
...
quantised at 120 BPM 4/4 (t0=0.074s)
wrote data/raw/sample1_pretty.mid
```

## 使い方

```bash
uv sync                                     # 依存関係の解決
uv run amt-app data/raw/sample1_pretty.wav  # CLI（量子化なし）
uv run amt-app in.wav --bpm 120 --time-signature 4/4  # CLI（量子化あり）
uv run uvicorn amt_app.api:app --reload     # Web UI -> http://127.0.0.1:8000
uv run pytest                               # テスト
```

対応形式は WAV / FLAC / OGG / MP3 である。AAC (.m4a) は後述の理由により非対応であり、事前に変換する必要がある。

```bash
afconvert -f WAVE -d LEI16 input.m4a output.wav   # macOS 標準
ffmpeg -i input.m4a -ac 1 output.wav              # ffmpeg
```

### リズム量子化の入力

| 入力 | CLI | 既定 | 意味 |
|---|---|---|---|
| BPM | `--bpm` | なし | 四分音符の BPM。指定すると量子化が有効になる |
| 拍子 | `--time-signature` | `4/4` | 分母は 2 の冪 |
| 開始位置 | `--start-beat` | `0` | 最初の音が小節の何拍目から始まるか（アウフタクト） |
| 分割数 | `--subdivisions` | `4` | 1 拍の grid 分割数（4 = 16 分音符 grid） |

BPM を与えない場合は量子化せず、従来どおり絶対時刻の note 列と MIDI を出力する。奏者はクリックを
イヤホンで聴きながら吹き、BPM を入力として与える運用を想定している（テンポ・拍子の自動推定は行わない）。

## 処理パイプライン

```
audio ─▶ load (22.05 kHz) ─▶ pYIN (hop=256) ─▶ median filter ─▶ semitone ─▶ run-length ─┐
                          └▶ RMS silence onset ──────────────────────────── split ──────┤
                                                                                         ▼
                                                              Note[] (秒ベース)
                                                                   │ BPM 入力あり
                                                                   ▼
                                    t0 推定 (circular mean) ─▶ grid 割り当て (最近傍) ─▶ MIDI
                                                              (tempo + time_signature)
```

各段の設計判断を以下に述べる。

### 1. サンプリングレート 22.05 kHz

対象とする f0 の上限は 1.1 kHz 程度であり、22.05 kHz でも Nyquist 周波数は 11 kHz と十分な余裕がある。44.1 kHz に対して pYIN の計算量がおよそ半分になるため、応答時間を優先してこちらを採用した。

### 2. f0 推定に pYIN を採用した理由

YIN は各フレームで自己相関に基づく difference function を計算し、その最小値を与える lag を周期とみなす。しかし金管楽器は倍音が強く、単一フレームでは f0 とその第2倍音の区別がつかないことが多い。

pYIN (Mauch & Dixon, 2014) は候補周期に対する確率分布を保持し、HMM で最尤系列を復号する。時間方向の連続性が制約として働くため、フレーム単独では曖昧な箇所も前後の文脈で決定される。この時間的平滑化が、トランペット音に対する頑健性の根拠である。

CREPE・PESTO・SwiftF0 といった学習ベースの f0 推定器も候補として比較した。今回 pYIN を継続した理由は、(1) 追加依存がゼロで CPU のみで動く、(2) 内部を辿って動作を説明できる、(3) 後述のとおり速い音符の取りこぼしが hop の変更で解決でき、推定器を替える必要がなかった、の 3 点である。PESTO も軽量であり、軽量性だけでは pYIN との差はつかない。学習ベースへの差し替えは、実録音で精度不足が確認された場合の選択肢として残している。

### 3. 探索範囲 `fmin=150, fmax=1100`

B♭ トランペットの実音域は概ね E3 (164.8 Hz) から B♭5 (932.3 Hz) である。探索範囲をこの帯域に限定することが、オクターブエラーに対する最も効果的な防御となる。範囲外に候補を置けなくなるため、低音の第2倍音を f0 と誤認する経路自体が塞がれる。

### 4. フレーム間隔 `hop_length=256`

1 フレームの時間は hop/sr 秒である。256 / 22050 ≈ 11.6 ms。以前は 512 (約 23.2 ms) を用いていたが、合成音の 16 分音符音階で測ると、512 では 180 BPM 以上で音が取りこぼされた (8 音中 7 音)。256 に下げると計測範囲の上限 200 BPM まで正しく取れた。速い音符 1 音に入るフレーム数が倍になるためである。中央値フィルタの窓幅調整では改善しなかった。

### 5. 中央値フィルタと半音への量子化

フレーム単位の推定は、発音の立ち上がりや息継ぎの前後で単発の外れ値を生じる。窓幅 7 の中央値フィルタがこれを除去する。Hz から MIDI 番号への変換は `p = 69 + 12 * log2(f / 440)` で、最近傍の整数に丸める。半音は 100 cents 幅を持ち、トランペットのビブラートは概ね ±40 cents 以内に収まるため、丸め処理がそのままビブラートの吸収として機能する。

### 6. 音の区切り（run-length + 無音区切り）

同一ピッチが連続するフレーム列を 1 つの note とする。ただし音高が変わらない同音連打は、これだけでは 1 音に繋がってしまう。そこで RMS（短時間エネルギー）が閾値 (-40 dB) を下回る谷を検出し、その立ち上がりで note を強制的に分割する。音量がほぼ一定のビブラートやロングトーンには谷が生じないため、分割されない。

当初は SuperFlux (Böck & Widmer, 2013) による onset 検出を主軸に予定していたが、合成音で評価したところ、無音を挟む同音連打に対しては RMS の谷による区切りの方が頑健だった。SuperFlux の実装は `onset.py` に残してあり、無音のない連打などの補助に使える。この経緯は `docs/development-log.md` に記録している。

### 7. リズム量子化（BPM 入力時）

BPM を $T$、1 拍の長さを $\Delta = 60/T$ 秒、1 拍の分割数を $q$ とすると、grid は $g_k = t_0 + k(\Delta/q)$ である。位相 $t_0$ は未知なので発音時刻の列から推定する。発音時刻を grid 間隔で割った余りは周期 $\Delta/q$ を持つ循環量であり、単純平均は周期の境目で破綻するため、円周平均 (circular mean) で推定する。各 note の発音時刻は最も近い grid 点に割り当てる。

$t_0$ は「録音開始のずれ」と「奏者の系統的なずれ」の和であり、両者は分離できない。また $t_0$ は grid 間隔ぶんの不定性を持つため、小節内の絶対位置（アウフタクトなど）は推定せず、開始位置をユーザー入力として与える。

出力 MIDI には `set_tempo`（入力 BPM）と `time_signature`（入力拍子）を書き込む。`TICKS_PER_BEAT` は 480、grid 1 ステップは `480/q` tick（q=4 で 120 tick）に対応する。

## 技術選定

| 層 | 採用 | 理由 |
|---|---|---|
| 信号処理 | librosa (pYIN) | 上記のとおり。実装が読める規模であること |
| API | FastAPI | 型ヒントからの自動バリデーションと OpenAPI 生成 |
| MIDI | mido | 依存が軽く、MIDI のイベント構造をそのまま扱えるため学習目的に適する |
| フロント | Vanilla JS + Canvas | 現時点では React を導入する必然性がない。piano roll の描画は Canvas API で完結する |
| パッケージ管理 | uv | 解決が高速で、`uv run` により仮想環境の明示的な activate が不要 |

> 注: API は現状、解析中に同じワーカーの他リクエスト（`/api/health` を含む）を待たせる。重い同期処理を `async` エンドポイント内で直接呼んでいるためで、非同期化は後続の課題とする。

## 評価

`eval/` に評価の土台を置く。mir_eval を用いて onset F1（許容 ±50 ms）、音高込みの note F1、量子化後の
「音高・開始位置・長さ」の完全一致率を算出する。合成音（16 分音符音階・同音連打・ロングトーン・
ビブラート）は正解が既知で、決定的に検証できる。

```bash
uv run python -m eval.run --synthetic          # 合成音で評価
uv run python -m eval.run --data eval/data      # 実録音で評価（正解 JSON が必要）
```

合成音での現状: 16 分音符音階 (80–140 BPM) と同音連打 (4 打) は量子化後に完全一致し、ロングトーンと
ビブラートは分割されない。

### 実録音での評価

トランペット独奏 2 本（174 BPM / 4 拍子、206.8 BPM / 2 拍子）で評価した結果を
`eval/results_real.json` に記録する。onset F1 はおよそ 0.74 / 0.84、note F1 は 0.68 / 0.81、
量子化後の完全一致率は 0.36 / 0.34 だった。経緯と内訳（跳躍・速い音・低音で精度が落ちる等）は
`docs/development-log.md` を参照。

数値の読み方に注意がある。正解データは「楽譜の復元度」を測るもので、開始・長さは楽譜の音価に基づき、
実際に音を切った時刻ではない。そのため onset/note F1 は「アプリの誤り + 演奏と正解時刻のずれ」の合算で、
純粋な検出精度はこの数値より高い可能性がある。

使用した録音は既存曲の演奏のため、音声・正解 JSON・そこから生成した楽譜画像はこのリポジトリに含めない
（`.gitignore` 済み）。再現する場合は各自で `eval/data/` に音声と正解 JSON を置く（形式は
`eval/data/README.md`）。

### 楽譜（五線譜）の確認ツール

`eval/render_score.py` は採譜結果を MusicXML 経由で五線譜（verovio による SVG/PNG）に描く。正解と
アプリ出力を並べて目視確認するための開発用ツールで、アプリ本体の機能ではない。現状は音高・調号・
臨時記号を描画できるが、出力は「確認用」であって出版品質の記譜ではない（正解データが調の文脈を持たない
ため臨時記号が過剰になる）。音楽的に正しい記譜（pitch spelling）と Web UI での五線譜表示は別課題とする。

## 既知の制約

- **単旋律のみ。** 和音を入力した場合、pYIN は最も優勢な 1 音のみを返す。
- **AAC (.m4a) 非対応。** デコードは libsndfile (soundfile) が担うが、AAC はその対応形式に含まれない。librosa 1.0 で audioread フォールバックが削除されたため、自動的な代替経路も存在しない。
- **テンポ・拍子は推定しない。** ユーザー入力として与える。BPM を与えなければ量子化せず絶対時刻の note 列を出力する。
- **無音のないレガート連打は分割できない。** 区切りが RMS の谷に依存するため、音量が落ちない連打は 1 音になる。
- **3 連符・swing 未対応。** grid は拍ごとに分割数を変えられる構造にしてあり、将来の拡張に備えている。

## 今後

1. ffmpeg による入力形式の正規化（m4a 対応）
2. 3 連符・swing への対応
3. 音楽的に正しい五線譜（pitch spelling）と Web UI での五線譜表示（別 spec: score-view）
4. API の非同期化、CI (ruff / pytest)、Docker 化
5. React + TypeScript への移行、デプロイ

## 構成

```
src/amt_app/
  audio.py     音声の読み込み
  f0.py        pYIN による f0 推定
  onset.py     RMS 無音区切りと SuperFlux onset
  notes.py     f0 系列 -> note 列への分割
  meter.py     BPM / 拍子 / 開始位置
  grid.py      リズム量子化（t0 推定・grid 割り当て）
  midi.py      MIDI シリアライズ
  pipeline.py  上記を繋ぐ transcribe()
  cli.py       コマンドライン入口
  api.py       FastAPI
web/index.html フロントエンド
eval/          評価の土台（mir_eval・合成音・スコア記録）
tests/         pytest（合成音による決定的テスト）
docs/          decisions.md（手法選択の記録）, development-log.md（開発の経緯）
```

## 参考文献

- M. Mauch and S. Dixon, "pYIN: A fundamental frequency estimator using probabilistic threshold distributions," *ICASSP*, 2014.
- A. de Cheveigné and H. Kawahara, "YIN, a fundamental frequency estimator for speech and music," *JASA*, 111(4), 2002.
- S. Böck and G. Widmer, "Maximum Filter Vibrato Suppression for Onset Detection," *DAFx*, 2013.
- K. V. Mardia and P. E. Jupp, *Directional Statistics*, Wiley, 1999.
