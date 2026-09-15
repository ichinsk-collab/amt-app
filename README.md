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
  1.161   2.577  1.416     69 A4    0.89
  2.577   3.204  0.627     67 G4    0.91
  3.204   3.576  0.372     65 F4    0.82
  3.576   4.505  0.929     67 G4    0.91
  4.528   5.317  0.789     72 C5    0.82
  5.341   5.596  0.255     70 A♯4   0.78
  5.596   5.828  0.232     69 A4    0.76
  5.828   6.084  0.255     67 G4    0.75
  6.084   6.316  0.232     65 F4    0.69
  6.316   6.594  0.279     64 E4    0.82
  6.618   8.475  1.858     62 D4    0.89

wrote data/raw/sample1_pretty.mid
```

## 使い方

```bash
uv sync                                     # 依存関係の解決
uv run amt-app data/raw/sample1_pretty.wav  # CLI
uv run uvicorn amt_app.api:app --reload     # Web UI -> http://127.0.0.1:8000
uv run pytest                               # テスト
```

対応形式は WAV / FLAC / OGG / MP3 である。AAC (.m4a) は後述の理由により非対応であり、事前に変換する必要がある。

```bash
afconvert -f WAVE -d LEI16 input.m4a output.wav   # macOS 標準
ffmpeg -i input.m4a -ac 1 output.wav              # ffmpeg
```

## 処理パイプライン

```
audio ──▶ load ──▶ pYIN ──▶ median filter ──▶ semitone ──▶ run-length ──▶ Note[] ──▶ MIDI
          22 kHz   f0 (Hz)   (7 frames)       quantise    segmentation
                   + voicing                                  ├ merge gaps < 30 ms
                     prob                                     ├ drop < 50 ms
                                                              └ drop conf < 0.3
```

各段の設計判断を以下に述べる。

### 1. サンプリングレート 22.05 kHz

対象とする f0 の上限は 1.1 kHz 程度であり、22.05 kHz でも Nyquist 周波数は 11 kHz と十分な余裕がある。44.1 kHz に対して pYIN の計算量がおよそ半分になるため、応答時間を優先してこちらを採用した。

### 2. f0 推定に pYIN を採用した理由

YIN は各フレームで自己相関に基づく difference function を計算し、その最小値を与える lag を周期とみなす。しかし金管楽器は倍音が強く、単一フレームでは f0 とその第2倍音の区別がつかないことが多い。

pYIN (Mauch & Dixon, 2014) は候補周期に対する確率分布を保持し、HMM で最尤系列を復号する。時間方向の連続性が制約として働くため、フレーム単独では曖昧な箇所も前後の文脈で決定される。この時間的平滑化が、トランペット音に対する頑健性の根拠である。

深層学習ベースの手法 (CREPE, Basic Pitch 等) も候補であったが、以下の理由で初期実装からは外した。

- 推論に GPU ないし数百 MB のモデル重みを要し、デプロイの制約が大きい
- 単旋律という限定条件下では pYIN の精度で実用に足る
- 内部の動作を説明できない構成要素を採用しない、という方針を取っている

`f0.py` の `estimate_f0` は `F0Result` を返す独立した関数であり、この層のみを差し替えれば下流に影響なく推定器を交換できる設計としてある。

### 3. 探索範囲 `fmin=150, fmax=1100`

B♭ トランペットの実音域は概ね E3 (164.8 Hz) から B♭5 (932.3 Hz) である。探索範囲をこの帯域に限定することが、オクターブエラーに対する最も効果的な防御となる。範囲外に候補を置けなくなるため、低音の第2倍音を f0 と誤認する経路自体が塞がれる。

### 4. 中央値フィルタ (7 フレーム)

フレーム単位の推定は、発音の立ち上がりや息継ぎの前後で単発の外れ値を生じる。窓幅 7 の中央値フィルタは、3 フレーム (約 70 ms) 以下の孤立した誤りを除去する一方、実際の note 境界は保存する。平均値フィルタでは境界が鈍るため中央値を用いている。

### 5. 半音への量子化

Hz から MIDI 番号への変換は

```
p = 69 + 12 * log2(f / 440)
```

である。これを最近傍の整数に丸める。半音は 100 cents 幅を持つのに対し、トランペットのビブラートの振れ幅は概ね ±40 cents 以内に収まるため、丸め処理がそのままビブラートの吸収として機能する。

### 6. run-length segmentation と後処理

同一ピッチが連続するフレーム列を 1 つの note とする。その後、

- 同一ピッチの note が 30 ms 未満の間隙で隣接する場合は結合する（タンギングによる瞬断であり、休符ではない）
- 50 ms 未満の note は除去する
- pYIN が報告する voicing probability の平均が 0.3 未満の note は除去する（暗騒音・息の音・減衰の裾）

最後の判定は自前の閾値ではなく推定器自身の確信度を用いている点が要点である。実際に、サンプル音源の末尾に現れていた確信度 0.01 の 4 つの偽検出はこの処理で除去された。

## 技術選定

| 層 | 採用 | 理由 |
|---|---|---|
| 信号処理 | librosa (pYIN) | 上記のとおり。実装が読める規模であること |
| API | FastAPI | 型ヒントからの自動バリデーションと OpenAPI 生成。ASGI で音声処理中も他リクエストを阻害しない |
| MIDI | mido | 依存が軽く、MIDI のイベント構造をそのまま扱えるため学習目的に適する |
| フロント | Vanilla JS + Canvas | 現時点では React を導入する必然性がない。piano roll の描画は Canvas API で完結する |
| パッケージ管理 | uv | 解決が高速で、`uv run` により仮想環境の明示的な activate が不要 |

フロントエンドは React + TypeScript への移行を予定しているが、「採用理由を説明できない技術は入れない」という方針のもと、状態管理が単純な現段階では導入していない。

## 既知の制約

- **単旋律のみ。** 和音を入力した場合、pYIN は最も優勢な 1 音のみを返す。
- **AAC (.m4a) 非対応。** デコードは libsndfile (soundfile) が担うが、AAC はその対応形式に含まれない。librosa 1.0 で audioread フォールバックが削除されたため、自動的な代替経路も存在しない。将来的には API 側で ffmpeg による正規化層を設ける。
- **拍・調の推定を行わない。** 出力は絶対時刻の note 列であり、小節線や音価は持たない。五線譜表示ではなく piano roll を採用しているのはこのためである。
- **定量評価が未実装。** 現状の検証は聴感と目視による。

## 今後

1. mir_eval による評価パイプライン（onset F1 / raw pitch accuracy）の整備
2. ffmpeg による入力形式の正規化
3. 拍推定と音価の量子化、五線譜 (VexFlow) 表示
4. React + TypeScript への移行、Docker 化、AWS へのデプロイ

## 構成

```
src/amt_app/
  audio.py     音声の読み込み
  f0.py        pYIN による f0 推定
  notes.py     f0 系列 -> note 列への分割
  midi.py      MIDI シリアライズ
  pipeline.py  上記を繋ぐ transcribe()
  cli.py       コマンドライン入口
  api.py       FastAPI
web/index.html フロントエンド
tests/         pytest（合成音による決定的テスト）
```

## 参考文献

- M. Mauch and S. Dixon, "pYIN: A fundamental frequency estimator using probabilistic threshold distributions," *ICASSP*, 2014.
- A. de Cheveigné and H. Kawahara, "YIN, a fundamental frequency estimator for speech and music," *JASA*, 111(4), 2002.
