# design — rhythm-quantization

requirements.md と docs/decisions.md（手法 A〜D の確定）を前提とする。数式中の記号は
`Δ = 60/T`（1 拍長）、`q`（1 拍の分割数）、`t0`（grid 位相）、`s_i`（note i の発音時刻）、
`k_i`（割り当て先 grid index）を用いる。コードのコメント・docstring は英語。

## 確定した手法（decisions.md より）

- A f0 推定: pYIN 継続（A-1）。評価の土台が整った直後に pYIN(hop=256) 対 PESTO を実測し、
  PESTO が明確に上回ったときのみ A-3 へ切替（それまでは A-1）。
- B 音の区切り: SuperFlux onset（B-3）。madmom は Py3.13 非互換が確定したため自前実装。
- C 位相 t0: 円周平均（C-1）。実録音で外れ値に引かれたら C-3（ロバスト円周推定）へ退避。
- D grid 割り当て: 最近傍丸め（D-1）。ゆらぎが大きく破綻したら D-2（Cemgil Bayes）へ退避。

---

## 1. 全体のデータフロー

```
audio → load_audio → estimate_f0 (pYIN) ─┐
                                          ├─ f0_to_notes (音高系列の run-length)
      → onset_strength (SuperFlux 自前) ─┘      ↑ onset で同音でも区切る
                                          │
                              notes (秒ベース Note[])
                                          │
             ┌── BPM 未入力 ──→ notes_to_midi(既存, 120固定)      … R4.4 後方互換
             │
             └── BPM 入力 ──→ quantize(notes, bpm, meter, anacrusis)
                                 ├ estimate_t0 (circular mean)       … C
                                 ├ assign_grid (nearest round)        … D
                                 ├ resolve_collisions                 … R3.4
                                 ├ note offset → grid (音価決定)       … R3.5
                                 └ drop < 16th (最小音価)              … R3.6
                              → QuantizedNote[]
                                 → notes_to_midi(tempo, time_sig 付き) … R3.7
```

既存の秒ベース `Note`（notes.py）は保持する。量子化は「秒ベース Note 列を受け取り、grid 上の
量子化結果を返す」後段として新設し、BPM 未入力時は一切通さない（R4.4）。

## 2. モジュール構成（新設・変更）

- `onset.py`（新設）: SuperFlux 相当の onset 強度とピーク検出。入力は音声（または STFT）、
  出力は onset 時刻列。B の自前実装。
- `segment` 改修（notes.py）: `f0_to_notes` に onset 時刻を渡し、「同一音高でも onset があれば
  そこで区切る」経路を追加。中央値フィルタで無音が埋まる問題（原因 4）は、onset と後述の休符
  判定で解消する。
- `grid.py`（新設）: `Grid` データ構造（`t0`, 拍ごとの `q`）、`estimate_t0`（circular mean）、
  `assign_grid`（最近傍丸め）、`quantize_notes`。D-2/C-3 の退避もここに差し込む口を作る。
- `rhythm.py` または `meter.py`（新設, 小）: 拍子・開始位置（anacrusis）の表現と検証（R4.6）。
- `midi.py` 改修: `time_signature` メタメッセージを書き込み、量子化済み tick を受ける経路を追加。
  既存の秒ベース経路は残す（後方互換）。
- `pipeline.py` / `cli.py` / `api.py` / `web/index.html` 改修: BPM・拍子・開始位置の受け渡し。
- `eval/`（新設）: 評価スクリプトと基準値（R1）。
- `tests/`: 新規テストを追加。既存 9 件は変更しない（変更が要るなら所有者承認）。

## 3. grid の定義と「拍ごとの q」構造（R3.8）

grid 点は `g_k = t0 + k·(Δ/q)`。tick は `TICKS_PER_BEAT=480`、`q=4` のとき

$$\text{tick}_i = \frac{480}{q}\,k_i = 120\,k_i$$

`q` を単一定数に埋め込まない。`Grid` は「拍インデックス → その拍の分割数」を返す関数（既定は全拍
`q=4`）を保持する。今回の実装・テストは全拍 `q=4` で動かすが、将来 3 連符で特定拍を `q=3/6` に
できる形にする。tick 計算は `480/q` が非整数になりうる分割（例 q=3 で 160）も扱えるよう、拍境界を
基準に各拍内 index から tick を積算する方式にする（丸め誤差が小節をまたいで蓄積しない）。

## 4. C: 位相 t0 の推定（circular mean）

onset 時刻列 `s_i`（B の出力）から、余り `r_i = (s_i − origin) mod (Δ/q)` を角度
`θ_i = 2π·r_i/(Δ/q)` に写し、`scipy.stats.circmean` で代表角 `θ̄` を得て

$$t_0 = \text{origin} + \frac{\Delta}{q}\cdot\frac{\bar\theta}{2\pi}$$

- `origin` は開始位置（anacrusis）から定める小節頭の基準時刻。開始位置既定は 1 拍目頭。
- t0 は「録音開始のずれ＋奏者の系統ずれ」の和であり、分離しない・分離表示しない（R3.3）。
- **退避 C-3**: `estimate_t0` に `method="circular_mean" | "trimmed" | "circular_median"` を設け、
  既定は circular_mean。trimmed は円周平均から大きく外れた `r_i` を落として再計算。実録音で
  外れ値に引かれたときのみ切替え、合成音の決定性は保つ。

## 5. B: 音の区切り（SuperFlux 自前）と休符判定

### 5.1 onset（SuperFlux 相当）

- STFT → 対数パワースペクトログラム。spectral flux を計算する際、直前フレームとの差分の基準に
  **周波数方向の最大フィルタ**（幅はビブラート抑制用の数ビン）を適用し、緩やかな周波数変動
  （ビブラート）を onset と誤検出しないようにする（Böck & Widmer 2013 の要点）。
- onset 強度のピークをしきい値＋局所最大で拾い、onset 時刻列を得る。
- パラメータ（STFT 窓/hop、最大フィルタ幅、ピークのしきい値・最小間隔）は、A2（連打分割）と
  A5（ビブラート非分割）を両方満たすようテストで固定する。既定値は実装時に決め、変更前後の評価値を
  報告する（N4）。

### 5.2 note への反映

- `f0_to_notes` は従来どおり音高の run-length で区切りつつ、**同一音高でも onset 時刻が区間内に
  あればそこで新しい note を開始**する（原因 3 の同音連打に対応、A2）。
- 中央値フィルタで短い無音が埋まる問題（原因 4）: フィルタは単発ブリップ除去のため残すが、
  **休符判定は f0 の有声/無声と onset で行い、フィルタ後の音高系列だけに依存しない**。

### 5.3 休符として認める最小の長さ（R2.3）

- 休符の最小長 `MIN_REST` を定数化する。初期値は **16 分音符の半分**を目安（例: 120 BPM で
  62.5 ms）とし、grid 間隔に対する相対値で定める（テンポに追従）。
- 同一音高の 2 区間の間隙が `MIN_REST` 以上なら休符として区切る。未満なら結合（タンギングの瞬断）。
  これは現行の固定 30 ms 結合（merge_gap）を、grid 相対の休符判定に置き換える。
- 値は A2（50 ms 無音を 4 音に分ける）を満たすよう調整し、確定値と根拠を design 実装時に記録する。

### 5.4 音の終わりの決め方（R3.5）

note offset（終了時刻）は次の優先順で決める。
1. 次の onset があれば、その直前までを前の note の区間とする（レガートの重なりを防ぐ）。
2. 次の onset がなければ、f0 が無声化した時刻を offset とする。
3. offset を grid に量子化し、音価（grid 単位の長さ）を `k_end − k_start` とする。
無音に接する音の端の広がり（原因 5）は、offset を grid に丸めることと休符判定で吸収する。

## 6. D: grid への割り当て（最近傍丸め）と衝突・最小音価

### 6.1 割り当て（D-1）

$$k_i = \operatorname{round}\!\left(\frac{s_i - t_0}{\Delta/q}\right)$$

拍ごとに `q` が変わる構造でも、拍境界からの相対位置で `k` を定める。

### 6.2 同一 grid 点への衝突（R3.4）

2 つの note の onset が同じ `k` に割り当たった場合の規則（design で一意化）:
- 単旋律なので同時刻に 2 音は出ない前提。衝突は量子化誤差か過検出の onset が原因。
- **規則**: 同一 `k` に落ちた note が複数あるとき、(a) 音高が同じなら 1 音に統合（タンギング過検出）、
  (b) 音高が異なるなら、confidence（平均 voicing 確率）が高い方を採り、他方は落とす。
  落とした件数は評価ログに残す。これにより出力は常に「1 grid 点 ≤ 1 note」。

### 6.3 最小音価（16 分音符）未満（R3.6）

- 量子化後の音価が 0 grid（`k_end == k_start`）になる、または 16 分音符未満になる note は出力しない。
- ただし 6.2(a) の統合を先に行い、「本来 1 音を過検出で割った」ケースを潰してから長さ判定する。

## 7. 入力の追加（R4）

- 値オブジェクト: `bpm: float>0`、`time_signature: (numerator:int>0, denominator∈{1,2,4,8,16})`、
  `anacrusis`: 最初の音が小節のどこから始まるか（拍単位の offset、既定 0 = 1 拍目頭）。
- CLI: `--bpm`, `--time-signature 4/4`, `--start-beat`(既定 0)。BPM 省略で従来動作（R4.4）。
- API: クエリ/フォームパラメータに同項目を追加。省略時は従来動作。
- web: BPM・拍子・開始位置の入力欄。未入力なら従来どおり送らない。
- 検証（R4.6）: `bpm<=0`、分母が 2 冪でない、解釈不能な拍子は 400/ValueError で明示。

## 8. MIDI 出力（R3.7）

- `notes_to_midi` に量子化経路を追加: `set_tempo`(入力 BPM) と `time_signature`(入力拍子) を
  書き込み、tick は `k_i` から算出（秒を介さない）。`TICKS_PER_BEAT=480` 維持。
- BPM 未入力時は既存経路（120 固定・拍子なし・秒ベース）をそのまま使う（A6 後方互換）。

## 9. 評価の土台（R1）

- `eval/compare.py`: 正解 note 列（音高・開始・長さ）と推定 note 列を取り、
  (1) onset F1（許容 ±50 ms, mir_eval.onset）、(2) 音高込み note F1（mir_eval.transcription）、
  (3) 量子化後の完全一致率（音高・grid index・grid 長の 3 要素一致）を算出。
- 出力は JSON（機械可読）＋人が読む要約の両方（R1.2）。同一入力で同一数値（R1.3）。
- 正解データ形式: `eval/data/` に音声と JSON（音高 MIDI 番号・開始・長さ・BPM・拍子・開始位置）。
- 基準値（R1.4）: 現状（変更前）の数値を `eval/baseline.json` に記録し、以後の前後比較に使う。
- `mir_eval` を依存に追加する（手法選択の評価に必要、N2 の承認対象として tasks に明示）。

## 10. 依存ライブラリの増減（N2）

- 追加: `mir_eval`（評価）。確定。
- 追加（一時, A 再確認のみ）: `pesto`（PyTorch）。採用しなければ外す。
- 追加しない: madmom（Py3.13 非互換が確定）。SuperFlux は自前実装。
- 既存で賄う: `scipy.stats.circmean`（C）、`librosa`/`numpy`（onset・量子化）、`mido`（MIDI）。

## 11. 退避の差し込み口（まとめ）

| 項目 | 既定 | 退避 | 切替条件 |
|---|---|---|---|
| A | pYIN(hop=512) | pYIN(hop=256) / PESTO | 評価土台で実測、PESTO が明確に上回る |
| B | SuperFlux 自前 | （B-2 へは退避しない） | — |
| C | circular_mean | trimmed / circular_median | 実録音で外れ値に引かれる |
| D | nearest round | Cemgil Bayes | 実録音でゆらぎが大きく破綻 |

退避はいずれも関数引数（method 切替）で差し込み、合成音テストの決定性は既定経路で保つ。

## 12. リスクと未確定

- SuperFlux のソフトアタック検出力は実装・調整に依存。A2 は無音 50 ms で通る見込みだが、無音なし
  レガート連打は B-3 でも苦手（スコープ外）。
- t0 の circular mean は外れ値に弱い。実録音の数値次第で C-3 を発動。
- 2 時間ルール: いずれかの調整が 2 時間を超えたら、状況と選択肢を報告して判断を仰ぐ。
