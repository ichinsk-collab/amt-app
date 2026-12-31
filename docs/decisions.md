# 手法の選択記録 — rhythm-quantization

各項目について、提示した選択肢・出典・採用した手法を記録する。採用理由は所有者が記入する
（「理由（本人記入）」欄は空けてある。Kiro は代筆しない）。

---

## A. f0 推定

**確定: A-1 pYIN、hop=512 → 256 に変更。PESTO はアプリ完成後の退避として残す。**

### 段取りと決定の経緯（所有者の決定: 選択肢 b → hop=256 で確定）

- 評価の土台（R1）の直後に実測して A を再確認する方針（選択肢 b）で進めた。
- フェーズ 1.1 の実測（2026-12-30, eval/exp_hop.py, 合成音の 16 分音階 120–200 BPM）:
  - hop=512（現状）は上限 160 BPM（180 BPM 以上で 8 音中 7 音に欠落、exact 0.88）。
  - hop=256 は計測範囲上限 200 BPM まで音高列が完全（exact 1.00）。
  - 中央値フィルタ窓幅 7→5 は、この合成音では効果なし。崩れの主因はフレーム分解能。
  - 注意: 合成音の作り方で閾 BPM は動くため、結論は数値そのものでなく傾向
    （hop を半分にすると上限 BPM がはっきり上がる）。
- 判断: 譜割り目標（最小音価 16 分、受け入れ条件 80–140 BPM）に対し hop=256 で十分余裕があり、
  PESTO を導入する動機が数値上は薄い。依存も増えず説明も単純。よって **pYIN(hop=256) で確定**し、
  1.2（PESTO 実測）はスキップした。
- 退避（A-3 PESTO）: アプリ完成後に自分の録音で精度が悪かった場合に検討する。実測のため
  pesto（PyTorch）を一時導入してよい（手法選択時に承認した依存として扱う）。採用しなければ外す。
- 代償: hop=256 はフレーム数 2 倍で計算量が増える。単旋律・短いクリップでは実用範囲。応答時間は
  実録音の前後比較（フェーズ 5）で実測する。

### 選択肢と出典

- **A-1 pYIN（採用）**: M. Mauch and S. Dixon, "pYIN: A Fundamental Frequency Estimator
  Using Probabilistic Threshold Distributions," ICASSP 2014. DOI: 10.1109/ICASSP.2014.6853678。
  各フレームで YIN の difference function を計算し、候補周期の確率分布を保持して HMM で最尤
  系列を復号する。追加依存ゼロ、CPU で動作、内部を説明できる。
- A-2 CREPE: J. W. Kim, J. Salamon, P. Li, J. P. Bello, "CREPE: A Convolutional Representation
  for Pitch Estimation," ICASSP 2018（arXiv:1802.06182）。学習済み CNN。重み約 84 MB、
  TensorFlow 依存。
- A-3 PESTO: A. Riou et al., "PESTO: Real-Time Pitch Estimation with Self-supervised
  Transposition-equivariant Objective," TISMIR 8(1):334-352, 2025（arXiv:2508.01488）。
  約 13 万パラメータの軽量 NN、PyTorch 依存。
- A-4 SwiftF0: L. Nieradzik, "SwiftF0: Fast and Accurate Monophonic Pitch Detection," 2025
  （arXiv:2508.18440、プレプリント・査読状況未確認）。約 9.6 万パラメータ。

### 比較の要点（Kiro 記）

- 今回の目的は譜割り（リズム量子化）。f0 を替えても現状の原因 1〜5（テンポ無し・量子化無し・
  区切り）は直らない。f0 が効くのは原因 6（速い 16 分音符の崩れ）のみ。
- 論文の数値はいずれもトランペット専用の評価ではなく、データセット・評価条件が異なるため単純
  比較できない。
- pYIN は追加依存ゼロで最もリスクが低く、既存テスト 9 件の前提でもある。

### 理由（本人記入）

- pYIN は内部を辿って説明できる。CREPE/PESTO/SwiftF0 は「学習済みモデルがそう出力した」以上の説明が難しい。
- PESTO も軽量なので、軽量性では pYIN と差がつかない。差がつくのは、pYIN が追加依存ゼロで
  動作し、処理の中身を説明できる点である。
- 原因6(テンポが上がると音高列が崩れる)への対処は、モデル変更ではなく hop を 512 から 256 に
  下げることで足りた。モデルを替える動機が数値上なかったため、依存ゼロと説明可能性を優先して
  pYIN を継続した。

---

## B. 音の区切り（segmentation）

**採用: B-3 SuperFlux（ビブラート抑制付き onset 検出）。退避方針 (B-3a)。**

### 選択肢と出典

- B-1 現行継続: 中央値フィルタ＋同一音高の run-length 結合。特定論文に基づかない自前ヒューリスティック。
- B-2 標準 onset 併用: J. P. Bello, L. Daudet, S. Abdallah, C. Duxbury, M. Davies, M. B. Sandler,
  "A Tutorial on Onset Detection in Music Signals," IEEE Trans. Speech and Audio Processing, 13(5),
  2005. DOI: 10.1109/TSA.2005.851998（IEEE 本文は未確認。librosa の onset_strength/onset_detect で実装可）。
- **B-3 SuperFlux（採用）**: S. Böck and G. Widmer, "Maximum Filter Vibrato Suppression for Onset
  Detection," Proc. DAFx 2013（題名・著者・会議・年は既知、PDF 本体は未確認）。spectral flux の比較に
  周波数方向の最大フィルタを噛ませ、ビブラートの緩やかな周波数変動を onset と誤検出しないようにする。
  madmom に SuperFluxProcessor として実装がある。
- B-4 HMM によるノート追跡（Tony 方式）: M. Mauch et al., "Computer-aided Melody Note Transcription
  Using the Tony Software: Accuracy and Efficiency," Proc. TENOR 2015（ページ本体未確認）。

### 退避方針（所有者の決定: B-3a）→ 自前実装に確定

- madmom を Python 3.13 / NumPy 2 系で導入可能か検証した（2026-12-30、使い捨て venv）。結果:
  madmom 0.16.1（最新、wheel なし sdist のみ）は Cython 未宣言で素のインストール不可。Cython を
  足せばビルドは通るが、import 時に `from collections import MutableSequence`（Python 3.10 で削除）で
  失敗する。setuptools を <81 に下げても別の非互換が連鎖し、ソース修正なしには動かない。
- したがって madmom は使わず、**SuperFlux 相当（spectral flux + 周波数方向の最大フィルタ）を
  librosa/numpy で自前実装する**ことに確定（追加依存ゼロ、工数増）。B-2 へは退避しない。

### 比較の要点（Kiro 記）

- A2（同音連打）を満たすには音高以外の手がかり（onset）が要る。B-1 のままでは A2 を落とす見込み。
- SuperFlux の最大フィルタはビブラートの緩やかな変化だけを打ち消し、連打の鋭いアタックには効き続ける。
  よって A5（ビブラート非分割）と A2（連打分割）を両立しやすく、連打検出は B-2 比で弱くならない。
- A2 のテストは無音 50 ms を挟むため無音でも区切れる。無音のないレガート連打は B-2/B-3 とも苦手で、
  これは今回のスコープ外。

### 実測による設計修正（2026-12-31, フェーズ 2）→ 無音区切りを主軸（案1）

SuperFlux を自前実装し合成音で測った結果、受け入れ条件（A2・A5）に対しては onset ピークより
エネルギー（RMS）の谷＝無音区切りの方が頑健だった。

| 手法 | 同音連打(4 期待) | ビブラート(1 期待) | 判定 |
|---|---|---|---|
| SuperFlux onset ピーク | 3〜12（不安定、先頭取りこぼし） | 15〜30（大量の誤検出） | A2・A5 とも不可 |
| RMS の谷 = 無音区切り | 4（安定） | 1（安定、閾値 -30〜-50 dB で頑健） | A2・A5 とも可 |

- 原因: 合成ビブラートは ±40 cents・5 Hz の周波数変調で振幅はほぼ一定（RMS 比 1.11）。基音・倍音が
  40 cents 動くとメルビンを跨ぎ、82 メルビン解像度ではフラックスが周期ごとに立つ。最大フィルタ幅を
  広げるとビブラートは消えるが本物の onset も潰れ、クリーンな両立点が合成音で見つからない。
- 受け入れ条件 A2 は「50 ms の無音を挟んだ連打」。無音があるので RMS の谷で区切る方が素直で頑健。
  ビブラートは振幅一定なので谷が無く 1 音のまま保たれる。
- 所有者の決定（案1）: **無音（エネルギーの谷）区切りを主軸**にし、SuperFlux onset は無音のない
  連打や音高変化時のアタック確認の補助として弱く併用する。SuperFlux の実装（onset.py）は残す。
- 経緯の意味: 評価の土台で手法を測って設計を修正した measured-first の実例。詳細は
  docs/development-log.md に時系列で記録。

### 理由（本人記入）

- トランペットは同音連打もビブラートも頻出であるため、その二つに強いモデルが必須。
- レガート連打が検出できなかった場合、別の手立てを考える。

---

## C. 位相 t0 の推定

**採用: C-1 円周平均（circular mean）。退避として C-3（ロバスト円周推定）を design に明記。**

### 問題設定

grid は g_k = t0 + k·(Δ/q)。grid 間隔 Δ/q は BPM と q から決まるが、t0（grid 原点のずれ）は未知で
発音時刻列から推定する。各発音時刻を Δ/q で割った余り r_i = s_i mod (Δ/q) は周期 Δ/q で循環する量
なので、単純平均は周期の境目で破綻する（R3.2）。

### 選択肢と出典

- **C-1 円周平均（採用）**: 余りを角度 θ_i = 2π·r_i/(Δ/q) に写し、単位円上ベクトルの平均の偏角を
  代表角とする。t0 = (Δ/q)·(θ̄/2π)。出典: K. V. Mardia and P. E. Jupp, *Directional Statistics*,
  Wiley, 1999（確認済み）／ S. R. Jammalamadaka and A. SenGupta, *Topics in Circular Statistics*,
  World Scientific, 2001, §1.3（確認済み）。実装は scipy.stats.circmean（既存依存）。
- C-2 全探索 + ロバスト損失: t0 を 1 周期で刻み、最近傍 grid 点までの距離和（L1/Huber 等）を最小化。
  ロバスト損失は P. J. Huber, *Robust Statistics*, Wiley, 1981（本文未確認）。numpy のみ。
- **C-3 ロバスト円周推定（退避として採用）**: 円周中央値、または円周平均の trimmed 版（外れ値を落として
  再計算）。出典: Mardia & Jupp 1999（確認済み）／ N. I. Fisher, *Statistical Analysis of Circular
  Data*, Cambridge Univ. Press, 1993（本文未確認）。numpy/scipy のみ。

### 退避方針（所有者の決定）

- 最初は軽い C-1（円周平均）で実装する。合成音の受け入れ条件（A1・A3、外れ値なし）は C-1 で満たせる見込み。
- トランペットは抜けの悪いアタックや音を外すことがあり外れ値を出しやすい。実録音で C-1 が外れ値に
  引っ張られた場合に C-3（trim つき円周平均 / 円周中央値）へ差し替えられるよう、design に C-3 の設計を
  書いておく。C-1 と C-3 を比較できる形にする。
- 追加依存は発生しない（scipy は既存依存）。

### 理由（本人記入）

- トランペットは抜けの悪いアタックや音を外すことがあり外れ値を出しやすいため、実際の録音で精度が悪かった場合はロバスト性の高いC-3に変更したいが、現状は軽量優先。

---

## D. grid への割り当て（量子化の本体）

**採用: D-1 最近傍 grid 点への丸め。退避として D-2（Cemgil の Bayes 量子化）を design に明記。**

### 問題設定

t0（C で決定）と grid 間隔が決まると grid が確定する。各 note の発音時刻 s_i を、どの grid 点
（整数 k_i）に割り当てるかを決めるのが D。割り当てが決まれば tick_i = (TICKS_PER_BEAT/q)·k_i
= (480/4)·k_i = 120·k_i で MIDI の tick が決まる。今回は全拍 q=4 固定、swing/3連符なし、BPM は
ユーザー入力で固定。

### 選択肢と出典

- **D-1 最近傍丸め（採用）**: k_i = round((s_i − t0)/(Δ/q))。各 note を独立に最も近い grid 点へ丸める。
  特定論文に依存しない標準的な量子化で、Cemgil et al. 2000 がベースラインに置くもの。numpy のみ。
- **D-2 Bayes 量子化（退避として採用）**: 楽譜上の位置（整数比リズム）を事前分布、演奏ゆらぎを尤度と
  してモデル化し、発音時刻列に対する事後確率最大の楽譜を選ぶ。出典: A. T. Cemgil, P. Desain,
  B. Kappen, "Rhythm Quantization for Transcription," Computer Music Journal 24(2):60–76, 2000
  （DOI 10.1162/014892600559218、確認済み）。
- D-3 HMM によるリズム推定: 音価列を隠れ状態、発音間隔(IOI)を出力とする HMM で最尤リズム列を復号。
  テンポ変動も状態に組み込める。出典: H. Takeda, N. Saito, T. Otsuki, M. Nakai, H. Shimodaira,
  S. Sagayama, "Hidden Markov model for automatic transcription of MIDI signals," IEEE MMSP 2002,
  pp.428–431（DOI 10.1109/mmsp.2002.1203337、確認済み）。

### 退避方針（所有者の決定）

- 最初は D-1（最近傍丸め）で実装する。現行の固定条件（q=4、swing/3連符なし、BPM 入力）では
  D-1 で合成音の受け入れ条件（A1・A3）を満たせる見込み。
- D の成否は C（t0 推定）に大きく依存する。t0 が正しければ D-1 の丸めで十分。
- 実録音で演奏ゆらぎが大きく D-1 が破綻する場合に D-2（Cemgil の Bayes 量子化）を検討できるよう、
  design に D-2 の設計を書いておく。
- 将来の 3 連符は「拍ごとに q を変える」構造（R3.8）で D-1 のまま対応する。D-2/D-3 の価値は
  分割やテンポ自体を推定する将来 spec で出る。

### 比較の要点（Kiro 記）

- D-2/D-3 の強み（リズム構造の事前知識、テンポ変動）は、今回あえて固定・入力化した部分なので効きにくい。
- Takeda et al. 2002 は MIDI（既に離散化された onset）前提のモデルで、音声由来の onset とは入力が異なる。

### 理由（本人記入）

- Bayes推定は演奏ゆらぎが大きい実録音で、D-1 より自然なリズムを復元しうるが、事前分布の設計が必要なのでD-1がうまくいかなかった際の代替案。HMMはテンポ変動を扱えてテンポ推定への拡張性があるが、MIDI入力前提なので、実録音との相性が悪い。
