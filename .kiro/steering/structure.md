# structure

## ディレクトリ

```
src/amt_app/
  __init__.py   パッケージ入口。main() が CLI を起動する
  audio.py      音声の読み込み（load_audio, UnsupportedAudioError）
  f0.py         pYIN による f0 推定（estimate_f0 -> F0Result）
  notes.py      f0 系列 -> note 列への分割（Note, f0_to_notes）
  midi.py       note 列 -> MIDI シリアライズ（notes_to_midi, notes_to_midi_bytes）
  pipeline.py   上記を繋ぐ transcribe() -> TranscriptionResult
  cli.py        コマンドライン入口
  api.py        FastAPI（POST /api/transcribe, GET /api/health, GET /）
web/index.html  フロントエンド（1 ファイル）
tests/          pytest（合成音による決定的テスト）
data/raw/       サンプル音源（README 掲載分のみ追跡。他は .gitignore）
docs/           スクリーンショット等
```

## データの流れ

```
audio → load_audio → estimate_f0 (pYIN) → f0_to_notes → Note[] → notes_to_midi → MIDI
```

`transcribe()`（pipeline.py）がこの流れを束ねる。各段は関数境界で分かれており、f0 推定だけ、
分割だけ、MIDI 化だけを独立に差し替えられる。推定器を交換するときは `f0.py` の層のみ触る。

## 主要な型

- `F0Result`（f0.py）: f0 [Hz, NaN=unvoiced], voiced_flag, voiced_prob, times, sr, hop_length。
- `Note`（notes.py）: start, end（秒）, pitch（MIDI 番号, 60=C4）, confidence。duration/name は派生。
- `TranscriptionResult`（pipeline.py）: notes, duration, sr, elapsed。to_dict() で API に渡す。

## 拡張の方針

- BPM・拍子・開始位置は「外から渡せる」構造にする。自動推定器は将来この入力の前段に差し込む。
- リズム量子化では「1 拍の分割数」を単一の定数に固定しない。拍ごとに分割を変えられる構造にし、
  後から 3 連符を追加できるようにする（今回 3 連符自体は実装しない）。
- 評価用スクリプトとデータ（正解 note 列、生成物）の置き場所は spec で定める。`.gitignore` が
  `*.mid` と `data/*` を広く無視しているため、追跡したい成果物は明示的に例外指定する。

## エントリポイントと設定

- CLI: `pyproject.toml` の `[project.scripts] amt-app = "amt_app:main"`。
- API: `amt_app.api:app`。`web/` は `api.py` から相対パスで配信。
- 設定: steering は `.kiro/steering/`。spec は `.kiro/specs/<name>/` に requirements/design/tasks を置く。
