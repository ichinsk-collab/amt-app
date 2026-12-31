# tech

## スタック

- 言語: Python 3.13（`.python-version` = 3.13）。
- パッケージ管理: uv（`pyproject.toml` + `uv.lock`）。src レイアウト。
- 信号処理 / f0 推定: librosa 1.0（pYIN）、numpy、scipy、soundfile。
- MIDI: mido。
- API: FastAPI + uvicorn（`python-multipart` でアップロード受け）。
- フロント: `web/index.html` 1 ファイル（Vanilla JS + Canvas）。ビルド工程なし。
- テスト: pytest（`tests/`）。Lint/format: ruff（line-length = 100）。

## コマンド

```bash
uv sync                                     # 依存解決
uv run amt-app <audio>                      # CLI
uv run uvicorn amt_app.api:app --reload     # Web UI (http://127.0.0.1:8000)
uv run pytest                               # テスト
uv run ruff check .                         # Lint
```

## 主要パラメータ（現状）

- 解析サンプルレート: 22.05 kHz モノラル。
- pYIN: fmin = 150 Hz, fmax = 1100 Hz, hop_length = 512（22.05 kHz で約 23.22 ms/フレーム）。
- note 分割: 中央値フィルタ 7 フレーム（約 162.5 ms）→ 半音丸め → run-length →
  同一音高で 30 ms 未満の間隙を結合 → 50 ms 未満の note を除去 → 平均 voicing 確率 0.3 未満を除去。
- MIDI: TICKS_PER_BEAT = 480。現状はテンポ 120 BPM 固定で秒をそのまま tick に変換し、
  拍子記号を書き込まない（rhythm-quantization で改める対象）。

## 規約

- 会話・spec・README・ドキュメントは日本語。
- コード中のコメントと docstring は英語（既存に合わせる）。
- 依存ライブラリの追加は、手法選択時に承認されたものに限る。
- 閾値などの細かい値は実装側で決めてよいが、変更の前後で評価値を報告する。

## テストの方針

- テストは合成音を使い、期待出力が既知で決定的・高速に保つ（実録音や外部データに依存しない）。
- MIDI は「ヘッダ有無」だけでなく、テンポ・拍子・tick 値を読み返して検証する（今後追加）。
- 既存テストを仕様変更で変える場合は、理由を示して所有者の承認を得る。

## 開発環境メモ

- 想定開発機は MacBook Air (M1, メモリ 8 GB)。重いモデルを候補に挙げる場合は、この環境で
  動作可能かを必ず併記する。
- m4a は libsndfile が非対応のため現状読めない（librosa 1.0 で audioread フォールバック廃止）。
