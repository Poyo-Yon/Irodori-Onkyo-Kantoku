# Irodori-Onkyo-Kantoku（彩り音響監督）

日本語のセリフに、Irodori TTS用の演技タグを自動で付けるツールです。直前の発言と読み上げたいセリフを受け取り、言葉はそのままに、声の調子や息づかいを指定するタグを挿入します。

タグの判定には日本語DistilBERTを使います。インストール後は外部APIやLLMを使わず、CPUでオフライン処理できます。音声の合成には別途 [Irodori-TTS](https://github.com/Aratako/Irodori-TTS) が必要です。これは非公式の補助ツールです。

**[モデル同梱版をダウンロード](https://github.com/Poyo-Yon/Irodori-Onkyo-Kantoku/releases/tag/v0.1.0)**　[インストール](#インストール) · [Pythonで使う](#pythonで使う) · [モデルの評価と制約](MODEL_CARD.md)

![同じ「本当に？」に対し、直前の発言によって喜び、悲しみ、驚き、心配のタグを選ぶ例](docs/images/acting.png)

## 同じセリフを、どう演じ分ける？

たとえば、返事はどれも「本当に？」。直前のひと言だけを変えて、実際にモデルに渡した結果です。

| 直前の発言 | Irodori TTSに渡す文字列 |
| --- | --- |
| チケット、当たったよ！ | `[excited]本当に？` |
| もう会えないかもしれない。 | `[sad]本当に？` |
| あのね、ずっと好きだったんだ。 | `[surprised]本当に？` |
| 大丈夫。もう痛くないよ。 | `[worried]本当に？` |

声の調子に加えて、吐息や笑い声のタグを組み合わせることもあります。

- `[soft exhale][relieved]よかった。これで、やっと眠れる。`
- `[soft chuckle][amused]ふふっ、その五分、もう三回目だよ。`

## インストール

Python 3.12（64ビット）の新しい仮想環境を使う例です。Windows 11、Python 3.12、CPU版PyTorchで動作を確認しました。ダウンロードする wheel は約255 MiB です。初回は別途、PyTorchや日本語辞書なども取得します。

次のコマンドは Windows の PowerShell で実行します。仮想環境の有効化は不要です。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install "https://github.com/Poyo-Yon/Irodori-Onkyo-Kantoku/releases/download/v0.1.0/irodori_acting-0.1.0-py3-none-any.whl"
```

GitHubの「Code → Download ZIP」には重みが含まれません。上記の手順なら、別途モデルを配置する必要はありません。

## 使い方

![会話を入力し、返事に演技タグを付け、Irodori TTSで音声を合成する3ステップ](docs/images/usage.png)

1. **直前の発言と、読み上げたいセリフを分けて用意します。** たとえば、相手の「チケット、当たったよ！」に「本当に？」と返す場面です。
2. **両方をモデルに渡します。** この例では返事に喜びのタグが付き、`[excited]本当に？` が返ります。
3. **返ってきた文字列だけをIrodori TTSに渡します。** 直前の発言は読み上げません。チャットの画面や字幕には、元の「本当に？」をそのまま使えます。

### コマンドで試す

```powershell
.\.venv\Scripts\python.exe -m irodori_acting --context "チケット、当たったよ！" "本当に？"
```

出力例

```text
[excited]本当に？
```

セリフだけを渡すときは `--context` を省けます。仮想環境を有効化している場合は `irodori-acting "本当に？"` でも実行できます。

### Pythonで使う

会話アプリで使う場合は、起動時に一度だけモデルを読み込み、発話ごとに `predict` を呼び出します。

```python
from irodori_acting import ActingTagger

tagger = ActingTagger()
print(tagger.predict("本当に？", context="チケット、当たったよ！"))
print(tagger.predict("よかった。これで、やっと眠れる。"))
```

- タグの必要がないと判断したときは、元のセリフを返します。親密な演技の一部は既定で除外します。許可するには `ActingTagger(allow_intimate=True)` または `--allow-intimate` を使います。
- セリフにはタグのない原文を指定してください。空のセリフ、半角の `[]` や `<>` を含むセリフ、文脈と特殊トークンを含めて512トークンを超える入力は `ValueError` になります。
- 長い返事は一文ずつ処理し、二文目からは直前のセリフの原文を `context` に渡せます。途中で気持ちが変わる場面では演技が意図と異なることがあります。

## ライセンス

- 独自の推論コード・CLI・テストは [MIT](LICENSE) です。
- 学習済みモデル、設定、トークナイザーは [Apache-2.0](LICENSE-APACHE) です。[原著作権表示・変更点](NOTICE) と [モデル情報](MODEL_CARD.md) もご確認ください。
- Irodori-TTS本体、音声、学習用会話は含みません。各依存パッケージと音声合成側にはそれぞれの利用条件が適用されます。
