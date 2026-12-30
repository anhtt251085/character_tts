# Reviewer guide (draft)

There are two separate jobs. The same person should not do both for one language,
because linguists have seen the prompts and what they test.

## Job 1: linguists check the text

One native linguist per language, before anyone records. Check `scripts.md` and that
language's lines in `bench/manifests/dev_prompts.jsonl`. For each line:

1. **Natural?** Would someone say this to a friend? Rewrite it if not.
2. **Spoken form right?** `spoken_text` is the line with numbers, dates and units written
   as said.
3. **Other right readings?** List each in `allowed_variants`. Anything not listed counts
   as an error, so missing readings punish a correct voice. `{a|b}` means either one.
4. **Critical units right?** `critical_units` are the words that must be correct, such as
   numbers, names and tone-bearing syllables.
5. Change `review` from `draft` to your initials and the date.

| Language | Look hardest at |
|---|---|
| Vietnamese | All six tones, regional wording, `năm/lăm` and `mười/mươi` in numbers, prices, dates |
| English | Stress that changes meaning (récord, recórd), contractions, times and prices |
| Japanese | Kanji readings, counters, pitch accent pairs such as 橋 and 箸, long vowels and っ |

Accept real regional pronunciation. The question is "right for this speaker?", not
"standard?".

## Job 2: listeners rate the voices

Listeners must be native speakers who are not the recorded speakers and not on the
project team. The spec asks for at least 12 per language for a pilot. For S1, start with
as many as you can get and report the number.

**To send out:** the listening pack folder and the instructions below in their language.
**Never send** the `.key.json` file, model names, or what you hope to find. Listeners
should not discuss samples until everyone is finished.

### English

- Use headphones in a quiet room. Open `index.html`. Stop after 20 to 30 minutes; your
  answers are kept in that browser.
- Judge what you hear, not what you think made it. Some samples may be real people.
- **Natural:** 1 very unnatural, 5 natural. **Accent:** 1 not native at all, 5 fully native.
  Any real regional accent can score 5.
- **Delivery:** choose the closest of neutral, cheerful, calm and serious.
- **Same speaker:** compare the voice only, not the words or sound quality.
  1 clearly different, 5 clearly the same.
- Tick a problem if you hear a wrong word, noise, robotic rhythm or a cut-off ending.
- There are no right answers. When finished, press **Download ratings** and return the file.

### Tiếng Việt

- Dùng tai nghe trong phòng yên tĩnh. Mở `index.html`. Nghỉ sau 20 đến 30 phút; câu trả
  lời được lưu trong trình duyệt đó.
- Chấm theo những gì bạn nghe được, đừng đoán ai hay máy nào tạo ra. Có thể có mẫu là người thật.
- **Natural (tự nhiên):** 1 rất thiếu tự nhiên, 5 tự nhiên. **Accent (giọng bản xứ):** 1 hoàn
  toàn không giống người bản xứ, 5 hoàn toàn như người bản xứ. Giọng vùng miền nào cũng có thể được 5.
- **Delivery (cách nói):** chọn cách gần nhất: neutral (bình thường), cheerful (vui tươi),
  calm (nhẹ nhàng), serious (nghiêm túc).
- **Same speaker (cùng một người):** chỉ so giọng, không so nội dung hay chất lượng âm thanh.
  1 rõ ràng là người khác, 5 rõ ràng là cùng một người.
- Đánh dấu lỗi nếu nghe thấy: wrong word (sai từ, kể cả sai dấu), noise (tạp âm),
  robotic rhythm (nhịp như máy), cut off (bị cắt cuối câu).
- Không có đáp án đúng sai. Khi xong, bấm **Download ratings** và gửi lại tệp.

### 日本語

- 静かな部屋でヘッドホンを使い、`index.html` を開いてください。20〜30分ごとに休憩してください。
  回答はそのブラウザーに保存されます。
- だれが、または何が作った音声かは考えず、聞こえたとおりに評価してください。本物の人の声が
  含まれることもあります。
- **Natural（自然さ）：** 1 とても不自然、5 自然。**Accent（母語話者らしさ）：** 1 まったく
  母語話者らしくない、5 完全に母語話者らしい。方言のアクセントでも5を付けてかまいません。
- **Delivery（話し方）：** 最も近いものを選んでください。neutral（ふつう）、cheerful（明るい）、
  calm（おだやか）、serious（まじめ）。
- **Same speaker（同じ話者か）：** 内容や音質ではなく、声だけを比べてください。
  1 明らかに別人、5 明らかに同じ人。
- 問題があれば印を付けてください。wrong word（語や読みの誤り）、noise（雑音）、
  robotic rhythm（機械的なリズム）、cut off（途中で切れている）。
- 正解はありません。終わったら **Download ratings** を押し、ファイルを返送してください。

## For the project team

- The current page shows the text while people rate, so it cannot measure whether words
  are understandable. That needs a separate task where listeners type what they hear.
- The page has no attention checks or real-human samples yet. Add both before the
  locked benchmark.
- Decide the rule for excluding careless raters before opening the key.
