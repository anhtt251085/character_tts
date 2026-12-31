"""Write numbers the way they are said, so no voice has to guess how to read digits.

`spoken(text, lang)` is applied to each sentence just before the voice gets it. The
persona already asks the LLM for words; this catches the times it forgets. Emergency
and phone numbers come first, because a misread one does the most harm.
"""
import re
import unicodedata

EN = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
      "seventeen eighteen nineteen").split()
EN_TENS = "x x twenty thirty forty fifty sixty seventy eighty ninety".split()
EN_ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth",
          "twelve": "twelfth"}
VI = "không một hai ba bốn năm sáu bảy tám chín".split()
JA = ["ゼロ", *"一二三四五六七八九"]
JA_DIGITS = "ゼロ いち に さん よん ご ろく なな はち きゅう".split()


def _en(n):
    if n < 20:
        return EN[n]
    if n < 100:
        return EN_TENS[n // 10] + (f"-{EN[n % 10]}" if n % 10 else "")
    for size, name in ((10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (1000, "thousand"), (100, "hundred")):
        if n >= size:
            return f"{_en(n // size)} {name}" + (f" {_en(n % size)}" if n % size else "")


def _vi_group(n, full):
    """Up to 999; `full` says the leading zeros, as inside a longer number."""
    out, (h, t, u) = [], (n // 100, n // 10 % 10, n % 10)
    if h or full:
        out += [VI[h], "trăm"]
    if t == 1:
        out.append("mười")
    elif t:
        out += [VI[t], "mươi"]
    elif u and out:
        out.append("lẻ")
    if u:
        out.append("mốt" if u == 1 and t > 1 else "lăm" if u == 5 and t else VI[u])
    return " ".join(out)


def _vi(n, full=False):
    if n == 0:
        return VI[0]
    if n >= 10**9:
        return f"{_vi(n // 10**9)} tỷ" + (f" {_vi(n % 10**9, True)}" if n % 10**9 else "")
    out = []
    for size, name in ((10**6, " triệu"), (1000, " nghìn"), (1, "")):
        if part := n // size % 1000:
            out.append(_vi_group(part, full or bool(out)) + name)
    return " ".join(out)


def _ja(n):
    if n == 0:
        return JA[0]
    out = ""
    for size, name in ((10**12, "兆"), (10**8, "億"), (10**4, "万"), (1, "")):
        part = n // size % 10**4
        if part:
            for s, k in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
                if d := part // s % 10:
                    out += ("" if d == 1 and k and not (part == 1000 and name) else JA[d]) + k
            out += name
    return out


CARDINAL = {"en": _en, "vi": _vi, "ja": _ja}
POINT = {"en": " point ", "vi": " phẩy ", "ja": "点"}
MINUS = {"en": "minus ", "vi": "âm ", "ja": "マイナス"}
TO = {"en": " to ", "vi": " đến ", "ja": "から"}
PERCENT = {"en": " percent", "vi": " phần trăm", "ja": "パーセント"}
UNITS = {  # written after a number
    "en": {"km": " kilometers", "kg": " kilograms", "cm": " centimeters", "°C": " degrees Celsius",
           "°F": " degrees Fahrenheit", "°": " degrees", "k": " thousand"},
    "vi": {"km": " ki lô mét", "kg": " ki lô gam", "cm": " xen ti mét", "°C": " độ C", "°F": " độ F", "°": " độ",
           "k": " nghìn", "vnđ": " đồng", "vnd": " đồng", "đ": " đồng", "₫": " đồng"},
    "ja": {"km": "キロメートル", "kg": "キログラム", "cm": "センチメートル", "℃": "度", "°C": "度", "°F": "度", "°": "度"},
}
MONEY = {"en": {"$": ("dollar", "dollars"), "£": ("pound", "pounds"), "€": ("euro", "euros"), "¥": ("yen", "yen")},
         "vi": {"$": " đô la", "£": " bảng", "€": " ơ rô", "¥": " yên"},
         "ja": {"$": "ドル", "£": "ポンド", "€": "ユーロ", "¥": "円"}}

EMERGENCY = {"en": {"911", "988", "999", "112", "111", "000", "995"}, "vi": {"111", "112", "113", "114", "115"}, "ja": set()}
ALWAYS = {"911", "988"}  # in English these are never amounts worth protecting
CALLING = {
    "en": re.compile(r"\b(call|dial|text|phone|ring|emergency|hotline|helpline|police|ambulance|number)", re.I),
    "vi": re.compile(r"gọi|bấm|nhắn|cấp cứu|khẩn cấp|tổng đài|đường dây|hotline|công an|cứu hỏa|số điện thoại", re.I),
    "ja": re.compile(r"電話|番号|ダイヤル|通報|かけ"),
}
VI_NUMBER = re.compile(r"\bsố\b", re.I)  # "số 113": enough for an emergency number, too vague for longer ones
AMOUNT = re.compile(  # what follows shows the number is a quantity, whatever the sentence is about
    r"\s*(%|°|℃|円|人|個|分|時|日|年|回|ドル|k\b|đ\b|₫|km|kg|cm|vn[dđ]|đồng|nghìn|ngàn|triệu|tỷ|người|lần|phút|giờ|ngày|tuổi|"
    r"people|times|minutes?|hours?|days?|years?|dollars?|percent|thousand|million)", re.I)

DATE = re.compile(r"\d{4}-\d{1,2}-\d{1,2}(?!\d)")
# Not inside a word or number. Japanese has no spaces, so its letters may come right before.
START = r"(?<![^\W\u3040-\u30ff\u3005\u4e00-\u9fff])(?<![.,])"
GROUPS = re.compile(START + r"\+?\(?\d+\)?(?:[ .\-]\(?\d+\)?)+(?![\d%:/,]|\.\d)")
PLAIN = re.compile(START + r"(?<![:/\-])\d+(?![\d:/]|[.,]\d)")
TIME = re.compile(r"(?<![\d:.,])([01]?\d|2[0-4])(?::([0-5]\d)|h([0-5]\d)?)(?![\d:A-Za-z])(\s*[ap]\.?m\b)?", re.I)
SLASH = re.compile(r"(?<![\d/.,])(\d{1,2})/(\d{1,2})(?:/(\d{4}))?(?![\d/])")
ORDINAL = re.compile(r"(?<![\w.,])(\d+)(?:st|nd|rd|th)\b", re.I)


def _forms(lang):
    """A number with its separators. Vietnamese writes 25.000 and 2,5; the others 25,000 and 2.5."""
    if lang == "vi":
        return r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?"
    return r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"


def _digits(s, lang):
    words = {"en": EN, "vi": VI, "ja": JA_DIGITS}[lang]
    groups = [g for g in re.split(r"\D+", s) if g]
    if lang == "ja":
        return "の".join("".join(words[int(d)] for d in g) for g in groups)
    return ", ".join(" ".join(words[int(d)] for d in g) for g in groups)


def _number(s, lang):
    if lang == "vi" and re.fullmatch(r"\d{1,3}(\.\d{3})+(,\d+)?", s):
        s = s.replace(".", "").replace(",", ".")
    else:
        s = s.replace(",", "." if lang == "vi" else "")
    whole, _, part = s.partition(".")
    if len(whole) > 15 or (len(whole) > 1 and whole[0] == "0"):
        out = _digits(whole, lang)
    else:
        out = CARDINAL[lang](int(whole))
    if part:
        out += POINT[lang] + ("" if lang == "ja" else " ").join(
            JA[int(d)] if lang == "ja" else CARDINAL[lang](int(d)) for d in part)
    return out


def _year(n):
    if n % 100 == 0 and n % 1000:
        return f"{_en(n // 100)} hundred"
    if n % 1000 < 10:
        return _en(n)
    return f"{_en(n // 100)} " + (f"oh {_en(n % 100)}" if n % 100 < 10 else _en(n % 100))


def _time(m, lang):
    h, minute, half = int(m[1]), int(m[2] or m[3] or 0), (m[4] or "").strip()
    if lang == "en":
        said = _en(minute) if minute > 9 else f"oh {_en(minute)}" if minute else "" if half else "o'clock" if h < 13 else "hundred"
        return " ".join(x for x in (_en(h), said, half) if x)
    if lang == "vi":
        return f"{_vi(h)} giờ" + (f" {_vi(minute)}" if minute else "") + (f" {half}" if half else "")
    return f"{_ja(h)}時" + (f"{_ja(minute)}分" if minute else "")


def _slash(m, lang):
    a, b, year = int(m[1]), int(m[2]), m[3]
    if lang == "vi" and 1 <= a <= 31 and 1 <= b <= 12 and (year or re.search(r"(ngày|mùng|hôm)\s*$", m.string[:m.start()], re.I)):
        return f"{_vi(a)} tháng {'tư' if b == 4 else _vi(b)}" + (f" năm {_vi(int(year))}" if year else "")
    if 0 < a < b <= 10 and not year:
        if lang == "en":
            low = {2: "half", 4: "quarter"}.get(b) or _ordinal(b)
            return f"{_en(a)} {low}" + ("s" if a > 1 else "")
        return f"{_vi(a)} phần {_vi(b)}" if lang == "vi" else f"{_ja(b)}分の{_ja(a)}"
    if lang == "ja" and 1 <= a <= 12 and 1 <= b <= 31:
        return f"{_ja(a)}月{_ja(b)}日"
    return " ".join(_number(x, lang) for x in (m[1], m[2], year) if x)


def _ordinal(n):
    head, sep, last = re.fullmatch(r"(.*?)([ -]?)(\w+)", _en(n)).groups()
    return head + sep + (EN_ORD.get(last) or (last[:-1] + "ieth" if last.endswith("y") else last + "th"))


def _money(sign, s, lang):
    if lang != "en":
        return _number(s, lang) + MONEY[lang][sign]
    one, many = MONEY["en"][sign]
    whole, _, cents = s.replace(",", "").partition(".")
    out = f"{_number(whole, lang)} {one if whole == '1' else many}"
    if sign == "£" and len(cents) == 2 and int(cents):
        return f"{out} {_en(int(cents))}"
    if len(cents) == 2 and sign in "$€" and int(cents):
        return out + f" and {_en(int(cents))} cent" + ("s" if int(cents) > 1 else "")
    return f"{_number(s, lang)} {many}" if cents and int(cents) else out


def spoken(text, lang):
    text = re.sub(r"[０-９．，：％＋－]+", lambda m: unicodedata.normalize("NFKC", m[0]), text)
    if not re.search(r"\d", text):
        return text
    calling = bool(CALLING[lang].search(text))

    def groups(m):
        s, digits = m[0], re.sub(r"\D", "", m[0])
        parts = [p for p in re.split(r"\D+", s) if p]
        amount = AMOUNT.match(text, m.end()) or DATE.fullmatch(s) or re.fullmatch(r"[1-9]\d{0,2}(\.\d{3})+", s)
        phone = (parts[0][0] == "0" or s[0] in "+(") and len(digits) >= 8 or len(digits) >= 9 and len(parts) > 2
        short = calling and len(digits) >= 5 and all(len(p) > 1 for p in parts)
        return _digits(s, lang) if (phone or short) and not amount else s

    def plain(m):
        s = m[0]
        if AMOUNT.match(text, m.end()):
            return s
        emergency = calling or lang == "en" and s in ALWAYS or lang == "vi" and VI_NUMBER.search(text)
        if s in EMERGENCY[lang] and emergency or calling and len(s) > 4:
            return _digits(s, lang)
        return s

    text = GROUPS.sub(groups, text)
    text = PLAIN.sub(plain, text)
    if lang == "ja":
        text = re.sub(r"(?<!\d)110番", "ひゃくとおばん", text)
        text = re.sub(r"[#＃](\d+)", lambda m: "シャープ" + _digits(m[1], lang), text)
    if lang == "vi":  # the fourth weekday and month have their own word
        text = re.sub(r"\b(thứ|tháng) 4\b(?![.,/]\d)", r"\1 tư", text, flags=re.I)
    text = DATE.sub(lambda m: m[0].replace("-", " "), text)
    text = TIME.sub(lambda m: _time(m, lang), text)
    text = SLASH.sub(lambda m: _slash(m, lang), text)
    if lang == "en":
        text = ORDINAL.sub(lambda m: _ordinal(int(m[1])) if len(m[1]) < 16 else _digits(m[1], lang), text)
    num = _forms(lang)
    text = re.sub(rf"([$£€¥])\s?({num})", lambda m: _money(m[1], m[2], lang), text)
    text = re.sub(rf"({num})\s?[-–~〜]\s?(?={num})", lambda m: _number(m[1], lang) + TO[lang], text)
    text = re.sub(rf"(?<![\w\d])[-−](?={num})", MINUS[lang], text)
    if lang == "en":
        text = re.sub(r"(?<![\w.,])(?:19|20)\d\d(?![\w%°]|[.,]\d)", lambda m: _year(int(m[0])), text)
        text = re.sub(r"(?<![\w.,])(19|20|)([2-9]0)['’]?s\b", lambda m: (
            _en(int(m[1])) + " " if m[1] else "") + _en(int(m[2]))[:-1] + "ies", text)
    after = "A-Za-z" if lang == "ja" else r"^\W\d_"  # Japanese puts no space after a unit
    units = "|".join(re.escape(u) for u in sorted(UNITS[lang], key=len, reverse=True))

    def number(m):
        out = _number(m[2], lang)
        if m[3]:
            unit = next((v for u, v in UNITS[lang].items() if u.lower() == m[3].lower()), "")
            out += PERCENT[lang] if m[3] == "%" else unit
            if lang == "en" and m[2] == "1" and unit in (" kilometers", " kilograms", " centimeters"):
                out = out[:-1]
        if lang == "ja":
            return (m[1] or "") + out
        glued = m.string[m.end():m.end() + 1].isalpha()
        return (m[1].rstrip("-") + " " if m[1] else "") + out + (" " if glued else "")

    return re.sub(rf"([^\W\d_]-?)?({num})(?:\s?(%|(?:{units})(?![{after}])))?", number, text, flags=re.I)
