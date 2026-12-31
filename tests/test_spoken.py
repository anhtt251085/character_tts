import random
import re

import pytest

from live.spoken import spoken

CASES = {
    "en": {
        "Call 911 now.": "Call nine one one now.",
        "Call 999.": "Call nine nine nine.",
        "It cost 999 dollars.": "It cost nine hundred ninety-nine dollars.",
        "Text HOME to 741741.": "Text HOME to seven four one seven four one.",
        "At 7:30 pm, 7:05 or 7:00.": "At seven thirty pm, seven oh five or seven o'clock.",
        "$5.50 in 1984, 1,250 in 2026": "five dollars and fifty cents in nineteen eighty-four, one thousand two hundred fifty in twenty twenty-six",
        "the 21st, 3-5 days, 2.5%, the 1990s": "the twenty-first, three to five days, two point five percent, the nineteen nineties",
    },
    "vi": {
        "Gọi 115 ngay nhé.": "Gọi một một năm ngay nhé.",
        "115 người trả 115.000 đồng": "một trăm mười lăm người trả một trăm mười lăm nghìn đồng",
        "Số 113 hoặc 114 nhé.": "Số một một ba hoặc một một bốn nhé.",
        "Số tiền là 35000, cho 115 người.": "Số tiền là ba mươi lăm nghìn, cho một trăm mười lăm người.",
        "Gọi 0912 345 678.": "Gọi không chín một hai, ba bốn năm, sáu bảy tám.",
        "Gọi món 35000 đồng": "Gọi món ba mươi lăm nghìn đồng",
        "21, 25, 101, 1005": "hai mươi mốt, hai mươi lăm, một trăm lẻ một, một nghìn không trăm lẻ năm",
        "Thứ 4, 7h30, ngày 30/4, 2,5 kg": "Thứ tư, bảy giờ ba mươi, ngày ba mươi tháng tư, hai phẩy năm ki lô gam",
    },
    "ja": {
        "すぐに119番に電話してね。": "すぐに百十九番に電話してね。",
        "110番して。": "ひゃくとおばんして。",
        "0120-279-338に電話して": "ゼロいちにゼロのにななきゅうのさんさんはちに電話して",
        "電話は0120-783-556だよ": "電話はゼロいちにゼロのななはちさんのごごろくだよ",
        "番号は12345、値段は12345円": "番号はいちにさんよんご、値段は一万二千三百四十五円",
        "１１９番、7:30に、10000000円": "百十九番、七時三十分に、一千万円",
        "2500円、50%、5kmの道": "二千五百円、五十パーセント、五キロメートルの道",
    },
}


@pytest.mark.parametrize("lang,text,said", [(l, t, s) for l, c in CASES.items() for t, s in c.items()])
def test_numbers_are_written_as_said(lang, text, said):
    assert spoken(text, lang) == said


def test_text_without_digits_is_untouched_and_no_digit_ever_reaches_the_voice():
    assert spoken("Gọi một một năm - ngay!", "vi") == "Gọi một một năm - ngay!"
    rnd = random.Random(1)
    for lang in CASES:
        for _ in range(5000):
            text = "".join(rnd.choice("01234567890123456789 .,:/-$%h#kđ°C年番a(+~５") for _ in range(rnd.randint(1, 14)))
            assert not re.search(r"\d", spoken(text, lang)), text
