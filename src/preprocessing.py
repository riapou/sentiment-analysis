import re
import hazm
from hazm import Normalizer


class PersianTextPreprocessor:
    """Persian text preprocessor optimized for sentiment analysis."""

    def __init__(self):
        self.normalizer = Normalizer()

        self.emoji_mapping = {
                    # Positive
             "😍": "ایموجی_مثبت",
             "❤": "ایموجی_مثبت",
             "❤️": "ایموجی_مثبت",
             "♥": "ایموجی_مثبت",
             "💙": "ایموجی_مثبت",
             "💚": "ایموجی_مثبت",
             "💜": "ایموجی_مثبت",
             "💛": "ایموجی_مثبت",
             "💯": "ایموجی_مثبت",
             "🔥": "ایموجی_مثبت",
             "🥰": "ایموجی_مثبت",
             "👌": "ایموجی_مثبت",
             "👍": "ایموجی_مثبت",
             "👏": "ایموجی_مثبت",
             "🙏": "ایموجی_مثبت",
             "✅": "ایموجی_مثبت",
             "✔": "ایموجی_مثبت",
             "✔️": "ایموجی_مثبت",
             "😊": "ایموجی_مثبت",
             "🤩": "ایموجی_مثبت",
             "✨": "ایموجی_مثبت",
             "🌟": "ایموجی_مثبت",
             "😀": "ایموجی_مثبت",
             "😃": "ایموجی_مثبت",
             "😄": "ایموجی_مثبت",
             "😁": "ایموجی_مثبت",
             "🥳": "ایموجی_مثبت",
             "🎉": "ایموجی_مثبت",

             # Negative
             "😢": "ایموجی_منفی",
             "😡": "ایموجی_منفی",
             "👎": "ایموجی_منفی",
             "😤": "ایموجی_منفی",
             "💔": "ایموجی_منفی",
             "🤬": "ایموجی_منفی",
             "😞": "ایموجی_منفی",
             "😩": "ایموجی_منفی",
             "🤮": "ایموجی_منفی",
             "😭": "ایموجی_منفی",
             "❌": "ایموجی_منفی",
             "😣": "ایموجی_منفی",
             "🙁": "ایموجی_منفی",
             "☹": "ایموجی_منفی",
             "☹️": "ایموجی_منفی",
             "😔": "ایموجی_منفی",
             "😖": "ایموجی_منفی",
             "😠": "ایموجی_منفی",
             "😒": "ایموجی_منفی",
             "😴": "ایموجی_خستگی",
             "🥱": "ایموجی_خستگی",

             # Neutral / informational emojis found in review-like comments
             "😐": "ایموجی_خنثی",
             "🫤": "ایموجی_تردید",
             "😕": "ایموجی_تردید",
             "🤔": "ایموجی_فکر",
             "🧐": "ایموجی_فکر",
             "👀": "ایموجی_توجه",
             "🎬": "ایموجی_فیلم",
             "🎥": "ایموجی_فیلم",
             "📺": "ایموجی_سریال",
             "🍿": "ایموجی_تماشا",
             "📝": "ایموجی_نظر",
             "⏳": "ایموجی_زمان",
             "💭": "ایموجی_فکر",
             "📌": "ایموجی_توجه",
             "🙂": "ایموجی_ملایم",

             # Sarcasm / laughter / surprise: do not force a positive or negative label
             "😂": "ایموجی_خنده",
             "🤣": "ایموجی_خنده",
             "😅": "ایموجی_خنده",
             "🙃": "ایموجی_کنایه",
             "😉": "ایموجی_کنایه",
             "😏": "ایموجی_کنایه",
             "💀": "ایموجی_شوک",
             "😱": "ایموجی_ترس",
             "😨": "ایموجی_ترس",
             "🤯": "ایموجی_شگفتی",
             
        }
        

        self.punctuation_pattern = re.compile(r'[.؟!،,:؛\(\)\[\]{}«»\"\'…\-–/+*=@#\$%^&]')
        self.url_pattern = re.compile(r'https?://\S+|www\.\S+')
        self.mention_pattern = re.compile(r'@\w+')
        self.multi_space_pattern = re.compile(r'\s+')
        self.emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"
            "\U0001F300-\U0001F5FF"
            "\U0001F680-\U0001F6FF"
            "\U0001F1E0-\U0001F1FF"
            "\U00002702-\U000027B0"
            "\U000024C2-\U0001F251"
            "]+",
            flags=re.UNICODE,
        )

    def _replace_emojis(self, text):
        for emoji, word in self.emoji_mapping.items():
            text = text.replace(emoji, word)
        return text

    def _remove_other_emojis(self, text):
        return self.emoji_pattern.sub('', text)

    def _remove_punctuation(self, text):
        return self.punctuation_pattern.sub(' ', text)

    def _remove_english_chars(self, text):
        return re.sub(r'[A-Za-z]', '', text)

    def _remove_urls(self, text):
        return self.url_pattern.sub(' ', text)

    def _remove_mentions(self, text):
        return self.mention_pattern.sub(' ', text)

    def _normalize_spaces(self, text):
        return self.multi_space_pattern.sub(' ', text).strip()

    def clean_text(self, text):
        """Clean Persian text for sentiment analysis."""
        if not isinstance(text, str) or not text.strip():
            return ""

        text = self.normalizer.normalize(text)
        text = self._remove_urls(text)
        text = self._remove_mentions(text)
        text = self._remove_english_chars(text)
        text = self._remove_punctuation(text)
        text = self._replace_emojis(text)
        text = self._remove_other_emojis(text)
        text = self._normalize_spaces(text)

        return text
