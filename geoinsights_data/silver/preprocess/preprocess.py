import re
from urllib.parse import urlparse

import pandas as pd

# URL shorteners never point at article content from the GDELT URL itself,
# so their preprocessed URLs carry no usable tokens.
_URL_SHORTENER_DOMAINS = frozenset({
    'bit.ly', 'tinyurl.com', 'goo.gl', 'ow.ly', 'is.gd', 'buff.ly', 't.co',
    'rebrand.ly', 'cutt.ly', 'shorturl.at', 't.ly', 'rb.gy', 'bit.do',
})


def _is_safe_url(url):

    if not isinstance(url, str):
        return False
    parts = urlparse(url)
    if parts.scheme not in ('http', 'https') or not parts.hostname:
        return False
    return parts.hostname not in _URL_SHORTENER_DOMAINS


def _url_tokens(url):

    segments = url.split('/')
    segment = max(segments, key=len)
    if segments.index(segment) == 0:
        # The scheme is the longest segment: the URL carries no content to tokenize.
        return ''
    return ' '.join(re.split(r'[!"#$%&\'()*+,-./:;<=>?@\[\\\]^_`{|}~]', segment))


# GDELT GKG v2 coverage starts on 2015-02-18; anything earlier is corrupt data.
_MIN_DATE = pd.Timestamp('2015-02-18')


def preprocess_gdelt(data, min_date=None, max_date=None):

    if min_date is None:
        min_date = _MIN_DATE
    if max_date is None:
        max_date = pd.Timestamp.now()

    data['date'] = pd.to_datetime(data['date'].astype(str).str[:4] + '-' + data['date'].astype(str).str[4:6] + '-' + data['date'].astype(str).str[6:8], format='%Y-%m-%d', errors='coerce')
    data['preprocessed_url'] = data['url'].apply(_url_tokens)

    # Drop URLs that are not plain http(s) links or point at a shortener domain.
    data = data[data['url'].map(_is_safe_url)]
    # Spam and bare IDs tokenize to nothing containing a letter.
    data = data[data['preprocessed_url'].str.contains(r'[a-z]', regex=True, na=False)]
    # Corrupt dates: unparseable, outside GDELT v2 coverage, or outside the accepted window.
    data = data[data['date'].notna()]
    data = data[data['date'] >= min_date]
    data = data[data['date'] <= max_date]
    data = data.drop_duplicates(subset=['url']).reset_index(drop=True)

    return data