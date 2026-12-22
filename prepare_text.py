"""Download the two texts used in the experiments and tidy them up.
Usage: python prepare_text.py
"""
import random, re
from pathlib import Path
from urllib.request import urlretrieve
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
SHAKESPEARE = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
WIKITEXT = 'https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet'


def fetch(url, path):
    if not path.exists():
        urlretrieve(url, path)
    return path


shakespeare = fetch(SHAKESPEARE, HERE / 'small_model' / 'shakespeare.txt')
(HERE / 'gpt2' / 'shakespeare.txt').write_bytes(shakespeare.read_bytes())

# 600 random Wikipedia paragraphs longer than 400 characters, always the same ones
table = pq.read_table(fetch(WIKITEXT, HERE / 'wikitext.parquet'))
paragraphs = [t.strip() for t in table['text'].to_pylist()]
long = [t for t in paragraphs if len(t) > 400]
random.seed(0)
text = '\n\n'.join(random.sample(long, 600))

# the dataset puts odd markers and spaces around punctuation, so put it back to normal
text = re.sub(r' @([-,.])@ ', r'\1', text)
text = re.sub(r" +([,.;:!?%)]|'s\b)", r'\1', text)
text = re.sub(r'\( +', '(', text)
text = re.sub(r'" ([^"\n]*?) "', r'"\1"', text)
(HERE / 'gpt2' / 'wikitext.txt').write_text(text, encoding='utf8')
print('texts are ready')
