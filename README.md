# Do Attention Heads Collapse?

This is the code for a paper written for IF2123 Linear Algebra and Geometry at Institut Teknologi Bandung.

A language model decides which earlier words to look at, and it stores that choice in a table of numbers called an attention matrix. The question here is a linear algebra one: are those tables simple (close to low rank) or rich? We use the Singular Value Decomposition (SVD) to find out, first on a tiny model trained from scratch and then on GPT-2.

## What is in here

| File | What it does |
|---|---|
| `prepare_text.py` | Downloads the two texts and tidies them up |
| `small_model/model.py` | The tiny model |
| `small_model/train.py` | Trains it |
| `small_model/analyze.py` | Measures its attention, then simplifies it |
| `small_model/extra.py` | Removes attention completely and checks which characters each head likes |
| `gpt2/gpt2_attention.py` | Measures all 144 attention heads of GPT-2 |
| `gpt2/gpt2_intervensi.py` | Simplifies GPT-2 attention and measures the damage |
| `gpt2/gpt2_contoh.py` | Saves a few example matrices |
| `make_figures.py` | Draws the figures in the paper |

The saved results are included, so you can draw the figures without running the experiments again.

## How to run it

Install the packages first. A normal laptop CPU is enough.

    pip install -r requirements.txt
    python prepare_text.py

To only redraw the figures (the fonts look best if Times New Roman is installed):

    python make_figures.py

To train and study the small model (training takes about five minutes):

    cd small_model
    python train.py 1600 run1.pkl
    python analyze.py spec
    python analyze.py interv
    python extra.py
    cd ..

To study GPT-2 (it is downloaded from Hugging Face on the first run):

    cd gpt2
    python gpt2_attention.py wikitext.txt gpt2_results_wiki.json
    python gpt2_attention.py shakespeare.txt gpt2_results.json
    python gpt2_intervensi.py wikitext.txt gpt2_intervensi.json
    python gpt2_contoh.py
    cd ..

## Keep in mind

The small model was trained only once, and GPT-2 was tested on English text only. Other machines or package versions may give slightly different numbers.

## Data

Tiny Shakespeare from [karpathy/char-rnn](https://github.com/karpathy/char-rnn), WikiText-2 from [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext), and [GPT-2](https://huggingface.co/gpt2) from Hugging Face.
