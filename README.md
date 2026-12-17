<p align="center">
  <a href="https://ymeng3.github.io/assay/"><img src="assets/banner.png" width="100%" alt="ASSAY: testing harness edits where the agent fails"></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.17171"><img src="https://img.shields.io/badge/arXiv-2612.17171-eb6834?style=flat-square" alt="arXiv 2612.17171"></a>
  <a href="https://ymeng3.github.io/assay/"><img src="https://img.shields.io/badge/project-page-5f9be6?style=flat-square" alt="Project page"></a>
  <img src="https://img.shields.io/badge/python-3.8+-0d366b?style=flat-square" alt="Python 3.8+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-8f8b83?style=flat-square" alt="MIT license"></a>
</p>

<p align="center">
  Yang Meng*, Jiachun Li*, Qizheng Zhang, Zhenya Liu, Zhuokai Zhao†, Yuxin Chen†<br>
  <sub>*Equal contribution &nbsp; †Equal advising</sub>
</p>

<p align="center">
  <a href="#how-it-works">How it works</a> &nbsp;·&nbsp;
  <a href="#setup">Setup</a> &nbsp;·&nbsp;
  <a href="#run">Run</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

ASSAY evolves the harness of a frozen LLM agent (its prompts, tools, memory and control logic). It merges repeated runs of a
task into a prefix tree to locate the states where passing and failing runs part, tests each candidate edit by paired on/off
continuations from those states, and admits an edit only after a sequential test on held-out states.

## How it works

<p align="center">
  <img src="assets/method.gif" width="100%" alt="Locate the state where runs part, test an edit from that state with and without it, and admit it on unseen tasks">
</p>

<table>
  <tr>
    <td width="33%" valign="top"><b>1 · Locate</b><br>Run each task several times and merge the runs into a tree. Where passing and failing runs part is where an edit is worth writing.</td>
    <td width="33%" valign="top"><b>2 · Test</b><br>Replay to that state, then run on with and without the edit. Both sides share the same past, so only the edit differs.</td>
    <td width="33%" valign="top"><b>3 · Admit</b><br>Repeat the paired test on unseen tasks, batch by batch, and keep the edit only if the evidence holds.</td>
  </tr>
</table>

## Setup

1. Install [WebShop](https://github.com/princeton-nlp/WebShop) with its small data set (1,000 products), following its README.
   Java and the Lucene index are not needed: a BM25 index over the same documents is used instead, as in our runs.
2. `pip install -r requirements.txt`, in the same environment.
3. Build the search index once:
   ```bash
   export WEBSHOP_DIR=/path/to/WebShop
   python -m webshop.shop
   ```
4. Serve the model behind an OpenAI-compatible API, for example with vLLM and a context length of 32,768 tokens, and point the
   code to it:
   ```bash
   export ASSAY_BASE_URL=http://127.0.0.1:8000/v1
   export ASSAY_MODEL=qwen/qwen3.8-27b
   export ASSAY_API_KEY=...        # if the server asks for one
   ```

## Run

```bash
# check the algorithm, no model needed
python tests/test_core.py

# one round of ASSAY, writes runs/a/H1.json
python -m webshop.run --out runs/a

# score it on the 400 test goals, twice
python -m webshop.run --out runs/a --evaluate runs/a/H1.json

# the harness we report, and the starting harness H0
python -m webshop.run --out runs/a --evaluate webshop/reported_rules.json
python -m webshop.run --out runs/a --evaluate none
```

## Citation

```bibtex
@article{meng2026assay,
  title   = {{ASSAY}: Testing Harness Edits Where the Agent Fails},
  author  = {Meng, Yang and Li, Jiachun and Zhang, Qizheng and Liu, Zhenya and Zhao, Zhuokai and Chen, Yuxin},
  journal = {arXiv preprint arXiv:2612.17171},
  year    = {2026}
}
```
