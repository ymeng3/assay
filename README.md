# ASSAY: Testing Harness Edits Where the Agent Fails

This repository will host the code for the paper

> **ASSAY: Testing Harness Edits Where the Agent Fails**  
> Yang Meng\*, Jiachun Li\*, Qizheng Zhang, Zhenya Liu, Zhuokai Zhao†, Yuxin Chen†  
> \*Equal contribution, †Equal advising  
> Paper: [arXiv:2612.17171](https://arxiv.org/abs/2612.17171)  
> Project page: [ymeng3.github.io/assay](https://ymeng3.github.io/assay/)

ASSAY evolves the harness of a frozen LLM agent (its prompts, tools, memory and control logic). It merges repeated
runs of a task into a prefix tree to locate the states where passing and failing runs part, tests each candidate
edit by paired on/off continuations from those states, and admits an edit only after a sequential test on held-out
states.

**The code is being prepared and will be released here.** Watch or star the repository to be notified.

## Citation

```bibtex
@article{meng2026assay,
  title   = {{ASSAY}: Testing Harness Edits Where the Agent Fails},
  author  = {Meng, Yang and Li, Jiachun and Zhang, Qizheng and Liu, Zhenya and Zhao, Zhuokai and Chen, Yuxin},
  journal = {arXiv preprint arXiv:2612.17171},
  year    = {2026}
}
```
