# AI-text calibration data
`samples.jsonl` is a sampled subset of **HC3 (Human ChatGPT Comparison Corpus)**, Guo et al. 2023, https://huggingface.co/datasets/Hello-SimpleAI/HC3,
licensed CC BY-SA 4.0. Subsets used: `wiki_csai` and `finance`. Human answers come from Wikipedia-style text and public Q&A forums; AI answers are
ChatGPT (GPT-3.5, December 2022) outputs. Each sample is cut to its first 180 words.
Limitation: these are 2022-era ChatGPT answers; text from newer models, or edited by a person, can look different.
