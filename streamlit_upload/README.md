# 机器翻译对比与评测 Web 系统

这是一个可部署到 Streamlit 平台的机器翻译教学演示应用，包含：

- 神经机器翻译 NMT：基于 Hugging Face `Helsinki-NLP/opus-mt-en-zh`
- 规则直译：基于预定义英汉词典逐词查表
- BLEU 质量评测：基于 `nltk.translate.bleu_score`

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Community Cloud 部署

上传或推送本文件夹内容，并在 Streamlit 平台选择：

- Main file path: `app.py`
- Python dependencies: `requirements.txt`

首次运行 NMT 模块时需要下载 Hugging Face 模型，请确保部署环境可以访问 Hugging Face。
