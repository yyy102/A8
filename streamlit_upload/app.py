import re
import string
from html import escape
from typing import List

import streamlit as st
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline


MODEL_NAME = "Helsinki-NLP/opus-mt-en-zh"

EN_ZH_DICTIONARY = {
    "i": "我",
    "you": "你",
    "he": "他",
    "she": "她",
    "we": "我们",
    "they": "他们",
    "it": "它",
    "am": "是",
    "is": "是",
    "are": "是",
    "was": "是",
    "were": "是",
    "be": "是",
    "have": "有",
    "has": "有",
    "had": "有",
    "do": "做",
    "does": "做",
    "did": "做",
    "not": "不",
    "a": "一个",
    "an": "一个",
    "the": "这",
    "this": "这",
    "that": "那",
    "these": "这些",
    "those": "那些",
    "student": "学生",
    "students": "学生",
    "teacher": "老师",
    "school": "学校",
    "language": "语言",
    "translation": "翻译",
    "machine": "机器",
    "computer": "计算机",
    "model": "模型",
    "learn": "学习",
    "learns": "学习",
    "learning": "学习",
    "study": "学习",
    "read": "阅读",
    "write": "写",
    "speak": "说",
    "like": "喜欢",
    "likes": "喜欢",
    "love": "爱",
    "good": "好",
    "bad": "坏",
    "big": "大",
    "small": "小",
    "new": "新",
    "old": "旧",
    "fast": "快",
    "slow": "慢",
    "today": "今天",
    "tomorrow": "明天",
    "yesterday": "昨天",
    "weather": "天气",
    "rain": "雨",
    "rains": "下雨",
    "sun": "太阳",
    "city": "城市",
    "world": "世界",
    "china": "中国",
    "english": "英语",
    "chinese": "中文",
    "from": "从",
    "to": "到",
    "in": "在",
    "on": "在",
    "with": "和",
    "and": "和",
    "or": "或",
    "but": "但是",
    "because": "因为",
    "people": "人们",
    "cat": "猫",
    "cats": "猫",
    "dog": "狗",
    "dogs": "狗",
    "book": "书",
    "books": "书",
    "data": "数据",
    "quality": "质量",
    "evaluation": "评测",
    "system": "系统",
}


@st.cache_resource(show_spinner=False)
def load_translation_pipeline():
    """Load the Hugging Face translation model once for the Streamlit session."""
    try:
        return {
            "mode": "pipeline",
            "translator": pipeline("translation", model=MODEL_NAME, tokenizer=MODEL_NAME),
        }
    except KeyError as exc:
        # transformers 5.x removed the legacy "translation" pipeline task.
        # Keep the demo usable, while requirements.txt pins transformers<5.
        if "Unknown task translation" not in str(exc):
            raise

        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
        model.eval()
        return {
            "mode": "manual_seq2seq",
            "tokenizer": tokenizer,
            "model": model,
        }


def translate_with_nmt(text: str) -> str:
    engine = load_translation_pipeline()

    if engine["mode"] == "pipeline":
        result = engine["translator"](text, max_length=256)
        return result[0]["translation_text"]

    tokenizer = engine["tokenizer"]
    model = engine["model"]
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    generated = model.generate(**encoded, max_length=256)
    result = [{"translation_text": tokenizer.decode(generated[0], skip_special_tokens=True)}]
    return result[0]["translation_text"]


def rule_based_translate(text: str) -> str:
    """A simple dictionary lookup translator that intentionally ignores deep syntax."""
    translated_words = []

    for raw_word in text.split():
        prefix_match = re.match(r"^\W*", raw_word)
        suffix_match = re.search(r"\W*$", raw_word)
        prefix = prefix_match.group(0) if prefix_match else ""
        suffix = suffix_match.group(0) if suffix_match else ""
        core = raw_word[len(prefix) : len(raw_word) - len(suffix) if suffix else len(raw_word)]
        lookup_key = core.lower()

        if lookup_key in EN_ZH_DICTIONARY:
            translated_words.append(f"{prefix}{EN_ZH_DICTIONARY[lookup_key]}{suffix}")
        else:
            translated_words.append(raw_word)

    return " ".join(translated_words)


def tokenize_for_bleu(text: str) -> List[str]:
    """Tokenize Chinese by character when there are no spaces, otherwise by whitespace."""
    cleaned = text.strip()
    if not cleaned:
        return []

    if re.search(r"\s", cleaned):
        return [token for token in cleaned.split() if token]

    punctuation = set(string.punctuation) | set("，。！？；：“”‘’（）【】《》、")
    return [char for char in cleaned if char.strip() and char not in punctuation]


def calculate_bleu(reference: str, candidate: str) -> float:
    reference_tokens = tokenize_for_bleu(reference)
    candidate_tokens = tokenize_for_bleu(candidate)

    if not reference_tokens or not candidate_tokens:
        return 0.0

    smoothing = SmoothingFunction().method1
    return sentence_bleu([reference_tokens], candidate_tokens, smoothing_function=smoothing)


def bleu_explanation(score: float) -> str:
    if score >= 0.7:
        return "BLEU 较高，候选译文和参考译文在 n-gram 片段上高度重合。"
    if score >= 0.4:
        return "BLEU 中等，候选译文与参考译文有一定片段重合，但仍存在表达差异。"
    if score > 0:
        return "BLEU 较低，候选译文和参考译文共享的连续片段较少。"
    return "BLEU 为 0，通常表示候选译文与参考译文几乎没有可匹配片段，或输入为空。"


def bleu_score_color(score: float) -> str:
    """Map BLEU score from red through yellow to green."""
    bounded = max(0.0, min(1.0, score))

    if bounded <= 0.5:
        ratio = bounded / 0.5
        start = (217, 48, 37)
        end = (249, 171, 0)
    else:
        ratio = (bounded - 0.5) / 0.5
        start = (249, 171, 0)
        end = (24, 128, 56)

    red = round(start[0] + (end[0] - start[0]) * ratio)
    green = round(start[1] + (end[1] - start[1]) * ratio)
    blue = round(start[2] + (end[2] - start[2]) * ratio)
    return f"#{red:02x}{green:02x}{blue:02x}"


st.set_page_config(
    page_title="机器翻译对比与评测系统",
    page_icon="🌐",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --google-blue: #1a73e8;
        --google-red: #ea4335;
        --google-yellow: #fbbc04;
        --google-green: #34a853;
        --ink: #202124;
        --muted: #3c4043;
        --line: #c9d3e5;
        --page: #f6f9ff;
        --surface: #ffffff;
        --soft-surface: #fbfdff;
        --soft-blue: #eef5ff;
        --soft-green: #eef8f1;
        --soft-yellow: #fff8df;
        --soft-red: #fff0ee;
        --button-bg: #dfeaff;
        --button-bg-hover: #d2e3fc;
    }

    .stApp {
        background: linear-gradient(180deg, #f8fbff 0%, var(--page) 52%, #ffffff 100%);
        color: var(--ink);
    }

    .main .block-container {
        padding-top: 2.1rem;
        padding-bottom: 3rem;
        max-width: 1180px;
    }

    h1, h2, h3, p, li, label {
        letter-spacing: 0;
        color: var(--ink);
    }

    div[data-testid="stMarkdownContainer"],
    div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stCaptionContainer"],
    .stTextArea label,
    .stMetric label {
        color: var(--ink);
    }

    .app-header {
        border-bottom: 1px solid var(--line);
        padding-bottom: 1.15rem;
        margin-bottom: 1.2rem;
    }

    .app-title {
        color: var(--ink);
        font-size: 2.35rem;
        font-weight: 720;
        line-height: 1.15;
        margin: 0 0 .55rem 0;
    }

    .google-dots {
        display: flex;
        gap: .42rem;
        margin-bottom: .8rem;
    }

    .google-dots span {
        width: .64rem;
        height: .64rem;
        border-radius: 50%;
        display: inline-block;
    }

    .module-lead {
        color: var(--muted);
        font-size: .98rem;
        line-height: 1.65;
        margin: -.2rem 0 1.1rem 0;
    }

    .nmt-note {
        border-left: 4px solid var(--google-blue);
        background: var(--soft-blue);
        padding: .85rem 1rem;
        color: var(--ink);
        margin: .9rem 0 1rem 0;
    }

    .rule-note {
        border-left: 4px solid var(--google-green);
        background: var(--soft-green);
        padding: .85rem 1rem;
        color: var(--ink);
        margin: .9rem 0 1rem 0;
    }

    .bleu-note {
        border-left: 4px solid var(--google-yellow);
        background: var(--soft-yellow);
        padding: .85rem 1rem;
        color: var(--ink);
        margin: .9rem 0 1rem 0;
    }

    .result-copy {
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 1rem;
        min-height: 94px;
        background: var(--soft-surface);
        color: var(--ink);
        line-height: 1.7;
        font-size: 1.02rem;
        overflow-wrap: anywhere;
    }

    .metric-band {
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 1.1rem 1.2rem;
        background: var(--soft-surface);
        color: var(--ink);
    }

    .bleu-score-panel {
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 1.15rem 1.25rem;
        background: var(--soft-surface);
        min-height: 142px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }

    .bleu-score-label {
        color: var(--ink);
        font-size: .84rem;
        font-weight: 750;
        text-transform: uppercase;
        margin-bottom: .35rem;
    }

    .bleu-score-value {
        font-size: 2.45rem;
        font-weight: 800;
        line-height: 1.05;
        letter-spacing: 0;
    }

    .bleu-score-scale {
        color: var(--muted);
        font-size: .88rem;
        margin-top: .55rem;
    }

    .bleu-explanation-panel {
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 1.15rem 1.25rem;
        background: #ffffff;
        color: var(--ink);
        min-height: 142px;
        line-height: 1.7;
    }

    .bleu-explanation-title {
        color: var(--ink);
        font-size: 1.05rem;
        font-weight: 760;
        margin-bottom: .55rem;
    }

    .tiny-label {
        color: var(--ink);
        font-size: .82rem;
        text-transform: uppercase;
        font-weight: 700;
        margin-bottom: .35rem;
    }

    textarea,
    input,
    div[data-baseweb="textarea"],
    div[data-baseweb="input"] {
        background: #ffffff !important;
        color: var(--ink) !important;
        border-color: var(--line) !important;
    }

    textarea::placeholder,
    input::placeholder {
        color: #4b5563 !important;
        opacity: 1 !important;
    }

    .stButton > button {
        border-radius: 6px;
        border: 1px solid #9fc1ff;
        background: var(--button-bg);
        color: #174ea6;
        font-weight: 650;
    }

    .stButton > button:hover {
        border: 1px solid #7baaf7;
        background: var(--button-bg-hover);
        color: #0b3d91;
    }

    div[data-testid="stTabs"] button {
        font-weight: 650;
        color: var(--ink);
    }

    div[data-testid="stTabs"] [role="tablist"] {
        background: rgba(255, 255, 255, .78);
        border-bottom: 1px solid var(--line);
    }

    div[data-testid="stAlert"] {
        background: #ffffff !important;
        color: var(--ink) !important;
        border-color: var(--line) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="app-header">
        <div class="google-dots">
            <span style="background:#4285f4"></span>
            <span style="background:#ea4335"></span>
            <span style="background:#fbbc04"></span>
            <span style="background:#34a853"></span>
        </div>
        <div class="app-title">机器翻译对比与评测 Web 系统</div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_nmt, tab_rule, tab_bleu = st.tabs(
    ["神经机器翻译", "规则直译 vs 神经翻译", "BLEU 质量评测"]
)

with tab_nmt:
    st.subheader("神经机器翻译 NMT Engine")
    st.markdown(
        '<p class="module-lead">使用 Hugging Face transformers 加载轻量级英译中模型，展示端到端神经机器翻译的基本效果。</p>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="nmt-note">模型首次加载可能需要较长时间；加载完成后会被 Streamlit 缓存，后续翻译会更快。</div>',
        unsafe_allow_html=True,
    )

    nmt_input = st.text_area(
        "输入英文句子",
        value="Machine translation helps people understand different languages.",
        height=125,
        key="nmt_input",
    )

    nmt_left, nmt_right = st.columns([0.28, 0.72], vertical_alignment="bottom")
    with nmt_left:
        nmt_clicked = st.button("生成 NMT 译文", key="nmt_translate_button", use_container_width=True)
    with nmt_right:
        st.caption(f"当前模型：{MODEL_NAME}")

    if nmt_clicked:
        if not nmt_input.strip():
            st.warning("请先输入需要翻译的英文句子。")
        else:
            try:
                with st.spinner("正在加载模型并生成译文，请稍候..."):
                    st.session_state["latest_nmt_translation"] = translate_with_nmt(nmt_input.strip())
                    st.session_state["latest_nmt_source"] = nmt_input.strip()
            except Exception as exc:
                st.error(
                    "NMT 模型加载或翻译失败。请确认网络可访问 Hugging Face，且依赖已正确安装。"
                )
                st.exception(exc)

    if st.session_state.get("latest_nmt_translation"):
        st.markdown('<div class="tiny-label">NMT 输出</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="result-copy">{escape(st.session_state["latest_nmt_translation"])}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.info("点击按钮后，这里会展示神经机器翻译结果。")

with tab_rule:
    st.subheader("规则直译 vs 神经翻译")
    st.markdown(
        '<p class="module-lead">用简单英汉词典逐词替换，模拟早期基于规则的直译方法，并与 NMT 输出并排比较。</p>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="rule-note">规则直译只按空格切分并逐词查表，不理解上下文、固定搭配和语序；这正适合观察传统方法的局限。</div>',
        unsafe_allow_html=True,
    )

    rule_input = st.text_area(
        "输入英文句子用于对比",
        value="It rains cats and dogs today.",
        height=125,
        key="rule_input",
    )

    compare_clicked = st.button("生成对比结果", key="compare_button", use_container_width=False)

    if compare_clicked:
        if not rule_input.strip():
            st.warning("请先输入需要对比的英文句子。")
        else:
            st.session_state["latest_rule_translation"] = rule_based_translate(rule_input.strip())
            try:
                with st.spinner("正在调用 NMT 模型生成对比译文..."):
                    st.session_state["latest_compare_nmt"] = translate_with_nmt(rule_input.strip())
            except Exception as exc:
                st.session_state["latest_compare_nmt"] = ""
                st.error("NMT 对比译文生成失败，请检查模型依赖或网络连接。")
                st.exception(exc)

    rule_col, nmt_col = st.columns(2)
    with rule_col:
        st.markdown("#### 规则直译")
        if st.session_state.get("latest_rule_translation"):
            st.markdown(
                f'<div class="result-copy">{escape(st.session_state["latest_rule_translation"])}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.info("规则译文会保留未收录词，例如习语和专有名词。")

    with nmt_col:
        st.markdown("#### 神经翻译")
        if st.session_state.get("latest_compare_nmt"):
            st.markdown(
                f'<div class="result-copy">{escape(st.session_state["latest_compare_nmt"])}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.info("NMT 译文通常能更好处理上下文和自然语序。")

    with st.expander("查看当前规则词典示例"):
        dictionary_preview = ", ".join(
            f"{english} -> {chinese}" for english, chinese in list(EN_ZH_DICTIONARY.items())[:36]
        )
        st.write(dictionary_preview)

with tab_bleu:
    st.subheader("BLEU 自动质量评测")
    st.markdown(
        '<p class="module-lead">输入参考译文和候选译文，使用 nltk 的 BLEU 实现计算机器翻译质量分数。</p>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="bleu-note">BLEU 基于 n-gram 匹配，适合快速比较候选译文与参考译文的重合度；但它对同义词替换、语序变化和合理改写不一定公平。</div>',
        unsafe_allow_html=True,
    )

    bleu_source = st.text_area(
        "待翻译英文原文",
        value="Machine translation helps people understand different languages.",
        height=95,
        key="bleu_source",
    )
    bleu_reference = st.text_area(
        "标准中文参考译文 Reference",
        value="机器翻译帮助人们理解不同的语言。",
        height=95,
        key="bleu_reference",
    )
    bleu_action_col, bleu_hint_col = st.columns([0.28, 0.72], vertical_alignment="bottom")
    with bleu_action_col:
        auto_candidate_clicked = st.button(
            "用 NMT 生成 Candidate",
            key="auto_candidate_button",
            use_container_width=True,
        )
    with bleu_hint_col:
        st.caption("中文无空格时会按字粒度计算；如果你手动用空格分词，则会按空格切分。")

    if auto_candidate_clicked:
        if not bleu_source.strip():
            st.warning("请先输入英文原文，再生成 Candidate。")
        else:
            try:
                with st.spinner("正在使用 NMT 生成 Candidate..."):
                    st.session_state["bleu_candidate"] = translate_with_nmt(bleu_source.strip())
            except Exception as exc:
                st.error("Candidate 自动生成失败，请检查模型依赖或网络连接。")
                st.exception(exc)

    bleu_candidate = st.text_area(
        "机器生成候选译文 Candidate",
        height=95,
        key="bleu_candidate",
        placeholder="可以手动输入候选译文，也可以点击上方按钮由 NMT 自动生成。",
    )

    bleu_clicked = st.button("计算 BLEU", key="bleu_button", use_container_width=False)

    if bleu_clicked:
        candidate_text = st.session_state.get("bleu_candidate", "").strip()
        if not bleu_reference.strip() or not candidate_text:
            st.warning("请同时提供 Reference 和 Candidate 后再计算 BLEU。")
        else:
            score = calculate_bleu(bleu_reference.strip(), candidate_text)
            st.session_state["latest_bleu_score"] = score

    if "latest_bleu_score" in st.session_state:
        score = st.session_state["latest_bleu_score"]
        score_color = bleu_score_color(score)
        explanation = bleu_explanation(score)
        metric_left, metric_right = st.columns([0.32, 0.68])
        with metric_left:
            st.markdown(
                f"""
                <div class="bleu-score-panel">
                    <div class="bleu-score-label">BLEU Score</div>
                    <div class="bleu-score-value" style="color:{score_color};">{score:.4f}</div>
                    <div class="bleu-score-scale">0 表示几乎无匹配，1 表示高度匹配</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with metric_right:
            st.markdown(
                f"""
                <div class="bleu-explanation-panel">
                    <div class="bleu-explanation-title">分数说明</div>
                    <div>{escape(explanation)}</div>
                    <div style="margin-top:.65rem;">
                        需要注意：BLEU 只比较表面 n-gram 片段。两个译文语义相近但用词不同，
                        或语序合理变化时，BLEU 仍可能偏低。
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info("完成输入后点击“计算 BLEU”，这里会显示分数和解释。")
