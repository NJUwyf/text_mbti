import streamlit as st
import torch
import numpy as np
from transformers import BertTokenizer, BertForSequenceClassification

# ========== 1. 转换函数 ==========
def labels_to_mbti(labels):
    ie = 'I' if labels[0] == 0 else 'E'
    ns = 'N' if labels[1] == 1 else 'S'
    tf = 'T' if labels[2] == 1 else 'F'
    jp = 'J' if labels[3] == 1 else 'P'
    return ie + ns + tf + jp

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))

# ========== 2. 缓存模型加载 ==========
@st.cache_resource
def load_model(model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained(model_path)
    model = BertForSequenceClassification.from_pretrained(model_path, low_cpu_mem_usage=True)
    model.to(device)
    model.eval()
    device_str = device.type.upper()
    st.info(f"🔧 使用设备：{device_str} | 模型精度：float32")
    return tokenizer, model, device

# ========== 3. 预测函数 ==========
def predict_mbti(text, tokenizer, model, device, max_length=512):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length, padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits.cpu().numpy()[0]
    probs = sigmoid(logits)
    pred_labels = (probs >= 0.5).astype(int)
    mbti_type = labels_to_mbti(pred_labels)
    prob_dict = {
        'I': 1 - probs[0], 'E': probs[0],
        'N': probs[1], 'S': 1 - probs[1],
        'T': probs[2], 'F': 1 - probs[2],
        'J': probs[3], 'P': 1 - probs[3]
    }
    return prob_dict, mbti_type

# ========== 4. Streamlit UI ==========
st.set_page_config(page_title="MBTI 人格预测器", page_icon="🧠", layout="centered")

st.title("✨ 文本 → MBTI 人格预测器")
st.markdown("输入一段文本（例如社交媒体帖子、日记、对话片段），输入的文本最好长一些，模型将预测 **16 种 MBTI 类型** 之一。")
st.markdown("作者：**https://github.com/NJUwyf**")

MODEL_PATH = "./mbti_bert_local"   

with st.spinner("🧠 正在加载模型（首次加载约需20秒）..."):
    tokenizer, model, device = load_model(MODEL_PATH)
st.success("✅ 模型已就绪！")

text_input = st.text_area(
    "📝 请输入文本：",
    height=200,
    placeholder="例如：忙了一天，总算有时间坐下来喘口气。生活总是有太多挑战，但每个坚持的瞬间都值得珍惜。大家的努力都不白费的，加油！"
)

if st.button("🔮 预测 MBTI", type="primary"):
    if not text_input.strip():
        st.warning("⚠️ 请输入文本后再预测。")
    else:
        with st.spinner("分析中..."):
            prob_dict, mbti_result = predict_mbti(text_input, tokenizer, model, device)

        st.balloons()
        st.success(f"**预测 MBTI 类型：{mbti_result}**")

        st.subheader("维度倾向分析")
        col1, col2 = st.columns(2)

        ie_prob = prob_dict['E']
        col1.metric("⚡ I ↔ E", f"E {ie_prob:.2%}" if ie_prob >= 0.5 else f"I {1-ie_prob:.2%}")
        col1.progress(float(ie_prob), text="→ 外向 (E) 倾向")   # 转换 float

        ns_prob = prob_dict['N']
        col1.metric("🌍 N ↔ S", f"N {ns_prob:.2%}" if ns_prob >= 0.5 else f"S {1-ns_prob:.2%}")
        col1.progress(float(ns_prob), text="→ 直觉 (N) 倾向")   # 转换 float

        tf_prob = prob_dict['T']
        col2.metric("⚖️ T ↔ F", f"T {tf_prob:.2%}" if tf_prob >= 0.5 else f"F {1-tf_prob:.2%}")
        col2.progress(float(tf_prob), text="→ 思考 (T) 倾向")   # 转换 float

        jp_prob = prob_dict['J']
        col2.metric("📅 J ↔ P", f"J {jp_prob:.2%}" if jp_prob >= 0.5 else f"P {1-jp_prob:.2%}")
        col2.progress(float(jp_prob), text="→ 判断 (J) 倾向")   # 转换 float

        with st.expander("🔍 查看原始sigmoid概率"):
            st.json({
                "E (外向)": f"{prob_dict['E']:.4f}",
                "N (直觉)": f"{prob_dict['N']:.4f}",
                "T (思考)": f"{prob_dict['T']:.4f}",
                "J (判断)": f"{prob_dict['J']:.4f}"
            })

st.markdown("---")
st.caption("模型基于微调 BERT 构建（4个二分类任务），全精度加载。预测结果仅供参考。")