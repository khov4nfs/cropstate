# Colab: dán vào 1 cell, chạy SAU các cell: cấu hình (REPO_URL...), mount Drive, clone repo, cài deps.
# Máy cá nhân: chạy ./scripts/demo.sh
import html, json, sys
sys.path[:0] = ["src", "scripts"]

import gradio as gr
import torch

from predict_image import build_transform, load_model
from cropstate.confidence import combined_confidence
from cropstate.constants import STAGE_BBCH_RANGES, STAGE_DISPLAY_NAMES, STAGE_NAMES
from cropstate.knowledge import load_knowledge_chunks
from cropstate.retrieval import VI_TOPIC_LABELS, HybridRetriever, build_topic_query, retrieve_and_rerank

# Chạy trên máy thì dùng đường dẫn trong repo; trên Colab giữ biến của cell cấu hình.
globals().setdefault("RESULTS_ROOT", "CROPSTATE_RESULTS")
globals().setdefault("OUTPUT_DIR", f"{RESULTS_ROOT}/vision_final")
globals().setdefault("KB_NONRESTRICTED_CORPUS", "CROPSTATE_KNOWLEDGE_BASE/chunks/rice_knowledge_irri_en_nonrestricted.jsonl")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, size = load_model(f"{OUTPUT_DIR}/best_checkpoint.pt", device)
with open(f"{RESULTS_ROOT}/novelty/calibration.json") as f:
    temperature = json.load(f)["resnet18"]["temperature"]
retriever = HybridRetriever(load_knowledge_chunks(KB_NONRESTRICTED_CORPUS, mode="research"))


STAGE_VI = dict(zip(STAGE_NAMES, ["Cây con", "Đẻ nhánh", "Vươn lóng, làm đòng", "Trổ bông", "Vào chắc", "Chín"]))
TOPICS = [(v[0].upper() + v[1:], k) for k, v in VI_TOPIC_LABELS.items()]

CSS = """
.gradio-container {max-width: 1120px !important; margin: auto !important}
#hero {padding: 24px 28px; border-radius: 16px; background: linear-gradient(120deg, #14532d, #3f7d20)}
#hero h1, #hero p {color: #fff !important; margin: 0}
#hero p {opacity: .85; margin-top: 6px}
.result h2 {margin: 0; font-size: 1.9rem}
.muted {color: var(--body-text-color-subdued); margin: 4px 0 14px}
.stages {display: grid; grid-template-columns: repeat(6, 1fr); gap: 6px}
.stage {display: flex; flex-direction: column; justify-content: flex-start; text-align: center; font-size: .78rem}
.track {flex: none; height: 110px; display: flex; align-items: flex-end; border-radius: 8px; background: var(--block-background-fill);
        border: 1px solid var(--border-color-primary); overflow: hidden}
.fill {width: 100%; background: #84a98c}
.stage.top .fill {background: #e0a100}
.stage.top {font-weight: 700}
.stage span {min-height: 3.9em; margin-top: 4px; line-height: 1.3}
.card {border: 1px solid var(--border-color-primary); border-left: 4px solid #3f7d20; border-radius: 10px;
       padding: 12px 16px; margin-bottom: 10px; background: var(--block-background-fill)}
.card summary {cursor: pointer; font-weight: 600}
.card p {margin: 8px 0; line-height: 1.6}
.empty {padding: 48px 16px; text-align: center; color: var(--body-text-color-subdued);
        border: 1px dashed var(--border-color-primary); border-radius: 12px}
"""

EMPTY = (
    '<div class="empty"><b>Thông tin phân tích sẽ xuất hiện tại đây</b><br>'
    "Tải ảnh ruộng lúa, chọn chủ đề rồi bấm <b>Phân tích</b> để xem giai đoạn sinh trưởng, "
    "độ tin cậy và gợi ý chăm sóc phù hợp.</div>"
)


def stage_html(belief, confidence):
    first, second = belief.argsort()[::-1][:2]
    bars = "".join(
        f'<div class="stage{" top" if i == first else ""}"><div class="track">'
        f'<div class="fill" style="height:{p * 100:.1f}%"></div></div>'
        f"<b>{p:.0%}</b><span>{STAGE_VI[s]}</span></div>"
        for i, (s, p) in enumerate(zip(STAGE_NAMES, belief))
    )
    return (
        f'<div class="result"><h2>{STAGE_VI[STAGE_NAMES[first]]}</h2>'
        f'<div class="muted">{STAGE_DISPLAY_NAMES[STAGE_NAMES[first]]} (BBCH {STAGE_BBCH_RANGES[STAGE_NAMES[first]]}) · độ tin cậy {confidence:.2f} (thang 0–1)'
        f" · khả năng thứ hai: {STAGE_VI[STAGE_NAMES[second]]} {belief[second]:.0%}</div>"
        f'<div class="stages">{bars}</div></div>'
    )


def evidence_html(results):
    cards = "".join(
        f'<details class="card"{" open" if r["rank"] == 1 else ""}>'
        f'<summary>{r["rank"]}. {html.escape(r["source_title"])}</summary>'
        f'<p>{html.escape(r["text"])}</p>'
        f'<a href="{html.escape(r["source_url"])}" target="_blank" rel="noopener">Nguồn: IRRI Rice Knowledge Bank</a></details>'
        for r in results
    )
    return "<h3>Gợi ý chăm sóc</h3>" + cards


def demo_fn(image, topic):
    if image is None:
        raise gr.Error("Hãy tải lên một ảnh ruộng lúa.")
    x = build_transform(size)(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        belief = torch.softmax(model(x) / temperature, dim=1)[0].cpu().numpy()
    confidence = combined_confidence(belief)
    stage = STAGE_NAMES[belief.argmax()]
    results = retrieve_and_rerank(
        retriever, build_topic_query(topic, stage), topic, belief, confidence, top_k=3
    )
    return stage_html(belief, confidence), evidence_html(results)


with gr.Blocks(title="CropState") as app:
    gr.HTML('<div id="hero"><h1>CropState</h1><p>Nhận diện giai đoạn sinh trưởng của lúa từ ảnh '
            "và truy xuất tài liệu canh tác phù hợp</p></div>")
    with gr.Row():
        with gr.Column(scale=2):
            image = gr.Image(type="pil", label="Ảnh ruộng lúa", height=340)
            topic = gr.Dropdown(TOPICS, value="water_management", label="Chủ đề cần tra cứu")
            button = gr.Button("Phân tích", variant="primary", size="lg")
        with gr.Column(scale=3):
            stages = gr.HTML(EMPTY)
            evidence = gr.HTML()
    button.click(demo_fn, [image, topic], [stages, evidence])
    image.clear(lambda: (EMPTY, ""), None, [stages, evidence])

app.launch(
    share="google.colab" in sys.modules,
    debug=True,
    theme=gr.themes.Soft(primary_hue="green", neutral_hue="stone"),
    css=CSS,
    footer_links=[],
)
