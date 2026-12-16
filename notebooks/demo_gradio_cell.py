# Colab: dán vào 1 cell, chạy SAU các cell: cấu hình (REPO_URL...), mount Drive, clone repo, cài deps.
# Máy cá nhân: chạy ./scripts/demo.sh
import json, sys
sys.path[:0] = ["src", "scripts"]

import gradio as gr
import torch

from predict_image import build_transform, load_model
from cropstate.confidence import combined_confidence
from cropstate.constants import STAGE_DISPLAY_NAMES, STAGE_NAMES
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
    probs = {STAGE_DISPLAY_NAMES[s]: float(p) for s, p in zip(STAGE_NAMES, belief)}
    text = f"**Độ tin cậy:** {confidence:.2f}\n\n" + "\n\n".join(
        f"### {r['rank']}. [{r['source_title']}]({r['source_url']})\n{r['text']}" for r in results
    )
    return probs, text + "\n\n*Bản demo nghiên cứu, chưa được chuyên gia duyệt để khuyến cáo canh tác.*"


gr.Interface(
    demo_fn,
    [gr.Image(type="pil", label="Ảnh ruộng lúa"),
     gr.Dropdown([(v, k) for k, v in VI_TOPIC_LABELS.items()], value="water_management", label="Chủ đề")],
    [gr.Label(label="Giai đoạn sinh trưởng"), gr.Markdown(label="Bằng chứng IRRI")],
    title="CropState: nhận diện giai đoạn lúa và truy xuất tri thức",
    flagging_mode="never",  # link công khai: không cho người lạ ghi file xuống máy
).launch(share="google.colab" in sys.modules, debug=True)
