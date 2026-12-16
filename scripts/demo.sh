#!/usr/bin/env bash
# Một lệnh: cài Python/.venv/dependency/cloudflared nếu thiếu, chạy demo và mở link công khai.
#   ./scripts/demo.sh           # có link https://*.trycloudflare.com
#   ./scripts/demo.sh --local   # chỉ http://127.0.0.1:7860
# Đổi cổng: PORT=7861 ./scripts/demo.sh    (chỉ hỗ trợ Linux x86_64/arm64)
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${PORT:-7860}"
URL="http://127.0.0.1:$PORT"
TOOLS="$PWD/.tools"
PATH="$TOOLS:$PATH"

die() { echo "LỖI: $*" >&2; exit 1; }
command -v curl >/dev/null || die "cần cài curl trước."
[ "$(uname -s)" = Linux ] || die "script chỉ hỗ trợ Linux."
case "$(uname -m)" in
  x86_64) ARCH=amd64 ;;
  aarch64|arm64) ARCH=arm64 ;;
  *) die "kiến trúc $(uname -m) chưa hỗ trợ." ;;
esac

# Dữ liệu không nằm trên GitHub: kiểm tra trước khi tải hàng trăm MB.
missing=0
for f in CROPSTATE_RESULTS/vision_final/best_checkpoint.pt \
         CROPSTATE_RESULTS/novelty/calibration.json \
         CROPSTATE_KNOWLEDGE_BASE/chunks/rice_knowledge_irri_en_nonrestricted.jsonl; do
  [ -f "$f" ] || { echo "Thiếu file: $f" >&2; missing=1; }
done
[ "$missing" = 0 ] || die "chép các file trên từ Google Drive (MyDrive/...) vào đúng đường dẫn rồi chạy lại."
! curl -s -o /dev/null "$URL" || die "cổng $PORT đang được dùng. Thử: PORT=7861 $0"

# uv tự tải Python 3.11 nếu máy chưa có; không cần sudo.
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$TOOLS" UV_NO_MODIFY_PATH=1 sh
fi
[ -x .venv/bin/python ] || uv venv --python 3.11 .venv
# Demo từng ảnh chạy CPU là đủ; bản torch CUDA nặng vài GB. Muốn GPU: TORCH_BACKEND=auto
uv pip install --python .venv/bin/python --torch-backend="${TORCH_BACKEND:-cpu}" -r requirements.txt 'gradio>=6,<7'

if [ "${1:-}" != --local ] && ! command -v cloudflared >/dev/null; then
  mkdir -p "$TOOLS"
  curl -fL --progress-bar -o "$TOOLS/cloudflared.part" \
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-$ARCH"
  chmod +x "$TOOLS/cloudflared.part"
  mv "$TOOLS/cloudflared.part" "$TOOLS/cloudflared"
fi

GRADIO_SERVER_NAME=127.0.0.1 GRADIO_SERVER_PORT="$PORT" .venv/bin/python -u notebooks/demo_gradio_cell.py &
APP=$!
trap 'kill "$APP" 2>/dev/null || true' EXIT
echo "Đang khởi động (lần đầu phải tải model ~470 MB)..."
until curl -s -o /dev/null "$URL"; do
  kill -0 "$APP" 2>/dev/null || die "demo dừng khi khởi động, xem lỗi phía trên."
  sleep 2
done

if [ "${1:-}" = --local ]; then
  echo "Demo: $URL (Ctrl+C để tắt)"
  wait "$APP"
else
  echo "Link công khai là dòng https://....trycloudflare.com bên dưới. Ai có link đều dùng được. Ctrl+C để tắt."
  cloudflared tunnel --no-autoupdate --url "$URL"
fi
