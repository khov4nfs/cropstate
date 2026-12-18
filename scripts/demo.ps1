# Bản Windows của demo.sh: cài Python/.venv/dependency/cloudflared nếu thiếu, chạy demo, mở link công khai.
#   powershell -ExecutionPolicy Bypass -File scripts\demo.ps1          # có link https://*.trycloudflare.com
#   powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 -Local   # chỉ http://127.0.0.1:7860
# Đổi cổng: thêm -Port 7861
param([switch]$Local, [int]$Port = 7860)

$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$Url = "http://127.0.0.1:$Port"
$Tools = Join-Path (Get-Location) '.tools'
$env:Path = "$Tools;$env:Path"
$env:PYTHONUTF8 = '1'

function Die($msg) { Write-Host "LỖI: $msg" -ForegroundColor Red; exit 1 }
function Test-Port {
    $c = New-Object Net.Sockets.TcpClient
    try { $c.Connect('127.0.0.1', $Port); $true } catch { $false } finally { $c.Close() }
}

# Dữ liệu không nằm trên GitHub: kiểm tra trước khi tải hàng trăm MB.
$missing = @(
    'CROPSTATE_RESULTS\vision_final\best_checkpoint.pt',
    'CROPSTATE_RESULTS\novelty\calibration.json',
    'CROPSTATE_KNOWLEDGE_BASE\chunks\rice_knowledge_irri_en_nonrestricted.jsonl'
) | Where-Object { -not (Test-Path $_) }
if ($missing) {
    $missing | ForEach-Object { Write-Host "Thiếu file: $_" }
    Die 'chép các file trên từ Google Drive (MyDrive\...) vào đúng đường dẫn rồi chạy lại.'
}
if (Test-Port) { Die "cổng $Port đang được dùng. Thử thêm: -Port 7861" }

# uv tự tải Python 3.11 nếu máy chưa có; không cần quyền admin.
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $env:UV_INSTALL_DIR = $Tools
    $env:UV_NO_MODIFY_PATH = '1'
    Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
}
$Python = '.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) {
    # .venv tạo trên Linux/WSL không dùng được trên Windows.
    if (Test-Path .venv) { Die 'thư mục .venv không phải của Windows. Xóa hoặc đổi tên nó rồi chạy lại.' }
    uv venv --python 3.11 .venv
    if ($LASTEXITCODE) { Die 'không tạo được .venv.' }
}
$Torch = if ($env:TORCH_BACKEND) { $env:TORCH_BACKEND } else { 'cpu' }
uv pip install --python $Python --torch-backend=$Torch -r requirements.txt 'gradio>=6,<7'
if ($LASTEXITCODE) { Die 'cài dependency thất bại.' }

# uv có thể giữ wheel đã cài dù Python không nạp được DLL của wheel đó.
& $Python -c 'import torch, torchvision'
if ($LASTEXITCODE) {
    Write-Host 'Không nạp được PyTorch. Đang cài lại torch và torchvision...'
    uv pip install --python $Python --torch-backend=$Torch --reinstall-package torch --reinstall-package torchvision -r requirements.txt 'gradio>=6,<7'
    if ($LASTEXITCODE) { Die 'cài lại torch và torchvision thất bại.' }

    & $Python -c 'import torch, torchvision'
    if ($LASTEXITCODE) {
        Die 'vẫn không nạp được PyTorch. Nếu traceback báo lỗi DLL, hãy cài hoặc Repair Microsoft Visual C++ v14 Redistributable x64 (https://aka.ms/vc14/vc_redist.x64.exe), rồi chạy lại. Python cần là bản 64-bit.'
    }
}

if (-not $Local -and -not (Get-Command cloudflared -ErrorAction SilentlyContinue)) {
    New-Item -ItemType Directory -Force $Tools | Out-Null
    # Windows ARM64 chạy bản amd64 qua giả lập.
    curl.exe -fL --progress-bar -o "$Tools\cloudflared.part" https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe
    if ($LASTEXITCODE) { Die 'không tải được cloudflared.' }
    Move-Item -Force "$Tools\cloudflared.part" "$Tools\cloudflared.exe"
}

$env:GRADIO_SERVER_NAME = '127.0.0.1'
$env:GRADIO_SERVER_PORT = "$Port"
$App = Start-Process (Resolve-Path $Python) -ArgumentList '-u', 'notebooks\demo_gradio_cell.py' -WorkingDirectory (Get-Location) -NoNewWindow -PassThru
try {
    Write-Host 'Đang khởi động (lần đầu phải tải model ~470 MB)...'
    while (-not (Test-Port)) {
        if ($App.HasExited) { Die 'demo dừng khi khởi động, xem lỗi phía trên.' }
        Start-Sleep 2
    }
    if ($Local) {
        Write-Host "Demo: $Url (Ctrl+C để tắt)"
        $App.WaitForExit()
    } else {
        Write-Host 'Link công khai là dòng https://....trycloudflare.com bên dưới. Ai có link đều dùng được. Ctrl+C để tắt.'
        cloudflared tunnel --no-autoupdate --url $Url
    }
} finally {
    # .venv trên Windows khởi chạy python con, nên tắt cả cây tiến trình.
    if (-not $App.HasExited) { taskkill /T /F /PID $App.Id | Out-Null }
}
