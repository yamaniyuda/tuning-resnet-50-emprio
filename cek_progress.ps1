# Cek progress download PyTorch CUDA (cu126) via curl ke folder wheels/.
# Jalankan:  powershell -ExecutionPolicy Bypass -File .\cek_progress.ps1
# (baca ukuran file langsung 2x dgn jeda 5 detik -> akurat + kecepatan + ETA)

$total = 2641  # ukuran total wheel torch cu126 dalam MB
$path  = Join-Path $PSScriptRoot "wheels\torch-2.12.0+cu126-cp314-cp314-win_amd64.whl"

# cek apakah curl masih jalan
$dl = @(Get-Process curl -ErrorAction SilentlyContinue).Count

if (Test-Path $path) {
    $a = (Get-Item $path).Length
    Start-Sleep -Seconds 5
    $b = (Get-Item $path).Length
    $mb  = $b / 1MB
    $spd = ($b - $a) / 1MB / 5
    $pct = $mb / $total * 100
    "Download torch CUDA : {0:N0} / {1} MB  ({2:N0}%)" -f $mb, $total, $pct
    "Kecepatan           : {0:N2} MB/s" -f $spd
    if ($spd -gt 0.02) { "ETA                 : ~{0:N0} menit lagi" -f ((($total - $mb) / $spd) / 60) }
    else               { "ETA                 : (lambat/retry - belum bisa dihitung)" }
    "Proses curl         : $(if ($dl -gt 0) {'AKTIF'} else {'tidak ada (selesai / retry-delay)'})"
    if ($mb -ge ($total - 5)) { "STATUS              : >=100% -> siap di-install" }
}
else {
    "File wheel belum ada di: $path"
    "Cek apakah torch CUDA sudah terpasang:"
    python -c "import torch; print('terpasang:', torch.__version__, '| cuda:', torch.cuda.is_available())"
}
