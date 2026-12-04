# 독 감시(Windows PowerShell, 창 열어 두기, Ctrl+C로 끝). 2026-12-03: USB 독이 자주 리셋돼 로봇이 WSL에서 빠지고
# 손목 카메라 서버가 멈춤(프레임이 안 바뀜) → 3초마다 확인해서
#   1) 로봇 보드(CH343 1a86:55d3, 팔로워·리더)가 Attached가 아니면 지금 busid로 usbipd attach
#   2) 카메라 서버(삼각대 8765, 손목 8766)가 응답이 없거나 프레임이 0.3초 넘게 묵으면(정상 0.02초, 멈춘 서버 0.5~0.9초) 그 서버만 다시 띄움
# 처음 한 번은 관리자 PowerShell에서 usbipd bind --busid <로봇 busid> 가 되어 있어야 함(Shared/Attached).
# 사용: powershell -ExecutionPolicy Bypass -File \\wsl.localhost\Ubuntu\home\<사용자>\AIP-assignment-3\scripts\dock_watch.ps1
param(
    [string]$HostIp = "172.17.224.1",  # WSL에서 본 Windows 주소(WSL에서 ip route의 default via)
    [int]$TripodIndex = 1,
    [int]$WristIndex = 2,
    [string]$TripodExtra = "--exposure -5"
)
$server = Join-Path $PSScriptRoot "windows_camera_server.py"
$cams = @(
    @{ Name = "삼각대"; Port = 8765; Args = "--index $TripodIndex --port 8765 --host $HostIp $TripodExtra"; Bad = 0 },
    @{ Name = "손목";   Port = 8766; Args = "--index $WristIndex --port 8766 --host $HostIp"; Bad = 0 }
)

function Restart-Cam($c) {
    Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
        Where-Object { $_.CommandLine -like "*windows_camera_server.py*--port $($c.Port)*" } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Start-Sleep 1
    Start-Process python -ArgumentList "`"$server`" $($c.Args)" -WindowStyle Minimized
    Write-Host "$(Get-Date -Format HH:mm:ss) $($c.Name) 카메라 서버 다시 띄움"
}

Write-Host "독 감시 시작(3초마다 로봇 연결·카메라 서버 확인)"
while ($true) {
    # 로봇 보드(CH343 1a86:55d3)는 팔로워·리더 둘일 수 있음: Attached 아닌 것을 모두 붙임
    $lines = @(usbipd list | Select-String "1a86:55d3")
    if ($lines.Count -eq 0) {
        Write-Host "$(Get-Date -Format HH:mm:ss) 로봇 USB가 안 보임(독 연결 확인)"
    }
    foreach ($line in $lines) {
        $t = $line.ToString().Trim()
        if ($t -notmatch "^\d+-\d+") { continue }  # Persisted 목록 줄은 건너뜀
        if ($t -notmatch "Attached") {
            $busid = ($t -split "\s+")[0]
            Write-Host "$(Get-Date -Format HH:mm:ss) 로봇 보드 $busid 가 WSL에서 빠짐 → usbipd attach"
            usbipd attach --wsl --busid $busid | Out-Null
        }
    }
    foreach ($c in $cams) {
        $age = $null
        try {
            $r = Invoke-RestMethod -Uri "http://$($HostIp):$($c.Port)/info" -TimeoutSec 3
            $age = [double]$r.frame_age_s
            # 독 리셋 뒤 손목 카메라가 1280x720으로 열린 적 있음(2026-12-04): 보정이 모두 640x480 기준이라 다시 띄움
            if ([int]$r.width -ne 640 -or [int]$r.height -ne 480) {
                Write-Host "$(Get-Date -Format HH:mm:ss) $($c.Name) 카메라가 $($r.width)x$($r.height)로 열림 → 다시 띄움"
                $age = $null
            }
        } catch { }
        if ($null -eq $age -or $age -gt 0.3) { $c.Bad++ } else { $c.Bad = 0 }
        if ($c.Bad -ge 2) { Restart-Cam $c; $c.Bad = -3 }  # 다시 띄운 뒤 잠깐(9초)은 지켜봄
    }
    Start-Sleep 3
}
