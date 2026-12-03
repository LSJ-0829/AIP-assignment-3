# 로봇 USB 직렬(CH343, 1a86:55d3)을 WSL에 다시 붙입니다. Windows PowerShell에서 실행:
#     powershell -ExecutionPolicy Bypass -File scripts\attach_robot.ps1
# usbipd 목록에는 'Attached'로 남아 있는데 WSL에 /dev/ttyACM0 가 없을 때(WSL 재시작·USB 재연결 뒤) 씁니다.
# 그다음 WSL에서: sudo chmod 666 /dev/ttyACM0   (또는 한 번만 sudo usermod -aG dialout $USER 후 wsl --shutdown)

$hw = "1a86:55d3"
usbipd detach --hardware-id $hw 2>$null
Start-Sleep -Seconds 1
for ($i = 0; $i -lt 3; $i++) {
    usbipd attach --wsl --hardware-id $hw
    if ($LASTEXITCODE -eq 0) { break }
    Start-Sleep -Seconds 2
}
Start-Sleep -Seconds 2
wsl.exe -e ls -l /dev/ttyACM0
