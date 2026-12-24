# 사이트의 「▶ 서버 켜기」 버튼(vbmania-server: 주소)이 부르는 파일. run_server.bat 을 켜기만 한다.
# 주소에 무엇이 붙어 와도($args) 쓰지 않는다: 다른 사이트가 이 주소를 불러도 할 수 있는 일은 서버 켜기뿐
$ErrorActionPreference = 'Stop'
$bat = Join-Path $PSScriptRoot 'run_server.bat'

# 버튼을 빠르게 두 번 눌러도 한 번에 하나씩만 확인하게 한다
$lock = New-Object System.Threading.Mutex($false, 'vbmania-server-start')
try { if (-not $lock.WaitOne(0)) { exit 0 } } catch [System.Threading.AbandonedMutexException] {}

# 이미 켜져 있으면 그대로 둔다
if (Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue) { exit 0 }

# 켜지는 중(설치 중 포함)이면 두 번 켜지 않는다. 오류로 멈춰 선 창은 딸린 프로그램이 없으므로 새로 켠다
$all = Get-CimInstance Win32_Process
foreach ($c in $all | Where-Object { $_.Name -eq 'cmd.exe' -and $_.CommandLine -and $_.CommandLine.Contains($bat) }) {
  if ($all | Where-Object { $_.ParentProcessId -eq $c.ProcessId -and $_.Name -ne 'conhost.exe' }) { exit 0 }
}

# 평소에는 작업 표시줄에 최소화, 처음 설치할 때는 진행 상황이 보이게 창을 띄운다
$style = if (Test-Path (Join-Path $PSScriptRoot '.venv\Scripts\python.exe')) { 'Minimized' } else { 'Normal' }
Start-Process -FilePath $bat -WorkingDirectory $PSScriptRoot -WindowStyle $style
Start-Sleep -Seconds 3        # 딸린 프로그램이 떠서 위 확인에 잡힐 때까지
