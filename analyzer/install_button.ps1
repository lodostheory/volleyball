# 사이트의 「▶ 서버 켜기」 버튼이 이 폴더의 run_server.bat 을 켤 수 있게 vbmania-server: 주소를 윈도에 등록한다
# 지금 사용자(HKCU)에게만 등록하므로 관리자 권한은 필요 없다. 폴더를 옮겼으면 다시 실행. /remove 로 지움, /show 로 등록할 내용만 보기
$ErrorActionPreference = 'Stop'
$key = 'HKCU:\Software\Classes\vbmania-server'
$ps = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
$cmd = '"{0}" -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "{1}"' -f $ps, (Join-Path $PSScriptRoot 'start_server.ps1')

if ($args[0] -eq '/show') { "$key\shell\open\command"; $cmd; exit 0 }
if ($args[0] -eq '/remove') {
  if (Test-Path $key) { Remove-Item -Path $key -Recurse }
  '서버 켜기 버튼 등록을 지웠습니다.'
  exit 0
}
New-Item -Path "$key\shell\open\command" -Force | Out-Null
Set-Item -Path $key -Value 'URL:배구 영상 인식 서버 켜기'
Set-ItemProperty -Path $key -Name 'URL Protocol' -Value ''
Set-Item -Path "$key\shell\open\command" -Value $cmd
''
' 등록했습니다. 이제 사이트의 「AI 영상 인식」에서 「서버 켜기」를 누르면 서버가 켜집니다.'
' 브라우저가 열어도 되는지 물으면 「항상 허용」에 체크하고 여세요.'
''
