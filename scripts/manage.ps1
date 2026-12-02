param(
    [ValidateSet('Build','Check','Test','Demo','Stop','Logs','Shell','Login')]
    [string]$Action = 'Check'
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$composeArgs = @('compose', '-f', (Join-Path $projectRoot 'compose.yaml'))
function Invoke-PatentDocker {
    & docker @composeArgs @args
    if ($LASTEXITCODE -ne 0) { throw "Patent Docker command failed (exit $LASTEXITCODE)." }
}
switch ($Action) {
    'Build' { Invoke-PatentDocker build patent }
    'Check' {
        Invoke-PatentDocker run --build --rm -T patent --version
        Invoke-PatentDocker run --rm -T --entrypoint /home/uos/.pi/agent/bin/pi patent --version
        Invoke-PatentDocker run --rm -T patent -m unittest discover -s tests -p 'test_*.py' -v
        Invoke-PatentDocker run --rm -T patent -m patent_search.smoke_web --start-server
    }
    'Test' { Invoke-PatentDocker run --build --rm -T patent -m unittest discover -s tests -p 'test_*.py' -v }
    'Demo' {
        Invoke-PatentDocker up -d --build --wait --wait-timeout 120 patent
        Write-Host 'Patent demo: http://127.0.0.1:8765'
    }
    'Stop' { Invoke-PatentDocker down }
    'Logs' { Invoke-PatentDocker logs --tail 60 patent }
    'Shell' { Invoke-PatentDocker run --build --rm --entrypoint /bin/bash patent }
    'Login' {
        Write-Host 'In pi enter /login openai, complete ChatGPT login, then /quit.'
        Invoke-PatentDocker run --build --rm -e PI_OFFLINE=0 --entrypoint /home/uos/.pi/agent/bin/pi patent --no-session --no-context-files --no-tools --no-extensions --no-skills --no-prompt-templates
    }
}
