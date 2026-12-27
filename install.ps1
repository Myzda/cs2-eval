# Installs cs2-eval on Windows, puts a shortcut on the desktop and starts it. Run it again to update.
# It brings its own Python and keeps everything in one folder: %LOCALAPPDATA%\cs2-eval
# Plain ASCII and old syntax on purpose: this has to work in the PowerShell 5.1 that Windows comes with.

function Install-Cs2Eval([string]$Folder) {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'  # the progress bar makes downloads many times slower
    $base = $env:LOCALAPPDATA
    if (-not $base) { $base = Join-Path $HOME '.local/share' }
    $app = Join-Path $base 'cs2-eval'
    $uv = Join-Path $app 'uv.exe'
    $venv = Join-Path $app 'venv'

    # Next to the project files: install those. Pasted into a terminal: download them.
    $source = 'https://github.com/Myzda/cs2-eval/archive/refs/heads/main.zip'
    if ($Folder -and (Test-Path (Join-Path $Folder 'pyproject.toml'))) { $source = $Folder }
    else {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        try { Invoke-WebRequest -UseBasicParsing -Method Head $source | Out-Null }
        catch { throw 'Could not download cs2-eval. Check your internet connection. If the project is private, download the ZIP from its GitHub page while you are signed in, unpack it and double-click "Install on Windows".' }
    }

    $wheel = 'https://files.pythonhosted.org/packages/bf/58/06a44d31faa6c149eb8ff52b5f8788a1a7ab49a99600d648c49c96d0f53d/uv-0.14.0-py3-none-win_amd64.whl'
    $sha = 'bf2aa77b0798ddc74520593c4a89f37deca603761eec08a792587a934f42ecb3'
    New-Item -ItemType Directory -Force $app | Out-Null
    $mark = Join-Path $app 'uv.sha256'
    if (-not ((Test-Path $uv) -and (Test-Path $mark) -and ((Get-Content $mark) -eq $sha))) {
        Write-Host '1/3  Downloading the installer (15 MB)...'
        $zip = Join-Path $app 'uv.zip'
        $tmp = Join-Path $app 'uv-unpacked'
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -UseBasicParsing $wheel -OutFile $zip
        if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $sha) { Remove-Item $zip; throw 'The download was damaged. Please try again.' }
        if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
        Expand-Archive $zip $tmp
        Copy-Item (Get-ChildItem -Recurse $tmp -Filter 'uv.exe' | Select-Object -First 1).FullName $uv -Force
        Remove-Item -Recurse -Force $tmp, $zip
        Set-Content $mark $sha
    }

    $names = 'UV_PYTHON_INSTALL_DIR', 'UV_NO_CONFIG', 'VIRTUAL_ENV'
    $before = @{}
    foreach ($n in $names) { $before[$n] = [Environment]::GetEnvironmentVariable($n) }
    try {
        $env:UV_PYTHON_INSTALL_DIR = Join-Path $app 'python'
        $env:UV_NO_CONFIG = '1'
        $env:VIRTUAL_ENV = $null
        Write-Host '2/3  Setting up Python...'
        # The 64-bit Intel version also runs on Windows for ARM, where one of the packages is missing.
        & $uv venv --quiet --no-cache --allow-existing --managed-python --python 'cpython-3.12-windows-x86_64-none' $venv
        if ($LASTEXITCODE) { throw 'Setting up Python failed. The lines above say why.' }
        Write-Host '3/3  Installing cs2-eval (about 200 MB, a few minutes)...'
        $python = Join-Path $venv 'Scripts\python.exe'
        & $uv pip install --no-cache --python $python --reinstall-package cs2-eval "cs2-eval @ $(([Uri]$source).AbsoluteUri)"
        if ($LASTEXITCODE) { throw 'Installing failed. If cs2-eval is running, close its window and try again. Otherwise the lines above say why.' }
    }
    finally { foreach ($n in $names) { [Environment]::SetEnvironmentVariable($n, $before[$n]) } }

    $exe = Join-Path $venv 'Scripts\cs2eval.exe'
    $shell = New-Object -ComObject WScript.Shell
    foreach ($place in 'Desktop', 'Programs') {
        try {
            $link = $shell.CreateShortcut((Join-Path ([Environment]::GetFolderPath($place)) 'CS2 Eval.lnk'))
            $link.TargetPath = $exe
            $link.Arguments = 'serve'
            $link.WorkingDirectory = $app
            $link.Description = 'Watch your CS2 matches with an eval bar'
            $link.Save()
        }
        catch { Write-Host "Could not make the shortcut in $place. The program is here: $exe" }
    }
    Write-Host ''
    Write-Host 'Done. From now on, start it with the "CS2 Eval" shortcut on your desktop.'
    if (-not $env:CS2EVAL_NO_START) { & $exe serve }
}

try { Install-Cs2Eval $PSScriptRoot }
catch {
    Write-Host ''
    Write-Host "Something went wrong: $($_.Exception.Message)" -ForegroundColor Red
    if ($PSCommandPath) { exit 1 }  # not when pasted: that would close the window
}
