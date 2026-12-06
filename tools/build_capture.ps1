# Build against the running distribution's DLLs. No llama.cpp rebuild.
param(
    [Parameter(Mandatory)] [string] $Source,
    [Parameter(Mandatory)] [string] $Runtime,
    [Parameter(Mandatory)] [string] $Build
)
$ErrorActionPreference = 'Stop'
$Source = (Resolve-Path $Source).Path
$Runtime = (Resolve-Path $Runtime).Path
if ((git -C $Source rev-parse HEAD) -ne '1579b02545274244eb159d204218d8dfab37baf0') { throw 'Need b12977 headers' }
$vc = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vc) { throw 'MSVC x64 tools not found' }
Import-Module "$vc\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vc -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
New-Item -ItemType Directory -Force $Build | Out-Null
Push-Location $Build
try {
    foreach ($dll in 'llama','ggml','ggml-base') {
        $exports = dumpbin /nologo /exports "$Runtime\$dll.dll" | ForEach-Object {
            if ($_ -match '^\s+\d+\s+[A-F0-9]+\s+[A-F0-9]+\s+((?:ggml|llama)_\w+)\s*$') { $Matches[1] }
        }
        if (!$exports) { throw "No C exports from $dll" }
        @("LIBRARY $dll.dll", "EXPORTS") + $exports | Set-Content -Encoding ascii "$dll.def"
        lib.exe /nologo /def:"$dll.def" /machine:x64 /out:"$dll.lib"
        if ($LASTEXITCODE) { throw "Failed to create import library $dll" }
    }
    cl.exe /nologo /EHsc /O2 /std:c++17 /MD /utf-8 /DNOMINMAX /DLLAMA_SHARED /DGGML_SHARED "/I$Source\include" "/I$Source\ggml\include" "/I$Source\vendor" "$PSScriptRoot\capture.cpp" llama.lib ggml.lib ggml-base.lib /Fe:capture.exe
    if ($LASTEXITCODE) { throw 'capture build failed' }
} finally { Pop-Location }
