Param(
    [string]$Repo = "causaliq/third-party-binaries",
    [string]$RReleaseTag = "r-4.5.1-causaliq.1",
    [string]$RAssetName = "R-4.5.1-win.exe",
    [string]$RSha256 = "8555C189390349924F23104C8AF9C5A932281434CD6719C4CCCE3D74574627C3",
    [string]$BnlearnReleaseTag = "bnlearn-5.0.2-causaliq.1",
    [string]$BnlearnAssetName = "bnlearn_5.0.2.tar.gz",
    [string]$BnlearnSha256 = "BCA9768842A7715B6BB0EACCD920E92626A72CBD3B7E33D80F1D11D8D9DB8C14",
    [string]$OutDir = "./.artifacts/r",
    [string]$Token = "",
    [string]$RInstallerPath = "",
    [string]$BnlearnTarballPath = "",
    [switch]$InstallR,
    [string]$RInstallDir = "C:\Program Files\R\R-4.5.1",
    [switch]$InstallBnlearn,
    [string]$RLibrary = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if (-not $Token) {
    $Token = $env:GH_TOKEN
}
if (-not $Token) {
    $Token = $env:GITHUB_TOKEN
}

$root = (Resolve-Path -LiteralPath ".").Path
if ([System.IO.Path]::IsPathRooted($OutDir)) {
    $resolvedOut = $OutDir
} else {
    $resolvedOut = Join-Path $root $OutDir
}
if (-not (Test-Path -LiteralPath $resolvedOut)) {
    New-Item -ItemType Directory -Path $resolvedOut | Out-Null
}

function Assert-Sha256 {
    Param([string]$Path, [string]$Expected, [string]$Label)
    $actual = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash
    if ($actual -ne $Expected) {
        throw (
            "SHA256 mismatch for $Label. Expected $Expected, " +
            "got $actual"
        )
    }
    Write-Host "SHA256 verified for $Label."
}

function Get-PinnedAsset {
    Param([string]$Tag, [string]$AssetName, [string]$Destination)
    if (-not $Token) {
        throw "Set GH_TOKEN or GITHUB_TOKEN for private release access."
    }
    Write-Host "Resolving release '$Tag' in $Repo..."
    $headers = @{
        "Authorization" = "Bearer $Token"
        "Accept" = "application/vnd.github+json"
        "X-GitHub-Api-Version" = "2022-11-28"
    }
    $apiUrl = "https://api.github.com/repos/$Repo/releases/tags/$Tag"
    $release = Invoke-RestMethod -Uri $apiUrl -Headers $headers
    $asset = $release.assets | Where-Object { $_.name -eq $AssetName } |
        Select-Object -First 1
    if (-not $asset) {
        throw "Asset '$AssetName' not found in release '$Tag'."
    }
    Write-Host "Downloading asset '$AssetName'..."
    $download = @{
        "Authorization" = "Bearer $Token"
        "Accept" = "application/octet-stream"
        "X-GitHub-Api-Version" = "2022-11-28"
    }
    Invoke-WebRequest -Uri $asset.url -OutFile $Destination -Headers $download
}

# --- R installer -----------------------------------------------------------

$installer = Join-Path $resolvedOut $RAssetName
if ($RInstallerPath) {
    Copy-Item -LiteralPath $RInstallerPath -Destination $installer -Force
} else {
    Get-PinnedAsset -Tag $RReleaseTag -AssetName $RAssetName `
        -Destination $installer
}
Assert-Sha256 -Path $installer -Expected $RSha256 -Label $RAssetName

# --- bnlearn source tarball ------------------------------------------------

$tarball = Join-Path $resolvedOut $BnlearnAssetName
if ($BnlearnTarballPath) {
    Copy-Item -LiteralPath $BnlearnTarballPath -Destination $tarball -Force
} else {
    Get-PinnedAsset -Tag $BnlearnReleaseTag -AssetName $BnlearnAssetName `
        -Destination $tarball
}
Assert-Sha256 -Path $tarball -Expected $BnlearnSha256 -Label $BnlearnAssetName

# --- optional: install R silently ------------------------------------------

if ($InstallR) {
    Write-Host "Installing R to '$RInstallDir'..."
    $installerArgs = @(
        "/VERYSILENT",
        "/SUPPRESSMSGBOXES",
        "/NORESTART",
        "/DIR=`"$RInstallDir`""
    )
    Start-Process -FilePath $installer -ArgumentList $installerArgs -Wait
}

# --- optional: build and install bnlearn from source -----------------------

if ($InstallBnlearn) {
    $rExe = Join-Path $RInstallDir "bin\x64\R.exe"
    if (-not (Test-Path -LiteralPath $rExe)) {
        $rExe = Join-Path $RInstallDir "bin\R.exe"
    }
    if (-not (Test-Path -LiteralPath $rExe)) {
        throw (
            "R not found at '$RInstallDir'; run with -InstallR or set " +
            "-RInstallDir."
        )
    }
    if (-not $RLibrary) {
        $RLibrary = Join-Path $RInstallDir "library"
    }
    if (-not (Test-Path -LiteralPath $RLibrary)) {
        New-Item -ItemType Directory -Path $RLibrary | Out-Null
    }
    Write-Host "Installing bnlearn from '$tarball' into '$RLibrary'..."
    & $rExe CMD INSTALL "--library=$RLibrary" $tarball
    if ($LASTEXITCODE -ne 0) {
        throw (
            "R CMD INSTALL failed with exit code $LASTEXITCODE. " +
            "Building bnlearn on Windows requires Rtools."
        )
    }
    $rscript = Join-Path $RInstallDir "bin\x64\Rscript.exe"
    if (-not (Test-Path -LiteralPath $rscript)) {
        $rscript = Join-Path $RInstallDir "bin\Rscript.exe"
    }
    $version = & $rscript --vanilla -e `
        "cat(as.character(packageVersion('bnlearn')))"
    Write-Host "Installed bnlearn version: $version"
}

Write-Host "R installer:    $installer"
Write-Host "bnlearn source: $tarball"
if (-not $InstallR -and -not $InstallBnlearn) {
    Write-Host (
        "Re-run with -InstallR -InstallBnlearn to install; building " +
        "bnlearn from source on Windows requires Rtools."
    )
}
