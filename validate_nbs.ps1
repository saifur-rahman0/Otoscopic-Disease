$nbs = Get-ChildItem -Path "Notebooks" -Filter "*.ipynb"
foreach ($nb in $nbs) {
    try {
        $content = Get-Content $nb.FullName -Raw | ConvertFrom-Json
        Write-Host "[VALID] $($nb.Name) -> $($content.cells.Count) cells"
    } catch {
        Write-Host "[ERROR] $($nb.Name) -> $($_.Exception.Message)"
    }
}
