$classes = @(
    "Acute Otitis Media",
    "Cerumen Impaction",
    "Chronic Otitis Media",
    "Myringosclerosis",
    "Normal"
)

$allRecords = [System.Collections.Generic.List[PSObject]]::new()
$trainRecords = [System.Collections.Generic.List[PSObject]]::new()
$valRecords = [System.Collections.Generic.List[PSObject]]::new()
$testRecords = [System.Collections.Generic.List[PSObject]]::new()

$rand = [System.Random]::new(42)

for ($i = 0; $i -lt $classes.Count; $i++) {
    $cls = $classes[$i]
    $dir = Join-Path "Datasets\Otoscopic_Data" $cls
    $files = @(Get-ChildItem -Path $dir -File | Sort-Object Name)
    
    # Shuffle deterministically
    $shuffled = $files | Sort-Object { $rand.Next() }
    
    for ($j = 0; $j -lt $shuffled.Count; $j++) {
        $file = $shuffled[$j]
        $relPath = "Datasets/Otoscopic_Data/$cls/$($file.Name)"
        
        $rec = [PSCustomObject]@{
            filepath = $relPath
            filename = $file.Name
            class_name = $cls
            label = $i
            split = ""
        }
        
        if ($j -lt 420) {
            $rec.split = "train"
            $trainRecords.Add($rec)
        } elseif ($j -lt 510) {
            $rec.split = "val"
            $valRecords.Add($rec)
        } else {
            $rec.split = "test"
            $testRecords.Add($rec)
        }
        $allRecords.Add($rec)
    }
}

$allRecords | Export-Csv -Path "Datasets\dataset_metadata.csv" -NoTypeInformation -Encoding utf8
$trainRecords | Export-Csv -Path "Datasets\train_split.csv" -NoTypeInformation -Encoding utf8
$valRecords | Export-Csv -Path "Datasets\val_split.csv" -NoTypeInformation -Encoding utf8
$testRecords | Export-Csv -Path "Datasets\test_split.csv" -NoTypeInformation -Encoding utf8

Write-Host "Success! Metadata: $($allRecords.Count), Train: $($trainRecords.Count), Val: $($valRecords.Count), Test: $($testRecords.Count)"
