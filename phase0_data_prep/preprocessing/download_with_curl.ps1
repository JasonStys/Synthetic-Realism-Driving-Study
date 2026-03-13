# Download DrivIng dataset files using curl with browser headers
# This is a workaround for Harvard Dataverse API restrictions

$DatasetUrl = "https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/VBZKDY"
$OutDir = Join-Path $PSScriptRoot "Datasets\DrivIng"

Write-Host "DrivIng Dataset Download Script"
Write-Host "================================"
Write-Host ""
Write-Host "The Harvard Dataverse API blocks automated downloads."
Write-Host "Please download the dataset manually:"
Write-Host ""
Write-Host "1. Open in browser (link below)"
Write-Host "2. Click 'Access Dataset' → 'Original Format (.zip files)'"
Write-Host "3. Download all files"
Write-Host "4. Extract to: $OutDir"
Write-Host ""
Write-Host "Dataset URL:"
Write-Host $DatasetUrl
Write-Host ""
Write-Host "After downloading and extracting, run:"
Write-Host "  python export_driving_images.py --n 30000"
Write-Host ""

# Open the browser
Start-Process $DatasetUrl

# Wait for user
Read-Host "Press Enter once you've downloaded and extracted the files to $OutDir"

# Verify structure
$DrivingDir = Join-Path $OutDir "DrivIng"
if (Test-Path $DrivingDir) {
    Get-ChildItem $DrivingDir -Directory | ForEach-Object {
        Write-Host "✓ Found sequence: $($_.Name)"
    }
    Write-Host ""
    Write-Host "Dataset is ready! Run:"
    Write-Host "  python export_driving_images.py --n 30000"
} else {
    Write-Host "✗ Missing: $DrivingDir"
    Write-Host "  Ensure files are extracted to: $OutDir"
}
