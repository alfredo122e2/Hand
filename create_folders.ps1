# create_folders.ps1 - Script para crear estructura de carpetas LESSA

Write-Host "🚀 Creando estructura de carpetas para HandSpeak..." -ForegroundColor Green

# Estructura principal
Write-Host "📁 Creando estructura principal..." -ForegroundColor Yellow
mkdir -Force assets/manual_images/clase_1
mkdir -Force assets/manual_images/clase_2
mkdir -Force assets/manual_images/clase_3
mkdir -Force assets/manual_images/clase_4
mkdir -Force assets/manual_images/clase_5
mkdir -Force assets/manual_images/clase_6
mkdir -Force assets/manual_images/clase_7
mkdir -Force assets/manual_images/clase_8
mkdir -Force assets/manual_images/clase_9
mkdir -Force assets/manual_images/clase_10

mkdir -Force assets/reference_videos
mkdir -Force assets/dataset_samples/training_samples
mkdir -Force assets/dataset_samples/validation_samples  
mkdir -Force assets/dataset_samples/test_samples

mkdir -Force assets/ui_elements/buttons
mkdir -Force assets/ui_elements/icons
mkdir -Force assets/ui_elements/backgrounds
mkdir -Force assets/ui_elements/loading_animations

mkdir -Force assets/documentation/lessa_guide
mkdir -Force assets/documentation/tutorial_screenshots
mkdir -Force assets/documentation/technical_docs

# Crear todas las categorías LESSA
Write-Host "📚 Creando categorías LESSA..." -ForegroundColor Yellow
$categories = @(
    "abecedario", "saludos", "pronombres", "numeros", "colores", 
    "preguntas", "dias_semana", "meses_año", "tiempo", "estado_civil", 
    "genero", "familia", "personal_escolar", "utiles_escolares", 
    "objetos_aula", "materias", "dependencias_escuela", "partes_cuerpo", 
    "verbos", "paises_centroamerica", "prendas_vestir", "adjetivos", 
    "dias_festivos", "animales", "departamentos_el_salvador"
)

foreach ($category in $categories) {
    $path = "assets/manual_images/$category"
    if (!(Test-Path $path)) {
        mkdir -Force $path
        Write-Host "   ✅ $category" -ForegroundColor Green
    } else {
        Write-Host "   ⚠️  $category (ya existe)" -ForegroundColor Blue
    }
}

# Verificar estructura creada
Write-Host "`n📊 Resumen de carpetas creadas:" -ForegroundColor Cyan
Get-ChildItem -Path "assets" -Recurse -Directory | Select-Object FullName

Write-Host "`n🎉 ¡Estructura de carpetas completada!" -ForegroundColor Green
Write-Host "📍 Ubicación: $((Get-Location).Path)\assets" -ForegroundColor Yellow