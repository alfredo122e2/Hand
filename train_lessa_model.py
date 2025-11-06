"""
Entrenamiento del modelo LESSA - Versión Mejorada con Scikit-Learn
"""

import os
import json
import numpy as np
import cv2
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
from lessa_dictionary import LESSA_DICTIONARY, get_all_words

# Configuración
DATASET_PATH = "lessa_dataset/raw_data"
MODEL_SAVE_PATH = "lessa_dataset/models/lessa_model.pkl"
IMG_HEIGHT = 64  # Reducido para mejor rendimiento
IMG_WIDTH = 64   # Reducido para mejor rendimiento

def extract_features(image):
    """
    Extrae características robustas de la imagen
    """
    try:
        # Convertir a escala de grises
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Redimensionar
        resized = cv2.resize(gray, (IMG_WIDTH, IMG_HEIGHT))
        
        # Aplicar suavizado
        blurred = cv2.GaussianBlur(resized, (3, 3), 0)
        
        # Detectar bordes (característica adicional)
        edges = cv2.Canny(blurred, 50, 150)
        
        # Combinar características: píxeles + bordes
        pixel_features = resized.flatten()
        edge_features = edges.flatten()
        
        # Combinar todas las características
        features = np.concatenate([pixel_features, edge_features])
        
        return features
        
    except Exception as e:
        print(f"❌ Error extrayendo características: {e}")
        # Características por defecto en caso de error
        return np.zeros(IMG_HEIGHT * IMG_WIDTH * 2)

def load_dataset():
    """Carga el dataset y extrae características"""
    print("📥 Cargando dataset LESSA...")
    
    # Obtener todas las palabras del diccionario
    all_words = get_all_words()
    word_list = list(all_words.keys())
    num_classes = len(word_list)
    
    print(f"🎯 Entrenando para {num_classes} clases LESSA")
    print(f"📚 Categorías: {list(LESSA_DICTIONARY.keys())}")
    
    features = []
    labels = []
    word_counts = {}
    
    total_images = 0
    for category, words in LESSA_DICTIONARY.items():
        category_path = os.path.join(DATASET_PATH, category)
        
        if not os.path.exists(category_path):
            print(f"⚠️  Carpeta no encontrada: {category_path}")
            continue
            
        for word in words.keys():
            word_path = os.path.join(category_path, word)
            
            if not os.path.exists(word_path):
                print(f"⚠️  No hay datos para: {word}")
                continue
                
            # Contar imágenes por palabra
            image_files = [f for f in os.listdir(word_path) 
                          if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            if not image_files:
                print(f"⚠️  No hay imágenes en: {word_path}")
                continue
            
            word_counts[word] = len(image_files)
            
            for img_file in image_files:
                img_path = os.path.join(word_path, img_file)
                
                try:
                    # Cargar imagen
                    img = cv2.imread(img_path)
                    if img is None:
                        print(f"❌ No se pudo cargar: {img_path}")
                        continue
                    
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    
                    # Extraer características
                    feature_vector = extract_features(img)
                    
                    features.append(feature_vector)
                    labels.append(word_list.index(word))
                    total_images += 1
                    
                except Exception as e:
                    print(f"❌ Error procesando {img_path}: {e}")
    
    if len(features) == 0:
        raise Exception("❌ No se encontraron imágenes para entrenamiento")
    
    print(f"✅ Dataset cargado: {total_images} imágenes, {len(set(labels))} clases")
    
    # Mostrar estadísticas
    print("\n📊 Estadísticas por palabra:")
    for word, count in sorted(word_counts.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"   {word}: {count} imágenes")
    
    return np.array(features), np.array(labels), word_list

def train_model():
    """Entrena el modelo con múltiples algoritmos"""
    print("🚀 Iniciando entrenamiento del modelo LESSA...")
    
    # Cargar datos
    X, y, class_names = load_dataset()
    
    # Dividir datos
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n📊 División de datos:")
    print(f"   Entrenamiento: {len(X_train)} imágenes")
    print(f"   Prueba: {len(X_test)} imágenes")
    print(f"   Dimensionalidad: {X.shape[1]} características por imagen")
    
    # Probar múltiples modelos
    models = {
        'Random Forest': RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            random_state=42,
            n_jobs=-1
        ),
        'SVM RBF': SVC(
            kernel='rbf',
            random_state=42,
            probability=True
        ),
        'SVM Linear': SVC(
            kernel='linear',
            random_state=42,
            probability=True
        )
    }
    
    best_model = None
    best_accuracy = 0
    best_model_name = ""
    
    print("\n🎯 Entrenando modelos...")
    for name, model in models.items():
        print(f"   🔄 {name}...")
        try:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            
            print(f"   ✅ {name}: {accuracy:.4f}")
            
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_model = model
                best_model_name = name
                
        except Exception as e:
            print(f"   ❌ Error con {name}: {e}")
    
    if best_model is None:
        raise Exception("❌ Ningún modelo pudo ser entrenado")
    
    print(f"\n🏆 Mejor modelo: {best_model_name} (Precisión: {best_accuracy:.4f})")
    
    # Reporte detallado
    y_pred_best = best_model.predict(X_test)
    print("\n📈 Reporte de clasificación:")
    print(classification_report(y_test, y_pred_best, target_names=class_names[:10] + ["..."]))
    
    # Guardar modelo
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    joblib.dump(best_model, MODEL_SAVE_PATH)
    
    # Guardar metadata
    metadata = {
        'class_names': class_names,
        'input_shape': (IMG_HEIGHT, IMG_WIDTH),
        'total_classes': len(class_names),
        'accuracy': best_accuracy,
        'feature_dim': X.shape[1],
        'best_model': best_model_name,
        'training_samples': len(X_train),
        'test_samples': len(X_test)
    }
    
    with open('lessa_dataset/models/model_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"💾 Modelo guardado en: {MODEL_SAVE_PATH}")
    
    return best_model, best_accuracy, metadata

def predict_sign(model, image_path, class_names):
    """Predice la seña para una imagen dada"""
    try:
        # Cargar y preprocesar imagen
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        features = extract_features(img)
        
        # Predecir
        prediction = model.predict([features])
        probability = model.predict_proba([features])
        
        predicted_class = class_names[prediction[0]]
        confidence = probability[0][prediction[0]]
        
        return predicted_class, confidence
        
    except Exception as e:
        print(f"❌ Error en predicción: {e}")
        return None, 0

if __name__ == "__main__":
    try:
        print("=" * 60)
        print("🤖 ENTRENAMIENTO MODELO LESSA - Scikit-Learn")
        print("=" * 60)
        
        model, accuracy, metadata = train_model()
        
        print("\n🎉 Modelo LESSA entrenado exitosamente!")
        print(f"📊 Precisión final: {accuracy:.4f}")
        print(f"🔤 Clases reconocibles: {len(metadata['class_names'])}")
        print(f"💾 Modelo: {MODEL_SAVE_PATH}")
        
    except Exception as e:
        print(f"❌ Error durante el entrenamiento: {e}")
        print("\n💡 Soluciones posibles:")
        print("   1. Asegúrate de tener imágenes en lessa_dataset/raw_data/")
        print("   2. Las imágenes deben estar en carpetas por categoría/palabra")
        print("   3. Verifica que las imágenes sean JPG/PNG válidos")
        print("   4. Ejecuta: pip install scikit-learn opencv-python numpy joblib")