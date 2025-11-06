# model_utils.py
import pickle
import numpy as np
import json
from typing import Dict, List, Optional

class LESSAModelManager:
    def __init__(self, model_path: str = "model.pkl"):
        self.model_path = model_path
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.feature_names = None
        self.training_info = None
        
        self.load_model()
    
    def load_model(self):
        """Cargar modelo entrenado"""
        try:
            with open(self.model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.label_encoder = model_data['label_encoder']
            self.feature_names = model_data.get('feature_names', [])
            self.training_info = model_data.get('training_info', {})
            
            print(f"✅ Modelo LESSA cargado: {self.model_path}")
            print(f"   Señas: {len(self.label_encoder.classes_)}")
            print(f"   Precisión: {self.training_info.get('accuracy', 'N/A')}")
            
        except Exception as e:
            print(f"❌ Error cargando modelo: {e}")
            self.model = None
    
    def predict_sign(self, landmarks_data: Dict) -> Optional[Dict]:
        """Predecir seña a partir de datos de landmarks"""
        if not self.model:
            return None
        
        try:
            # Extraer características
            features = self._extract_features_for_prediction(landmarks_data)
            if features is None:
                return None
            
            # Escalar características
            features_scaled = self.scaler.transform([features])
            
            # Predecir
            prediction = self.model.predict(features_scaled)[0]
            probability = np.max(self.model.predict_proba(features_scaled)[0])
            
            # Decodificar predicción
            sign_name = self.label_encoder.inverse_transform([prediction])[0]
            
            return {
                'sign': sign_name,
                'confidence': float(probability),
                'is_high_confidence': probability > 0.7  # Umbral de confianza
            }
            
        except Exception as e:
            print(f"❌ Error en predicción: {e}")
            return None
    
    def _extract_features_for_prediction(self, landmarks_data: Dict) -> Optional[np.ndarray]:
        """Extraer características para predicción en tiempo real"""
        if not landmarks_data.get("landmarks"):
            return None
        
        features = []
        
        # Procesar cada mano
        for hand_landmarks in landmarks_data["landmarks"]:
            landmarks = np.array(hand_landmarks).reshape(-1, 4)
            positions = landmarks[:, :3]
            
            # Características básicas (debe coincidir con el entrenamiento)
            features.extend(positions.flatten())
            
            # Distancias entre puntos clave
            key_points = [0, 4, 8, 12, 16, 20]
            for i in range(len(key_points)):
                for j in range(i+1, len(key_points)):
                    dist = np.linalg.norm(positions[key_points[i]] - positions[key_points[j]])
                    features.append(dist)
            
            # Estadísticas
            features.extend([
                np.mean(positions, axis=0),
                np.std(positions, axis=0),
                np.max(positions, axis=0),
                np.min(positions, axis=0)
            ])
        
        return np.concatenate([f.flatten() for f in features if f is not None])
    
    def get_model_info(self) -> Dict:
        """Obtener información del modelo"""
        if not self.training_info:
            return {}
        
        return {
            'accuracy': self.training_info.get('accuracy'),
            'num_classes': self.training_info.get('num_classes'),
            'num_samples': self.training_info.get('num_samples'),
            'classes': self.training_info.get('classes', []),
            'timestamp': self.training_info.get('timestamp')
        }
    
    def get_available_signs(self) -> List[str]:
        """Obtener lista de señas que el modelo puede reconocer"""
        if self.label_encoder:
            return list(self.label_encoder.classes_)
        return []

# Singleton para el modelo
lessa_model_manager = None

def get_lessa_model():
    """Obtener instancia del modelo LESSA (singleton)"""
    global lessa_model_manager
    if lessa_model_manager is None:
        lessa_model_manager = LESSAModelManager()
    return lessa_model_manager

def is_model_loaded() -> bool:
    """Verificar si el modelo está cargado"""
    manager = get_lessa_model()
    return manager.model is not None