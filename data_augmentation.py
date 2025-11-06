# data_augmentation.py
import numpy as np
import json
import os
from copy import deepcopy

class LESSADataAugmentation:
    def __init__(self):
        self.augmentation_path = "lessa_dataset/augmented"
        os.makedirs(self.augmentation_path, exist_ok=True)
    
    def augment_landmarks(self, landmarks_data, augmentation_type):
        """Aplicar aumentación a datos de landmarks"""
        augmented_data = deepcopy(landmarks_data)
        
        if not augmented_data['landmarks']:
            return augmented_data
        
        for augmentation in augmentation_type:
            if augmentation == 'rotation':
                augmented_data = self.apply_rotation(augmented_data)
            elif augmentation == 'translation':
                augmented_data = self.apply_translation(augmented_data)
            elif augmentation == 'scaling':
                augmented_data = self.apply_scaling(augmented_data)
            elif augmentation == 'noise':
                augmented_data = self.apply_noise(augmented_data)
            elif augmentation == 'mirror':
                augmented_data = self.apply_mirror(augmented_data)
        
        return augmented_data
    
    def apply_rotation(self, landmarks_data, max_angle=15):
        """Aplicar rotación aleatoria"""
        angle = np.random.uniform(-max_angle, max_angle)
        angle_rad = np.radians(angle)
        
        rotation_matrix = np.array([
            [np.cos(angle_rad), -np.sin(angle_rad), 0],
            [np.sin(angle_rad), np.cos(angle_rad), 0],
            [0, 0, 1]
        ])
        
        for hand_idx, hand_landmarks in enumerate(landmarks_data['landmarks']):
            landmarks = np.array(hand_landmarks).reshape(-1, 4)
            positions = landmarks[:, :3]
            
            # Aplicar rotación
            rotated_positions = positions @ rotation_matrix.T
            
            # Reconstruir landmarks
            landmarks[:, :3] = rotated_positions
            landmarks_data['landmarks'][hand_idx] = landmarks.flatten().tolist()
        
        return landmarks_data
    
    def apply_translation(self, landmarks_data, max_translation=0.05):
        """Aplicar traslación aleatoria"""
        translation = np.random.uniform(-max_translation, max_translation, 3)
        
        for hand_idx, hand_landmarks in enumerate(landmarks_data['landmarks']):
            landmarks = np.array(hand_landmarks).reshape(-1, 4)
            positions = landmarks[:, :3]
            
            # Aplicar traslación
            translated_positions = positions + translation
            
            # Reconstruir landmarks
            landmarks[:, :3] = translated_positions
            landmarks_data['landmarks'][hand_idx] = landmarks.flatten().tolist()
        
        return landmarks_data
    
    def apply_scaling(self, landmarks_data, scale_range=(0.9, 1.1)):
        """Aplicar escalado aleatorio"""
        scale = np.random.uniform(scale_range[0], scale_range[1])
        
        for hand_idx, hand_landmarks in enumerate(landmarks_data['landmarks']):
            landmarks = np.array(hand_landmarks).reshape(-1, 4)
            positions = landmarks[:, :3]
            
            # Aplicar escalado
            scaled_positions = positions * scale
            
            # Reconstruir landmarks
            landmarks[:, :3] = scaled_positions
            landmarks_data['landmarks'][hand_idx] = landmarks.flatten().tolist()
        
        return landmarks_data
    
    def apply_noise(self, landmarks_data, noise_level=0.01):
        """Aplicar ruido gaussiano"""
        for hand_idx, hand_landmarks in enumerate(landmarks_data['landmarks']):
            landmarks = np.array(hand_landmarks).reshape(-1, 4)
            positions = landmarks[:, :3]
            
            # Aplicar ruido
            noise = np.random.normal(0, noise_level, positions.shape)
            noisy_positions = positions + noise
            
            # Reconstruir landmarks
            landmarks[:, :3] = noisy_positions
            landmarks_data['landmarks'][hand_idx] = landmarks.flatten().tolist()
        
        return landmarks_data
    
    def apply_mirror(self, landmarks_data):
        """Aplicar espejo (cambiar mano izquierda/derecha)"""
        for hand_idx, hand_landmarks in enumerate(landmarks_data['landmarks']):
            landmarks = np.array(hand_landmarks).reshape(-1, 4)
            positions = landmarks[:, :3]
            
            # Reflejar en el eje X
            positions[:, 0] = 1 - positions[:, 0]  # Invertir coordenada X
            
            # Reconstruir landmarks
            landmarks[:, :3] = positions
            landmarks_data['landmarks'][hand_idx] = landmarks.flatten().tolist()
            
            # Cambiar handedness si está disponible
            if 'handedness' in landmarks_data and hand_idx < len(landmarks_data['handedness']):
                current_hand = landmarks_data['handedness'][hand_idx]
                landmarks_data['handedness'][hand_idx] = 'Left' if current_hand == 'Right' else 'Right'
        
        return landmarks_data
    
    def augment_dataset(self, sign_name, augmentation_types=None, num_augmentations=5):
        """Aumentar dataset completo para una seña específica"""
        if augmentation_types is None:
            augmentation_types = [
                ['rotation'],
                ['translation'], 
                ['scaling'],
                ['noise'],
                ['mirror'],
                ['rotation', 'translation'],
                ['rotation', 'noise']
            ]
        
        raw_data_path = f"lessa_dataset/raw_data/{sign_name}"
        augmented_path = f"lessa_dataset/augmented/{sign_name}"
        os.makedirs(augmented_path, exist_ok=True)
        
        if not os.path.exists(raw_data_path):
            print(f"❌ No hay datos para la seña: {sign_name}")
            return 0
        
        # Contar archivos originales
        original_files = [f for f in os.listdir(raw_data_path) if f.endswith('.json')]
        
        total_augmented = 0
        
        for original_file in original_files:
            original_path = os.path.join(raw_data_path, original_file)
            
            with open(original_path, 'r') as f:
                original_data = json.load(f)
            
            # Aplicar diferentes tipos de aumentación
            for aug_type in augmentation_types[:num_augmentations]:
                augmented_data = self.augment_landmarks(original_data, aug_type)
                
                # Guardar datos aumentados
                aug_filename = f"aug_{'_'.join(aug_type)}_{original_file}"
                aug_filepath = os.path.join(augmented_path, aug_filename)
                
                with open(aug_filepath, 'w') as f:
                    json.dump(augmented_data, f, indent=2)
                
                total_augmented += 1
        
        print(f"✅ Seña {sign_name}: {len(original_files)} originales → {total_augmented} aumentados")
        return total_augmented
    
    def augment_complete_dataset(self, signs_to_augment=None, num_augmentations=3):
        """Aumentar dataset completo"""
        if signs_to_augment is None:
            signs_to_augment = [d for d in os.listdir("lessa_dataset/raw_data") 
                              if os.path.isdir(os.path.join("lessa_dataset/raw_data", d))]
        
        total_original = 0
        total_augmented = 0
        
        for sign in signs_to_augment:
            original_count = len([f for f in os.listdir(f"lessa_dataset/raw_data/{sign}") 
                                if f.endswith('.json')])
            total_original += original_count
            
            augmented_count = self.augment_dataset(sign, num_augmentations=num_augmentations)
            total_augmented += augmented_count
        
        print(f"\n📊 RESUMEN AUMENTACIÓN:")
        print(f"   Muestras originales: {total_original}")
        print(f"   Muestras aumentadas: {total_augmented}")
        print(f"   Total: {total_original + total_augmented}")
        print(f"   Factor de aumento: {(total_augmented / total_original):.2f}x")
        
        return total_augmented

# Instancia global de aumentación
data_augmenter = LESSADataAugmentation()