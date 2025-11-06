# data_collection.py
import cv2
import mediapipe as mp
import numpy as np
import json
import os
import time
from datetime import datetime
from lessa_dictionary import LESSA_DICTIONARY

class LESSADataCollector:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.dataset_path = "lessa_dataset/raw_data"
        self.current_sign = None
        self.collection_mode = False
        self.sample_count = 0
        self.max_samples_per_sign = 100  # Muestras por seña
        
        # Crear directorios si no existen
        os.makedirs(self.dataset_path, exist_ok=True)
        
    def extract_landmarks(self, image):
        """Extraer landmarks con metadata completa"""
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.hands.process(image_rgb)
        
        landmarks_data = {
            "timestamp": datetime.now().isoformat(),
            "num_hands": 0,
            "landmarks": [],
            "handedness": []
        }
        
        if results.multi_hand_landmarks:
            landmarks_data["num_hands"] = len(results.multi_hand_landmarks)
            
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                # Landmarks de la mano (21 puntos x 3 coordenadas)
                hand_data = []
                for lm in hand_landmarks.landmark:
                    hand_data.extend([lm.x, lm.y, lm.z, lm.visibility])
                
                landmarks_data["landmarks"].append(hand_data)
                landmarks_data["handedness"].append(handedness.classification[0].label)
        
        return landmarks_data
    
    def save_sample(self, landmarks_data, sign_name):
        """Guardar muestra en el dataset"""
        sign_folder = os.path.join(self.dataset_path, sign_name)
        os.makedirs(sign_folder, exist_ok=True)
        
        filename = f"{sign_name}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.json"
        filepath = os.path.join(sign_folder, filename)
        
        with open(filepath, 'w') as f:
            json.dump(landmarks_data, f, indent=2)
        
        self.sample_count += 1
        return filepath
    
    def start_collection_for_sign(self, sign_name):
        """Iniciar recolección para una seña específica"""
        if sign_name not in LESSA_DICTIONARY:
            print(f"❌ Seña '{sign_name}' no encontrada en el diccionario LESSA")
            return False
        
        self.current_sign = sign_name
        self.collection_mode = True
        self.sample_count = 0
        
        print(f"🎯 Comenzando recolección para: {sign_name}")
        print(f"   Traducción: {LESSA_DICTIONARY[sign_name]}")
        print(f"   Objetivo: {self.max_samples_per_sign} muestras")
        print("   Presiona 's' para guardar muestra, 'q' para terminar")
        
        return True
    
    def run_interactive_collection(self):
        """Ejecutar recolección interactiva con cámara"""
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ No se pudo abrir la cámara")
            return
        
        print("\n" + "="*50)
        print("🤖 RECOLECTOR DE DATOS LESSA")
        print("="*50)
        print("Instrucciones:")
        print("1. Escribe el nombre de la seña (ej: 'hola', 'gracias')")
        print("2. Presiona 's' para capturar muestra cuando hagas la seña")
        print("3. Presiona 'q' para terminar la recolección")
        print("4. Presiona 'x' para cambiar de seña")
        print("="*50)
        
        while True:
            if not self.current_sign:
                sign_input = input("\n📝 Ingresa el nombre de la seña (o 'quit' para salir): ").strip()
                if sign_input.lower() == 'quit':
                    break
                
                if not self.start_collection_for_sign(sign_input):
                    continue
            
            ret, frame = cap.read()
            if not ret:
                print("❌ Error leyendo frame de la cámara")
                break
            
            # Voltear frame horizontalmente para modo espejo
            frame = cv2.flip(frame, 1)
            
            # Extraer landmarks
            landmarks_data = self.extract_landmarks(frame)
            
            # Dibujar landmarks en el frame
            if landmarks_data["num_hands"] > 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.hands.process(frame_rgb)
                
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        mp.solutions.drawing_utils.draw_landmarks(
                            frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
            
            # Mostrar información en el frame
            cv2.putText(frame, f"Seña: {self.current_sign}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Muestras: {self.sample_count}/{self.max_samples_per_sign}", (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "Presiona 's' para capturar, 'q' para salir", (10, 110), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Mostrar manos detectadas
            cv2.putText(frame, f"Manos: {landmarks_data['num_hands']}", (10, 140), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            cv2.imshow('LESSA Data Collection', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s') and self.collection_mode:
                if landmarks_data["num_hands"] > 0:
                    saved_path = self.save_sample(landmarks_data, self.current_sign)
                    print(f"✅ Muestra {self.sample_count} guardada: {saved_path}")
                    
                    if self.sample_count >= self.max_samples_per_sign:
                        print(f"🎉 Recolección completada para {self.current_sign}")
                        self.collection_mode = False
                        self.current_sign = None
                else:
                    print("❌ No se detectaron manos. No se guardó la muestra.")
            
            elif key == ord('x'):
                self.collection_mode = False
                self.current_sign = None
                print("🔄 Cambiando a nueva seña...")
        
        cap.release()
        cv2.destroyAllWindows()
        print("\n📊 Recolección finalizada. ¡Gracias!")

def analyze_dataset():
    """Analizar el dataset recopilado"""
    dataset_path = "lessa_dataset/raw_data"
    
    if not os.path.exists(dataset_path):
        print("❌ No existe el dataset. Ejecuta la recolección primero.")
        return
    
    signs = [d for d in os.listdir(dataset_path) 
             if os.path.isdir(os.path.join(dataset_path, d))]
    
    print("\n" + "="*50)
    print("📊 ANÁLISIS DEL DATASET LESSA")
    print("="*50)
    
    total_samples = 0
    for sign in signs:
        sign_path = os.path.join(dataset_path, sign)
        samples = [f for f in os.listdir(sign_path) if f.endswith('.json')]
        count = len(samples)
        total_samples += count
        print(f"   {sign}: {count} muestras")
    
    print(f"\n   TOTAL: {total_samples} muestras de {len(signs)} señas")
    print("="*50)

if __name__ == "__main__":
    collector = LESSADataCollector()
    
    # Mostrar análisis si existe dataset
    if os.path.exists("lessa_dataset/raw_data"):
        analyze_dataset()
    
    # Ejecutar recolección interactiva
    collector.run_interactive_collection()
    
    # Mostrar análisis final
    analyze_dataset()