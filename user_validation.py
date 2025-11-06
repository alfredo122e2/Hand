# user_validation.py
import json
import os
import pandas as pd
from datetime import datetime
from lessa_dictionary import LESSA_DICTIONARY

class LESSAValidationSystem:
    def __init__(self):
        self.validation_path = "lessa_dataset/validation"
        os.makedirs(self.validation_path, exist_ok=True)
        
    def create_validation_session(self, user_id, session_type="comprehensive"):
        """Crear sesión de validación para usuario"""
        session_id = f"validation_{user_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        session_data = {
            'session_id': session_id,
            'user_id': user_id,
            'session_type': session_type,
            'start_time': datetime.now().isoformat(),
            'completed_tests': 0,
            'total_tests': 0,
            'accuracy': 0.0,
            'results': []
        }
        
        # Generar pruebas basadas en el tipo de sesión
        tests = self.generate_validation_tests(session_type)
        session_data['tests'] = tests
        session_data['total_tests'] = len(tests)
        
        # Guardar sesión
        session_file = os.path.join(self.validation_path, f"{session_id}.json")
        with open(session_file, 'w') as f:
            json.dump(session_data, f, indent=2)
        
        return session_data
    
    def generate_validation_tests(self, session_type):
        """Generar pruebas de validación"""
        tests = []
        
        if session_type == "basic":
            # Pruebas básicas con señas comunes
            basic_signs = ['hola', 'gracias', 'por_favor', 'si', 'no', 'familia']
            tests.extend([{'sign': sign, 'type': 'recognition'} for sign in basic_signs])
            
        elif session_type == "comprehensive":
            # Pruebas comprensivas por categorías
            categories = {
                'saludos': ['hola', 'buenos_días', 'buenas_tardes', 'adiós'],
                'familia': ['familia', 'mama', 'papa', 'hermano', 'hermana'],
                'numeros': ['uno', 'dos', 'tres', 'cuatro', 'cinco'],
                'colores': ['rojo', 'azul', 'verde', 'amarillo'],
                'preguntas': ['que', 'como', 'donde', 'por_que']
            }
            
            for category, signs in categories.items():
                tests.extend([{'sign': sign, 'type': 'recognition', 'category': category} for sign in signs])
        
        elif session_type == "advanced":
            # Pruebas avanzadas con señas complejas
            advanced_signs = ['comprender', 'aprender', 'comunicar', 'educacion', 'inclusion']
            tests.extend([{'sign': sign, 'type': 'recognition'} for sign in advanced_signs])
        
        return tests
    
    def record_validation_result(self, session_id, test_index, user_sign, predicted_sign, confidence, is_correct):
        """Registrar resultado de validación"""
        session_file = os.path.join(self.validation_path, f"{session_id}.json")
        
        if not os.path.exists(session_file):
            return False
        
        with open(session_file, 'r') as f:
            session_data = json.load(f)
        
        # Actualizar resultado
        test = session_data['tests'][test_index]
        test_result = {
            'test_index': test_index,
            'expected_sign': test['sign'],
            'user_sign': user_sign,
            'predicted_sign': predicted_sign,
            'confidence': confidence,
            'is_correct': is_correct,
            'timestamp': datetime.now().isoformat()
        }
        
        session_data['results'].append(test_result)
        session_data['completed_tests'] = len(session_data['results'])
        
        # Recalcular precisión
        correct_count = sum(1 for r in session_data['results'] if r['is_correct'])
        if session_data['completed_tests'] > 0:
            session_data['accuracy'] = correct_count / session_data['completed_tests']
        
        # Guardar actualización
        with open(session_file, 'w') as f:
            json.dump(session_data, f, indent=2)
        
        return True
    
    def get_validation_report(self, session_id):
        """Obtener reporte de validación"""
        session_file = os.path.join(self.validation_path, f"{session_id}.json")
        
        if not os.path.exists(session_file):
            return None
        
        with open(session_file, 'r') as f:
            session_data = json.load(f)
        
        # Generar reporte detallado
        report = {
            'session_id': session_data['session_id'],
            'user_id': session_data['user_id'],
            'accuracy': session_data['accuracy'],
            'completed_tests': session_data['completed_tests'],
            'total_tests': session_data['total_tests'],
            'completion_rate': session_data['completed_tests'] / session_data['total_tests'],
            'results_by_category': self.analyze_results_by_category(session_data)
        }
        
        return report
    
    def analyze_results_by_category(self, session_data):
        """Analizar resultados por categoría"""
        category_results = {}
        
        for result in session_data['results']:
            test_index = result['test_index']
            test = session_data['tests'][test_index]
            category = test.get('category', 'general')
            
            if category not in category_results:
                category_results[category] = {
                    'total': 0,
                    'correct': 0,
                    'accuracy': 0.0
                }
            
            category_results[category]['total'] += 1
            if result['is_correct']:
                category_results[category]['correct'] += 1
            
            # Calcular precisión por categoría
            if category_results[category]['total'] > 0:
                category_results[category]['accuracy'] = (
                    category_results[category]['correct'] / category_results[category]['total']
                )
        
        return category_results
    
    def get_overall_stats(self):
        """Obtener estadísticas generales de validación"""
        validation_files = [f for f in os.listdir(self.validation_path) if f.endswith('.json')]
        
        overall_stats = {
            'total_sessions': len(validation_files),
            'total_tests': 0,
            'total_correct': 0,
            'overall_accuracy': 0.0,
            'sessions_by_type': {},
            'accuracy_by_category': {}
        }
        
        for file in validation_files:
            filepath = os.path.join(self.validation_path, file)
            with open(filepath, 'r') as f:
                session_data = json.load(f)
            
            session_type = session_data['session_type']
            if session_type not in overall_stats['sessions_by_type']:
                overall_stats['sessions_by_type'][session_type] = 0
            overall_stats['sessions_by_type'][session_type] += 1
            
            overall_stats['total_tests'] += session_data['completed_tests']
            overall_stats['total_correct'] += int(session_data['accuracy'] * session_data['completed_tests'])
            
            # Acumular por categoría
            for category, stats in self.analyze_results_by_category(session_data).items():
                if category not in overall_stats['accuracy_by_category']:
                    overall_stats['accuracy_by_category'][category] = {
                        'total': 0,
                        'correct': 0
                    }
                overall_stats['accuracy_by_category'][category]['total'] += stats['total']
                overall_stats['accuracy_by_category'][category]['correct'] += stats['correct']
        
        # Calcular precisión general
        if overall_stats['total_tests'] > 0:
            overall_stats['overall_accuracy'] = overall_stats['total_correct'] / overall_stats['total_tests']
        
        # Calcular precisión por categoría
        for category, stats in overall_stats['accuracy_by_category'].items():
            if stats['total'] > 0:
                overall_stats['accuracy_by_category'][category]['accuracy'] = stats['correct'] / stats['total']
        
        return overall_stats

# Sistema global de validación
validation_system = LESSAValidationSystem()