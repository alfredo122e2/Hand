# performance_monitor.py
import time
import psutil
import GPUtil
import json
import os
from datetime import datetime, timedelta
import pandas as pd

class LESSAPerformanceMonitor:
    def __init__(self):
        self.monitoring_path = "lessa_dataset/performance"
        os.makedirs(self.monitoring_path, exist_ok=True)
        self.metrics_history = []
        
    def start_monitoring(self, session_type="inference"):
        """Iniciar monitoreo de una sesión"""
        session_id = f"{session_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        session_data = {
            'session_id': session_id,
            'session_type': session_type,
            'start_time': datetime.now().isoformat(),
            'system_info': self.get_system_info(),
            'metrics': []
        }
        
        return session_id, session_data
    
    def record_metric(self, session_id, metric_name, value, metadata=None):
        """Registrar métrica de rendimiento"""
        metric_entry = {
            'timestamp': datetime.now().isoformat(),
            'metric': metric_name,
            'value': value,
            'metadata': metadata or {}
        }
        
        # Agregar a historial en memoria
        self.metrics_history.append({
            'session_id': session_id,
            **metric_entry
        })
        
        # Guardar en archivo de sesión
        session_file = os.path.join(self.monitoring_path, f"{session_id}.json")
        
        if os.path.exists(session_file):
            with open(session_file, 'r') as f:
                session_data = json.load(f)
        else:
            session_data = {
                'session_id': session_id,
                'metrics': []
            }
        
        session_data['metrics'].append(metric_entry)
        
        with open(session_file, 'w') as f:
            json.dump(session_data, f, indent=2)
        
        return True
    
    def get_system_info(self):
        """Obtener información del sistema"""
        try:
            gpus = GPUtil.getGPUs()
            gpu_info = [{
                'id': gpu.id,
                'name': gpu.name,
                'load': gpu.load,
                'memory_used': gpu.memoryUsed,
                'memory_total': gpu.memoryTotal
            } for gpu in gpus]
        except:
            gpu_info = []
        
        return {
            'cpu_count': psutil.cpu_count(),
            'memory_total': psutil.virtual_memory().total,
            'gpus': gpu_info,
            'platform': os.uname().sysname if hasattr(os, 'uname') else 'Windows'
        }
    
    def measure_inference_time(self, session_id, landmarks_data):
        """Medir tiempo de inferencia"""
        start_time = time.time()
        
        # Simular inferencia (esto se reemplazará con la inferencia real)
        time.sleep(0.001)  # Simular procesamiento
        
        end_time = time.time()
        inference_time = (end_time - start_time) * 1000  # Convertir a ms
        
        self.record_metric(
            session_id, 
            'inference_time', 
            inference_time,
            {'landmarks_count': len(landmarks_data.get('landmarks', []))}
        )
        
        return inference_time
    
    def measure_accuracy(self, session_id, predictions, ground_truth):
        """Medir precisión del modelo"""
        correct = sum(1 for p, gt in zip(predictions, ground_truth) if p == gt)
        accuracy = correct / len(predictions) if predictions else 0
        
        self.record_metric(
            session_id,
            'accuracy',
            accuracy,
            {'total_predictions': len(predictions), 'correct_predictions': correct}
        )
        
        return accuracy
    
    def get_performance_report(self, session_id=None, time_range=None):
        """Obtener reporte de rendimiento"""
        if session_id:
            # Reporte de sesión específica
            session_file = os.path.join(self.monitoring_path, f"{session_id}.json")
            if os.path.exists(session_file):
                with open(session_file, 'r') as f:
                    return json.load(f)
            return None
        
        # Reporte agregado
        if time_range:
            cutoff_time = datetime.now() - timedelta(hours=time_range)
            cutoff_str = cutoff_time.isoformat()
            relevant_metrics = [m for m in self.metrics_history 
                              if datetime.fromisoformat(m['timestamp']) > cutoff_time]
        else:
            relevant_metrics = self.metrics_history
        
        if not relevant_metrics:
            return {'error': 'No hay métricas en el rango especificado'}
        
        # Convertir a DataFrame para análisis
        df = pd.DataFrame(relevant_metrics)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        report = {
            'total_metrics': len(relevant_metrics),
            'time_range': f"Last {time_range}h" if time_range else "All time",
            'summary': {}
        }
        
        # Resumen por métrica
        for metric_name in df['metric'].unique():
            metric_data = df[df['metric'] == metric_name]
            report['summary'][metric_name] = {
                'count': len(metric_data),
                'mean': metric_data['value'].mean(),
                'std': metric_data['value'].std(),
                'min': metric_data['value'].min(),
                'max': metric_data['value'].max()
            }
        
        return report
    
    def monitor_system_resources(self, session_id, duration=60, interval=1):
        """Monitorear recursos del sistema durante un período"""
        import threading
        
        def monitor_loop():
            end_time = time.time() + duration
            while time.time() < end_time:
                # CPU
                cpu_percent = psutil.cpu_percent(interval=0.1)
                
                # Memoria
                memory = psutil.virtual_memory()
                
                # GPU (si está disponible)
                try:
                    gpus = GPUtil.getGPUs()
                    gpu_load = [gpu.load for gpu in gpus] if gpus else []
                except:
                    gpu_load = []
                
                self.record_metric(session_id, 'cpu_usage', cpu_percent)
                self.record_metric(session_id, 'memory_usage', memory.percent)
                
                if gpu_load:
                    self.record_metric(session_id, 'gpu_usage', max(gpu_load) * 100)
                
                time.sleep(interval)
        
        monitor_thread = threading.Thread(target=monitor_loop)
        monitor_thread.daemon = True
        monitor_thread.start()
        
        return monitor_thread

# Monitor global de rendimiento
performance_monitor = LESSAPerformanceMonitor()