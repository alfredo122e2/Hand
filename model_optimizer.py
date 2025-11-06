# model_optimizer.py
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import optuna
from lessa_dictionary import LESSA_DICTIONARY # type: ignore

class LESSAModelOptimizer:
    def __init__(self, X_train, X_test, y_train, y_test):
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.best_model = None
        self.best_score = 0
        self.optimization_history = []
        
    def optimize_with_optuna(self, n_trials=100):
        """Optimización automática con Optuna"""
        print("🎯 Iniciando optimización con Optuna...")
        
        def objective(trial):
            # Definir espacio de búsqueda
            model_name = trial.suggest_categorical('model', [
                'random_forest', 'gradient_boosting', 'xgboost', 'lightgbm', 'svm'
            ])
            
            if model_name == 'random_forest':
                params = {
                    'n_estimators': trial.suggest_int('rf_n_estimators', 100, 500),
                    'max_depth': trial.suggest_int('rf_max_depth', 10, 50),
                    'min_samples_split': trial.suggest_int('rf_min_samples_split', 2, 10),
                    'min_samples_leaf': trial.suggest_int('rf_min_samples_leaf', 1, 4),
                    'bootstrap': trial.suggest_categorical('rf_bootstrap', [True, False])
                }
                model = RandomForestClassifier(**params, random_state=42, n_jobs=-1)
                
            elif model_name == 'gradient_boosting':
                params = {
                    'n_estimators': trial.suggest_int('gb_n_estimators', 50, 200),
                    'learning_rate': trial.suggest_float('gb_learning_rate', 0.01, 0.3),
                    'max_depth': trial.suggest_int('gb_max_depth', 3, 10),
                    'min_samples_split': trial.suggest_int('gb_min_samples_split', 2, 10),
                    'min_samples_leaf': trial.suggest_int('gb_min_samples_leaf', 1, 4)
                }
                model = GradientBoostingClassifier(**params, random_state=42)
                
            elif model_name == 'xgboost':
                params = {
                    'n_estimators': trial.suggest_int('xgb_n_estimators', 50, 200),
                    'max_depth': trial.suggest_int('xgb_max_depth', 3, 10),
                    'learning_rate': trial.suggest_float('xgb_learning_rate', 0.01, 0.3),
                    'subsample': trial.suggest_float('xgb_subsample', 0.6, 1.0),
                    'colsample_bytree': trial.suggest_float('xgb_colsample_bytree', 0.6, 1.0)
                }
                model = xgb.XGBClassifier(**params, random_state=42, n_jobs=-1)
                
            elif model_name == 'lightgbm':
                params = {
                    'n_estimators': trial.suggest_int('lgb_n_estimators', 50, 200),
                    'max_depth': trial.suggest_int('lgb_max_depth', 3, 15),
                    'learning_rate': trial.suggest_float('lgb_learning_rate', 0.01, 0.3),
                    'num_leaves': trial.suggest_int('lgb_num_leaves', 20, 100),
                    'subsample': trial.suggest_float('lgb_subsample', 0.6, 1.0)
                }
                model = lgb.LGBMClassifier(**params, random_state=42, n_jobs=-1)
                
            elif model_name == 'svm':
                params = {
                    'C': trial.suggest_float('svm_C', 0.1, 10.0),
                    'gamma': trial.suggest_float('svm_gamma', 0.001, 1.0),
                    'kernel': trial.suggest_categorical('svm_kernel', ['rbf', 'poly'])
                }
                model = SVC(**params, probability=True, random_state=42)
            
            # Entrenar y evaluar
            model.fit(self.X_train, self.y_train)
            y_pred = model.predict(self.X_test)
            accuracy = accuracy_score(self.y_test, y_pred)
            
            return accuracy
        
        # Ejecutar optimización
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=n_trials)
        
        print(f"🏆 Mejores parámetros: {study.best_params}")
        print(f"🎯 Mejor precisión: {study.best_value:.4f}")
        
        # Entrenar mejor modelo con todos los datos
        best_params = study.best_params
        self.best_model = self.create_model_from_params(best_params)
        self.best_model.fit(self.X_train, self.y_train)
        
        # Evaluar final
        final_accuracy = self.evaluate_model(self.best_model)
        self.best_score = final_accuracy
        
        return self.best_model, study.best_params
    
    def create_model_from_params(self, params):
        """Crear modelo a partir de parámetros optimizados"""
        model_type = params['model']
        
        if model_type == 'random_forest':
            return RandomForestClassifier(
                n_estimators=params['rf_n_estimators'],
                max_depth=params['rf_max_depth'],
                min_samples_split=params['rf_min_samples_split'],
                min_samples_leaf=params['rf_min_samples_leaf'],
                bootstrap=params['rf_bootstrap'],
                random_state=42,
                n_jobs=-1
            )
        elif model_type == 'gradient_boosting':
            return GradientBoostingClassifier(
                n_estimators=params['gb_n_estimators'],
                learning_rate=params['gb_learning_rate'],
                max_depth=params['gb_max_depth'],
                min_samples_split=params['gb_min_samples_split'],
                min_samples_leaf=params['gb_min_samples_leaf'],
                random_state=42
            )
        elif model_type == 'xgboost':
            return xgb.XGBClassifier(
                n_estimators=params['xgb_n_estimators'],
                max_depth=params['xgb_max_depth'],
                learning_rate=params['xgb_learning_rate'],
                subsample=params['xgb_subsample'],
                colsample_bytree=params['xgb_colsample_bytree'],
                random_state=42,
                n_jobs=-1
            )
        elif model_type == 'lightgbm':
            return lgb.LGBMClassifier(
                n_estimators=params['lgb_n_estimators'],
                max_depth=params['lgb_max_depth'],
                learning_rate=params['lgb_learning_rate'],
                num_leaves=params['lgb_num_leaves'],
                subsample=params['lgb_subsample'],
                random_state=42,
                n_jobs=-1
            )
        elif model_type == 'svm':
            return SVC(
                C=params['svm_C'],
                gamma=params['svm_gamma'],
                kernel=params['svm_kernel'],
                probability=True,
                random_state=42
            )
    
    def evaluate_model(self, model):
        """Evaluación completa del modelo"""
        y_pred = model.predict(self.X_test)
        y_proba = model.predict_proba(self.X_test)
        
        accuracy = accuracy_score(self.y_test, y_pred)
        precision = precision_score(self.y_test, y_pred, average='weighted')
        recall = recall_score(self.y_test, y_pred, average='weighted')
        f1 = f1_score(self.y_test, y_pred, average='weighted')
        
        # Calcular confianza promedio
        confidence = np.mean(np.max(y_proba, axis=1))
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'avg_confidence': confidence
        }
        
        print(f"📊 Métricas del modelo:")
        for metric, value in metrics.items():
            print(f"   {metric}: {value:.4f}")
        
        return metrics
    
    def create_ensemble(self, models):
        """Crear ensemble de modelos"""
        from sklearn.ensemble import VotingClassifier
        
        ensemble = VotingClassifier(
            estimators=[(f'model_{i}', model) for i, model in enumerate(models)],
            voting='soft',
            n_jobs=-1
        )
        
        ensemble.fit(self.X_train, self.y_train)
        return ensemble
    
    def save_optimized_model(self, filepath):
        """Guardar modelo optimizado"""
        if self.best_model:
            joblib.dump(self.best_model, filepath)
            print(f"💾 Modelo optimizado guardado en: {filepath}")
        else:
            print("❌ No hay modelo optimizado para guardar")

def optimize_existing_model():
    """Función para optimizar un modelo existente"""
    from train_lessa_model import LESSAModelTrainer # type: ignore
    
    # Cargar datos
    trainer = LESSAModelTrainer()
    total_samples, num_signs = trainer.load_and_preprocess_data()
    trainer.preprocess_data()
    
    # Dividir datos
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        trainer.X_scaled, trainer.y_encoded, test_size=0.2, random_state=42
    )
    
    # Optimizar
    optimizer = LESSAModelOptimizer(X_train, X_test, y_train, y_test)
    best_model, best_params = optimizer.optimize_with_optuna(n_trials=50)
    
    # Guardar modelo optimizado
    optimizer.save_optimized_model('lessa_dataset/models/optimized_model.pkl')
    
    return best_model, best_params