"""
Gestor de lecciones LESSA basado en el manual oficial
"""
import json
import os
from lessa_dictionary import LESSA_DICTIONARY, get_words_by_category
from lessons_structure import LESSONS_STRUCTURE, get_all_lessons

class LessonManager:
    def __init__(self):
        self.lessons = get_all_lessons()
        self.user_progress = self.load_progress()
    
    def load_progress(self):
        """Carga el progreso del usuario desde archivo"""
        try:
            with open('user_progress.json', 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            return {"completed_lessons": [], "scores": {}}
    
    def save_progress(self):
        """Guarda el progreso del usuario"""
        with open('user_progress.json', 'w') as f:
            json.dump(self.user_progress, f, indent=2)
    
    def get_lesson_content(self, lesson_id):
        """Obtiene el contenido completo de una lección"""
        lesson = LESSONS_STRUCTURE.get(lesson_id)
        if not lesson:
            return None
        
        content = {
            "id": lesson_id,
            "title": lesson["title"],
            "description": lesson["description"],
            "categories": [],
            "total_words": 0
        }
        
        # Agregar palabras de cada categoría
        for category in lesson["categories"]:
            words = get_words_by_category(category)
            category_data = {
                "name": category,
                "words": words,
                "word_count": len(words)
            }
            content["categories"].append(category_data)
            content["total_words"] += len(words)
        
        return content
    
    def mark_lesson_completed(self, lesson_id, score):
        """Marca una lección como completada"""
        if lesson_id not in self.user_progress["completed_lessons"]:
            self.user_progress["completed_lessons"].append(lesson_id)
        
        self.user_progress["scores"][lesson_id] = score
        self.save_progress()
    
    def get_user_progress(self):
        """Obtiene el progreso general del usuario"""
        total_lessons = len(self.lessons)
        completed = len(self.user_progress["completed_lessons"])
        
        return {
            "total_lessons": total_lessons,
            "completed_lessons": completed,
            "progress_percentage": (completed / total_lessons) * 100 if total_lessons > 0 else 0,
            "completed_ids": self.user_progress["completed_lessons"],
            "scores": self.user_progress["scores"]
        }

# Instancia global del gestor de lecciones
lesson_manager = LessonManager()