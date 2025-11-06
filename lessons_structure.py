"""
Estructura de lecciones basada en el manual oficial LESSA
Organizado por clases según el PDF
"""

LESSONS_STRUCTURE = {
    "clase_1": {
        "title": "Clase 1: Fundamentos Básicos",
        "description": "Abecedario y saludos esenciales",
        "categories": ["abecedario", "saludos"],
        "order": 1,
        "estimated_time": "30 minutos",
        "difficulty": "Principiante"
    },
    
    "clase_2": {
        "title": "Clase 2: Pronombres y Números",
        "description": "Pronombres personales y sistema numérico",
        "categories": ["pronombres", "numeros"],
        "order": 2,
        "estimated_time": "45 minutos",
        "difficulty": "Principiante"
    },
    
    "clase_3": {
        "title": "Clase 3: Colores, Preguntas y Tiempo",
        "description": "Colores, preguntas básicas y conceptos de tiempo",
        "categories": ["colores", "preguntas", "dias_semana", "meses_año"],
        "order": 3,
        "estimated_time": "60 minutos",
        "difficulty": "Principiante"
    },
    
    "clase_4": {
        "title": "Clase 4: Tiempo y Relaciones Personales",
        "description": "Conceptos temporales, estado civil y género",
        "categories": ["tiempo", "estado_civil", "genero"],
        "order": 4,
        "estimated_time": "50 minutos",
        "difficulty": "Intermedio"
    },
    
    "clase_5": {
        "title": "Clase 5: Familia y Escuela",
        "description": "Relaciones familiares y personal escolar",
        "categories": ["familia", "personal_escolar"],
        "order": 5,
        "estimated_time": "55 minutos",
        "difficulty": "Intermedio"
    },
    
    "clase_6": {
        "title": "Clase 6: Entorno Escolar",
        "description": "Útiles escolares y objetos del aula",
        "categories": ["utiles_escolares", "objetos_aula"],
        "order": 6,
        "estimated_time": "40 minutos",
        "difficulty": "Intermedio"
    },
    
    "clase_7": {
        "title": "Clase 7: Materias y Cuerpo Humano",
        "description": "Materias académicas, dependencias escolares y partes del cuerpo",
        "categories": ["materias", "dependencias_escuela", "partes_cuerpo"],
        "order": 7,
        "estimated_time": "70 minutos",
        "difficulty": "Intermedio"
    },
    
    "clase_8": {
        "title": "Clase 8: Verbos y Geografía",
        "description": "Acciones comunes y países centroamericanos",
        "categories": ["verbos", "paises_centroamerica"],
        "order": 8,
        "estimated_time": "65 minutos",
        "difficulty": "Avanzado"
    },
    
    "clase_9": {
        "title": "Clase 9: Vestimenta y Cultura",
        "description": "Prendas de vestir, adjetivos y días festivos",
        "categories": ["prendas_vestir", "adjetivos", "dias_festivos"],
        "order": 9,
        "estimated_time": "75 minutos",
        "difficulty": "Avanzado"
    },
    
    "clase_10": {
        "title": "Clase 10: Naturaleza y Geografía Nacional",
        "description": "Animales y departamentos de El Salvador",
        "categories": ["animales", "departamentos_el_salvador"],
        "order": 10,
        "estimated_time": "80 minutos",
        "difficulty": "Avanzado"
    }
}

def get_lesson(lesson_id):
    """Obtiene la estructura de una lección específica"""
    return LESSONS_STRUCTURE.get(lesson_id)

def get_all_lessons():
    """Retorna todas las lecciones en orden"""
    return sorted(LESSONS_STRUCTURE.values(), key=lambda x: x["order"])

def get_lesson_by_order(order):
    """Obtiene una lección por su número de orden"""
    for lesson in LESSONS_STRUCTURE.values():
        if lesson["order"] == order:
            return lesson
    return None