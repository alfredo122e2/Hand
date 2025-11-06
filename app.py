"""
HandSpeak - Aplicación Web para aprendizaje de LESSA
"""

from flask import Flask, render_template, jsonify, request
from lessa_dictionary import LESSA_DICTIONARY, get_lessa_categories, get_words_by_category
from lessons_structure import get_all_lessons, get_lesson
from lesson_manager import lesson_manager
from assets_manager import assets_manager

app = Flask(__name__)

# Configuración
app.config['SECRET_KEY'] = 'handspeak-lessa-secret-key-2024'

# Rutas principales
@app.route('/')
def landing():
    """Página de inicio"""
    return render_template('landing.html')

@app.route('/lessons')
def lessons():
    """Lista de todas las lecciones"""
    return render_template('lessons.html')

@app.route('/lesson/<int:lesson_id>')
def lesson_detail(lesson_id):
    """Detalle de una lección específica"""
    lesson_data = get_lesson_by_order(lesson_id)
    if not lesson_data:
        return "Lección no encontrada", 404
    
    # Obtener contenido completo de la lección
    lesson_content = lesson_manager.get_lesson_content(f"clase_{lesson_id}")
    return render_template('lesson_detail.html', lesson=lesson_content)

@app.route('/practice')
def practice():
    """Página de práctica con cámara"""
    lesson_id = request.args.get('lesson_id', 'all')
    return render_template('practice.html', lesson_id=lesson_id)

@app.route('/validation')
def validation():
    """Página de validación de progreso"""
    return render_template('validation.html')

# APIs para datos
@app.route('/api/lessons')
def api_lessons():
    """API para obtener todas las lecciones"""
    lessons = get_all_lessons()
    progress = lesson_manager.get_user_progress()
    
    return jsonify({
        'lessons': lessons,
        'progress': progress
    })

@app.route('/api/lesson/<lesson_id>')
def api_lesson_detail(lesson_id):
    """API para obtener detalle de lección"""
    lesson_content = lesson_manager.get_lesson_content(lesson_id)
    if not lesson_content:
        return jsonify({'error': 'Lección no encontrada'}), 404
    
    return jsonify(lesson_content)

@app.route('/api/categories')
def api_categories():
    """API para obtener todas las categorías"""
    return jsonify(get_lessa_categories())

@app.route('/api/category/<category_name>')
def api_category_words(category_name):
    """API para obtener palabras de una categoría"""
    words = get_words_by_category(category_name)
    if not words:
        return jsonify({'error': 'Categoría no encontrada'}), 404
    
    # Obtener imágenes para cada palabra
    words_with_images = []
    for word in words:
        image_data = assets_manager.get_image_base64(category_name, word)
        words_with_images.append({
            'word': word,
            'image': image_data,
            'description': LESSA_DICTIONARY.get(category_name, {}).get(word, '')
        })
    
    return jsonify({
        'category': category_name,
        'words': words_with_images
    })

@app.route('/api/progress', methods=['GET', 'POST'])
def api_progress():
    """API para gestionar progreso del usuario"""
    if request.method == 'POST':
        data = request.get_json()
        lesson_id = data.get('lesson_id')
        score = data.get('score', 0)
        
        lesson_manager.mark_lesson_completed(lesson_id, score)
        return jsonify({'status': 'success', 'message': 'Progreso actualizado'})
    
    else:
        progress = lesson_manager.get_user_progress()
        return jsonify(progress)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API para predicción de señas (placeholder)"""
    # Esta función se conectará con el modelo de ML
    return jsonify({
        'predicted_sign': 'hola',
        'confidence': 0.85,
        'status': 'success'
    })

# Funciones auxiliares
def get_lesson_by_order(order):
    """Obtiene una lección por su número de orden"""
    for lesson_id, lesson_data in get_all_lessons().items():
        if lesson_data['order'] == order:
            return lesson_data
    return None

# Manejo de errores
@app.errorhandler(404)
def not_found(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('500.html'), 500

if __name__ == '__main__':
    print("🚀 Iniciando HandSpeak - Aplicación LESSA")
    print("📚 Categorías disponibles:", len(get_lessa_categories()))
    print("🎯 Lecciones:", len(get_all_lessons()))
    
    app.run(debug=True, host='0.0.0.0', port=5000)