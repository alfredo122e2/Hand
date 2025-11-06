"""
Gestor de assets para las imágenes del manual LESSA
"""
import os
from PIL import Image
import base64
from io import BytesIO

class AssetsManager:
    def __init__(self, base_path="assets/manual_images"):
        self.base_path = base_path
        self.supported_formats = ('.png', '.jpg', '.jpeg', '.gif', '.bmp')
    
    def get_image_path(self, category, word):
        """Obtiene la ruta de la imagen para una palabra específica"""
        category_path = os.path.join(self.base_path, category)
        
        if not os.path.exists(category_path):
            return None
        
        # Buscar archivos que coincidan con la palabra
        for file in os.listdir(category_path):
            if file.lower().startswith(word.lower()) and file.lower().endswith(self.supported_formats):
                return os.path.join(category_path, file)
        
        # Si no encuentra por nombre, buscar cualquier imagen en la categoría
        for file in os.listdir(category_path):
            if file.lower().endswith(self.supported_formats):
                return os.path.join(category_path, file)
        
        return None
    
    def get_image_base64(self, category, word):
        """Convierte imagen a base64 para mostrar en HTML"""
        image_path = self.get_image_path(category, word)
        
        if not image_path or not os.path.exists(image_path):
            return None
        
        try:
            with Image.open(image_path) as img:
                # Redimensionar si es muy grande
                if img.size[0] > 400 or img.size[1] > 400:
                    img.thumbnail((400, 400))
                
                buffered = BytesIO()
                img.save(buffered, format="PNG")
                img_str = base64.b64encode(buffered.getvalue()).decode()
                return f"data:image/png;base64,{img_str}"
                
        except Exception as e:
            print(f"Error procesando imagen {image_path}: {e}")
            return None
    
    def get_category_images(self, category):
        """Obtiene todas las imágenes de una categoría"""
        category_path = os.path.join(self.base_path, category)
        
        if not os.path.exists(category_path):
            return []
        
        images = []
        for file in os.listdir(category_path):
            if file.lower().endswith(self.supported_formats):
                images.append({
                    "filename": file,
                    "path": os.path.join(category_path, file),
                    "word": os.path.splitext(file)[0]  # Supone que el nombre del archivo es la palabra
                })
        
        return images

# Instancia global del gestor de assets
assets_manager = AssetsManager()