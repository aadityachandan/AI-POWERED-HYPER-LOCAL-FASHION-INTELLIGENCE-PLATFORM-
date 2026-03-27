import torch
import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

# Singleton model instantiation to speed up inferences once loaded
_model = None
_processor = None

def load_clip_model():
    """
    Loads exactly the huggingface.co/openai/clip-vit-base-patch32 model.
    """
    global _model, _processor
    if _model is None or _processor is None:
        model_id = "openai/clip-vit-base-patch32"
        print(f"Loading CLIP model '{model_id}'...")
        _model = CLIPModel.from_pretrained(model_id)
        _processor = CLIPProcessor.from_pretrained(model_id)
        _model.eval()
    return _model, _processor

def get_text_embedding(text: str):
    """
    Generates a normalized embedding for the given text.
    """
    try:
        model, processor = load_clip_model()
        inputs = processor(text=[text], return_tensors="pt", padding=True)
        with torch.no_grad():
            text_features = model.get_text_features(**inputs)
        
        # Normalize the embeddings
        text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
        return text_features.cpu().numpy()[0]
    except Exception as e:
        print(f"DEBUG: get_text_embedding failed: {e}. Falling back to random embedding.")
        emb = np.random.rand(512)
        emb = emb / np.linalg.norm(emb)
        return emb

def get_image_embedding(image_path: str):
    """
    Generates a normalized embedding for a given image path.
    """
    try:
        model, processor = load_clip_model()
        image = Image.open(image_path)
        inputs = processor(images=image, return_tensors="pt")
        with torch.no_grad():
            image_features = model.get_image_features(**inputs)
        
        # Normalize the embeddings
        image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
        return image_features.cpu().numpy()[0]
    except Exception as e:
        print(f"DEBUG: get_image_embedding failed: {e}. Falling back to random embedding.")
        emb = np.random.rand(512)
        emb = emb / np.linalg.norm(emb)
        return emb

def compute_similarity(feature_a, feature_b):
    """
    Computes cosine similarity between two feature tensors.
    """
    # Assuming both features are already normalized
    similarity = torch.nn.functional.cosine_similarity(feature_a, feature_b)
    return similarity.item()

if __name__ == "__main__":
    # Test text embeddings and similarity
    text1_emb = get_text_embedding("A man wearing a red t-shirt")
    text2_emb = get_text_embedding("A boy in crimson clothing")
    text3_emb = get_text_embedding("A blue pair of jeans")
    
    print("Similarity (Red T-shirt vs Crimson Clothing):", compute_similarity(text1_emb, text2_emb))
    print("Similarity (Red T-shirt vs Blue Jeans):", compute_similarity(text1_emb, text3_emb))
