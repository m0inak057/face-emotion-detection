#!/usr/bin/env python3
"""
Simple Emotion Detector with Detailed Explanations
===================================================
Easily select images from your dataset and get detailed emotion analysis.
"""

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
from pathlib import Path
import glob

# Emotion explanations
EMOTION_EXPLANATIONS = {
    'happy': {
        'description': 'Happiness is characterized by feelings of joy, contentment, and satisfaction.',
        'facial_features': [
            '✓ Corners of the mouth are pulled up into a smile',
            '✓ Cheeks are raised',
            '✓ Wrinkles appear around the outer corners of eyes (crow\'s feet)',
            '✓ Eyes may appear slightly narrowed due to raised cheeks'
        ],
        'psychology': 'Happiness is associated with positive experiences, achievements, or pleasant social interactions.',
        'color': '#FFD700',
        'emoji': '😊'
    },
    'sad': {
        'description': 'Sadness reflects feelings of loss, disappointment, or unhappiness.',
        'facial_features': [
            '✓ Corners of the mouth are pulled down',
            '✓ Inner corners of eyebrows are raised',
            '✓ Eyes may appear droopy or downcast',
            '✓ Lower lip may protrude slightly'
        ],
        'psychology': 'Sadness often results from loss, failure, or negative life events and helps process difficult emotions.',
        'color': '#4169E1',
        'emoji': '😢'
    },
    'angry': {
        'description': 'Anger is an intense emotion triggered by perceived threats or injustices.',
        'facial_features': [
            '✓ Eyebrows are lowered and drawn together',
            '✓ Vertical lines appear between the eyebrows',
            '✓ Eyes appear tense and staring',
            '✓ Lips may be pressed firmly together or open with teeth showing'
        ],
        'psychology': 'Anger serves as a defense mechanism and motivates action against perceived wrongs or obstacles.',
        'color': '#DC143C',
        'emoji': '😠'
    },
    'surprised': {
        'description': 'Surprise is a brief emotional response to unexpected events.',
        'facial_features': [
            '✓ Eyebrows are raised high',
            '✓ Eyes are wide open',
            '✓ Jaw drops open',
            '✓ Forehead shows horizontal wrinkles'
        ],
        'psychology': 'Surprise helps quickly orient attention to unexpected stimuli, can be positive or negative.',
        'color': '#FF8C00',
        'emoji': '😮'
    },
    'neutral': {
        'description': 'A neutral expression shows a calm, relaxed state without strong emotions.',
        'facial_features': [
            '✓ Face muscles are relaxed',
            '✓ Mouth is closed or slightly open',
            '✓ No obvious facial tension',
            '✓ Expression appears calm and composed'
        ],
        'psychology': 'Neutral expressions represent emotional baseline, indicating calmness, focus, or emotional control.',
        'color': '#808080',
        'emoji': '😐'
    },
    'fear': {
        'description': 'Fear is an emotional response to perceived danger or threat.',
        'facial_features': [
            '✓ Eyebrows are raised and drawn together',
            '✓ Upper eyelids are raised, lower lids tensed',
            '✓ Mouth is open with lips slightly stretched',
            '✓ Eyes appear wide with visible whites'
        ],
        'psychology': 'Fear triggers fight-or-flight response and helps avoid danger by heightening alertness.',
        'color': '#9370DB',
        'emoji': '😨'
    },
    'disgust': {
        'description': 'Disgust is a reaction to something offensive or unpleasant.',
        'facial_features': [
            '✓ Nose is wrinkled',
            '✓ Upper lip is raised',
            '✓ Lower lip may be pushed up or pulled down',
            '✓ Cheeks are raised'
        ],
        'psychology': 'Disgust protects from harmful substances and helps avoid contamination or unpleasant experiences.',
        'color': '#228B22',
        'emoji': '🤢'
    }
}

class EmotionDetector:
    def __init__(self, model_path, model_name='efficientnet_b0'):
        """Initialize the emotion detector with a trained model."""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.expressions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprised']
        
        # Load model
        print(f"Loading model from {model_path}...")
        self.model = self._create_model(model_name, len(self.expressions))
        
        checkpoint = torch.load(model_path, map_location=self.device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        
        self.model.to(self.device)
        self.model.eval()
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        print(f"✓ Model loaded successfully on {self.device}")
    
    def _create_model(self, model_name, num_classes):
        """Create the model architecture - must match training architecture."""
        if model_name == 'efficientnet_b0':
            model = models.efficientnet_b0(weights=None)
            num_features = model.classifier[1].in_features
            # Match the exact architecture used during training (improved 3-layer)
            model.classifier = nn.Sequential(
                nn.Dropout(p=0.5, inplace=False),
                nn.Linear(num_features, 256),
                nn.ReLU(inplace=False),
                nn.BatchNorm1d(256),
                nn.Dropout(p=0.4, inplace=False),
                nn.Linear(256, 128),
                nn.ReLU(inplace=False),
                nn.BatchNorm1d(128),
                nn.Dropout(p=0.3, inplace=False),
                nn.Linear(128, num_classes)
            )
        elif model_name == 'resnet50':
            model = models.resnet50(weights=None)
            num_features = model.fc.in_features
            model.fc = nn.Sequential(
                nn.Dropout(p=0.5),
                nn.Linear(num_features, 256),
                nn.ReLU(),
                nn.BatchNorm1d(256),
                nn.Dropout(p=0.4),
                nn.Linear(256, num_classes)
            )
        elif model_name == 'mobilenet_v3':
            model = models.mobilenet_v3_large(weights=None)
            num_features = model.classifier[3].in_features
            model.classifier = nn.Sequential(
                nn.Dropout(p=0.5),
                nn.Linear(num_features, 128),
                nn.Hardswish(),
                nn.BatchNorm1d(128),
                nn.Dropout(p=0.4),
                nn.Linear(128, num_classes)
            )
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        return model
    
    def predict(self, image_path):
        """Predict emotion from image and return detailed results."""
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]
        
        # Get predictions
        predicted_idx = torch.argmax(probabilities).item()
        predicted_emotion = self.expressions[predicted_idx]
        confidence = probabilities[predicted_idx].item()
        
        # Get all probabilities
        all_probs = {self.expressions[i]: probabilities[i].item() 
                     for i in range(len(self.expressions))}
        
        return {
            'emotion': predicted_emotion,
            'confidence': confidence,
            'probabilities': all_probs,
            'image': image,
            'image_path': image_path
        }
    
    def visualize_result(self, result, save_path=None):
        """Create a detailed visualization of the emotion detection result."""
        emotion = result['emotion']
        confidence = result['confidence']
        probs = result['probabilities']
        image = result['image']
        info = EMOTION_EXPLANATIONS[emotion]
        
        # Create figure with subplots
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.3)
        
        # 1. Original Image (top left, larger)
        ax_img = fig.add_subplot(gs[0:2, 0])
        ax_img.imshow(image)
        ax_img.axis('off')
        ax_img.set_title('Analyzed Image', fontsize=14, fontweight='bold', pad=10)
        
        # Add emotion label on image
        bbox_props = dict(boxstyle='round,pad=0.5', facecolor=info['color'], 
                         alpha=0.8, edgecolor='white', linewidth=2)
        ax_img.text(0.5, -0.05, f"{info['emoji']} {emotion.upper()}", 
                   transform=ax_img.transAxes, fontsize=16, 
                   ha='center', bbox=bbox_props, color='white', fontweight='bold')
        
        # 2. Confidence Bar (top middle)
        ax_conf = fig.add_subplot(gs[0, 1:])
        ax_conf.barh([0], [confidence], color=info['color'], height=0.6, alpha=0.8)
        ax_conf.set_xlim(0, 1)
        ax_conf.set_ylim(-0.5, 0.5)
        ax_conf.set_xlabel('Confidence Score', fontsize=12, fontweight='bold')
        ax_conf.set_yticks([])
        ax_conf.text(confidence/2, 0, f'{confidence*100:.1f}%', 
                    ha='center', va='center', fontsize=20, 
                    fontweight='bold', color='white')
        ax_conf.set_title('Prediction Confidence', fontsize=14, fontweight='bold')
        ax_conf.grid(axis='x', alpha=0.3)
        
        # 3. All Probabilities (middle right)
        ax_probs = fig.add_subplot(gs[1, 1:])
        sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        emotions_list = [e[0] for e in sorted_probs]
        values = [e[1] for e in sorted_probs]
        colors = [EMOTION_EXPLANATIONS[e]['color'] for e in emotions_list]
        
        bars = ax_probs.barh(emotions_list, values, color=colors, alpha=0.7)
        ax_probs.set_xlabel('Probability', fontsize=11, fontweight='bold')
        ax_probs.set_title('All Emotion Probabilities', fontsize=14, fontweight='bold')
        ax_probs.set_xlim(0, max(values) * 1.1)
        
        # Add percentage labels
        for i, (bar, val) in enumerate(zip(bars, values)):
            ax_probs.text(val + 0.01, i, f'{val*100:.1f}%', 
                         va='center', fontsize=10, fontweight='bold')
        
        ax_probs.grid(axis='x', alpha=0.3)
        
        # 4. Emotion Description (bottom left)
        ax_desc = fig.add_subplot(gs[2, 0])
        ax_desc.axis('off')
        
        desc_text = f"{info['emoji']} {emotion.upper()}\n\n"
        desc_text += f"Description:\n{info['description']}\n\n"
        desc_text += f"Psychology:\n{info['psychology']}"
        
        ax_desc.text(0.05, 0.95, desc_text, transform=ax_desc.transAxes,
                    fontsize=10, va='top', wrap=True,
                    bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3))
        
        # 5. Facial Features (bottom middle-right)
        ax_features = fig.add_subplot(gs[2, 1:])
        ax_features.axis('off')
        
        features_text = "Key Facial Features:\n\n"
        features_text += "\n".join(info['facial_features'])
        
        ax_features.text(0.05, 0.95, features_text, transform=ax_features.transAxes,
                        fontsize=10, va='top', family='monospace',
                        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.3))
        
        # Overall title
        fig.suptitle('🎭 Facial Emotion Recognition - Detailed Analysis',
                    fontsize=18, fontweight='bold', y=0.98)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Visualization saved to: {save_path}")
        
        plt.show()
    
    def print_detailed_analysis(self, result):
        """Print detailed text analysis of the emotion."""
        emotion = result['emotion']
        confidence = result['confidence']
        info = EMOTION_EXPLANATIONS[emotion]
        
        print("\n" + "="*80)
        print(f"{'🎭 EMOTION ANALYSIS REPORT':^80}")
        print("="*80)
        
        print(f"\n📁 Image: {os.path.basename(result['image_path'])}")
        
        print(f"\n{info['emoji']} DETECTED EMOTION: {emotion.upper()}")
        print(f"{'─'*80}")
        print(f"Confidence Score: {confidence*100:.2f}%")
        print(f"Confidence Level: {'●' * int(confidence * 10)}{'○' * (10 - int(confidence * 10))}")
        
        print(f"\n📝 DESCRIPTION:")
        print(f"{'─'*80}")
        print(f"   {info['description']}")
        
        print(f"\n🧠 PSYCHOLOGICAL INSIGHT:")
        print(f"{'─'*80}")
        print(f"   {info['psychology']}")
        
        print(f"\n👤 KEY FACIAL FEATURES:")
        print(f"{'─'*80}")
        for feature in info['facial_features']:
            print(f"   {feature}")
        
        print(f"\n📊 ALL EMOTION PROBABILITIES:")
        print(f"{'─'*80}")
        sorted_probs = sorted(result['probabilities'].items(), 
                             key=lambda x: x[1], reverse=True)
        for i, (emo, prob) in enumerate(sorted_probs, 1):
            emoji = EMOTION_EXPLANATIONS[emo]['emoji']
            bar = '█' * int(prob * 40)
            print(f"   {i}. {emoji} {emo.capitalize():<12} {prob*100:5.1f}% {bar}")
        
        print("\n" + "="*80)

def find_dataset_images(dataset_dir='dataset'):
    """Find all images in the dataset organized by emotion."""
    if not os.path.exists(dataset_dir):
        return {}
    
    emotions = {}
    for emotion_folder in os.listdir(dataset_dir):
        folder_path = os.path.join(dataset_dir, emotion_folder)
        if os.path.isdir(folder_path):
            # Find all image files
            images = []
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.gif']:
                images.extend(glob.glob(os.path.join(folder_path, ext)))
            if images:
                emotions[emotion_folder] = images
    
    return emotions

def main():
    """Main interactive function."""
    print("="*80)
    print(f"{'🎭 SIMPLE EMOTION DETECTOR':^80}")
    print("="*80)
    print()
    
    # Check for model
    model_path = 'models/best_model.pth'
    if not os.path.exists(model_path):
        print(f"❌ Error: Model file '{model_path}' not found!")
        print(f"   Please train a model first.")
        sys.exit(1)
    
    # Initialize detector
    try:
        detector = EmotionDetector(model_path)
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        sys.exit(1)
    
    # Find images in dataset
    print("\n🔍 Scanning dataset folder...")
    emotions = find_dataset_images('dataset')
    
    if not emotions:
        print("❌ No images found in dataset folder!")
        print("   Make sure you have a 'dataset' folder with emotion subfolders.")
        sys.exit(1)
    
    print(f"✓ Found {len(emotions)} emotion categories with images")
    
    while True:
        print("\n" + "─"*80)
        print("📂 Available Emotions in Dataset:")
        print("─"*80)
        
        emotion_list = sorted(emotions.keys())
        for i, emotion in enumerate(emotion_list, 1):
            count = len(emotions[emotion])
            print(f"  {i}. {emotion.capitalize():<15} ({count} images)")
        
        print(f"  0. Enter custom image path")
        print(f"  q. Quit")
        print("─"*80)
        
        choice = input("\n👉 Select an emotion category (number): ").strip().lower()
        
        if choice == 'q':
            print("\n👋 Thank you for using the Emotion Detector!")
            print("="*80)
            break
        
        if choice == '0':
            image_path = input("\n📁 Enter the path to your image: ").strip()
            if not os.path.exists(image_path):
                print(f"❌ Error: File '{image_path}' not found!")
                continue
        else:
            try:
                idx = int(choice) - 1
                if idx < 0 or idx >= len(emotion_list):
                    print("❌ Invalid selection!")
                    continue
                
                selected_emotion = emotion_list[idx]
                images = emotions[selected_emotion]
                
                print(f"\n📷 Images in '{selected_emotion}' folder:")
                print("─"*80)
                for i, img in enumerate(images[:20], 1):  # Show first 20
                    print(f"  {i}. {os.path.basename(img)}")
                
                if len(images) > 20:
                    print(f"  ... and {len(images) - 20} more")
                
                img_choice = input(f"\n👉 Select an image (1-{min(20, len(images))}): ").strip()
                
                try:
                    img_idx = int(img_choice) - 1
                    if img_idx < 0 or img_idx >= len(images):
                        print("❌ Invalid selection!")
                        continue
                    
                    image_path = images[img_idx]
                except ValueError:
                    print("❌ Please enter a valid number!")
                    continue
                
            except ValueError:
                print("❌ Invalid selection!")
                continue
        
        print(f"\n🔍 Analyzing: {os.path.basename(image_path)}")
        print("   Please wait...")
        
        try:
            # Predict emotion
            result = detector.predict(image_path)
            
            # Print detailed analysis
            detector.print_detailed_analysis(result)
            
            # Ask if user wants visualization
            show_viz = input("\n🎨 Show detailed visualization? (y/n): ").strip().lower()
            
            if show_viz == 'y':
                # Create output directory
                output_dir = 'emotion_analysis_results'
                os.makedirs(output_dir, exist_ok=True)
                
                # Generate output filename
                base_name = os.path.splitext(os.path.basename(image_path))[0]
                output_path = os.path.join(output_dir, f'{base_name}_analysis.png')
                
                # Show visualization
                detector.visualize_result(result, save_path=output_path)
            
            print("\n✓ Analysis complete!")
        
        except Exception as e:
            print(f"\n❌ Error during analysis: {e}")
            import traceback
            traceback.print_exc()

if __name__ == '__main__':
    main()
