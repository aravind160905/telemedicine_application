import os
import json
import numpy as np
import pandas as pd
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS
import sqlite3
import hashlib
import logging
from typing import Dict, List, Tuple, Optional

# ML and NLP libraries
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
import nltk
import re

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
except:
    pass

app = Flask(__name__)
CORS(app)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MedicalKnowledgeBase:
    """Advanced medical knowledge base inspired by Docus AI and Infermedica"""
    
    def __init__(self):
        self.conditions_db = {
            # Respiratory Conditions
            "common_cold": {
                "symptoms": ["runny nose", "sneezing", "sore throat", "cough", "congestion", "mild fever", "headache", "fatigue"],
                "description": "Viral infection of the upper respiratory tract",
                "severity": "mild",
                "category": "respiratory",
                "age_groups": ["adults", "children", "elderly"],
                "duration": "7-10 days",
                "specialist": "General Practitioner",
                "recommendations": [
                    "Rest and drink plenty of fluids",
                    "Use saline nasal drops for congestion",
                    "Gargle with warm salt water for sore throat",
                    "Take over-the-counter pain relievers if needed"
                ],
                "red_flags": ["difficulty breathing", "high fever over 102°F", "severe headache"],
                "icd10": "J00"
            },
            
            "covid_19": {
                "symptoms": ["fever", "cough", "shortness of breath", "loss of taste", "loss of smell", "fatigue", "body aches", "headache", "sore throat"],
                "description": "Viral respiratory illness caused by SARS-CoV-2",
                "severity": "moderate",
                "category": "respiratory",
                "age_groups": ["adults", "elderly"],
                "duration": "2-6 weeks",
                "specialist": "Infectious Disease Specialist",
                "recommendations": [
                    "Isolate immediately",
                    "Monitor oxygen levels",
                    "Stay hydrated",
                    "Seek immediate care if breathing difficulties"
                ],
                "red_flags": ["severe shortness of breath", "chest pain", "confusion", "blue lips"],
                "icd10": "U07.1"
            },
            
            "bronchitis": {
                "symptoms": ["persistent cough", "mucus production", "chest discomfort", "shortness of breath", "fatigue", "low fever"],
                "description": "Inflammation of the lining of bronchial tubes",
                "severity": "moderate",
                "category": "respiratory",
                "age_groups": ["adults", "elderly"],
                "duration": "2-3 weeks",
                "specialist": "Pulmonologist",
                "recommendations": [
                    "Use a humidifier",
                    "Drink warm liquids",
                    "Avoid smoke and irritants",
                    "Get plenty of rest"
                ],
                "red_flags": ["blood in mucus", "high fever", "severe shortness of breath"],
                "icd10": "J20.9"
            },

            # Gastrointestinal Conditions
            "gastroenteritis": {
                "symptoms": ["nausea", "vomiting", "diarrhea", "stomach cramps", "abdominal pain", "fever", "dehydration"],
                "description": "Inflammation of stomach and intestinal lining",
                "severity": "moderate",
                "category": "gastrointestinal",
                "age_groups": ["adults", "children"],
                "duration": "3-7 days",
                "specialist": "Gastroenterologist",
                "recommendations": [
                    "Stay hydrated with clear fluids",
                    "Follow BRAT diet (Bananas, Rice, Applesauce, Toast)",
                    "Avoid dairy and fatty foods",
                    "Rest and gradually return to normal diet"
                ],
                "red_flags": ["severe dehydration", "blood in vomit", "high fever", "severe abdominal pain"],
                "icd10": "K59.1"
            },

            # Cardiovascular Conditions
            "hypertension": {
                "symptoms": ["high blood pressure", "headaches", "dizziness", "blurred vision", "chest pain", "shortness of breath"],
                "description": "Persistently high blood pressure",
                "severity": "serious",
                "category": "cardiovascular",
                "age_groups": ["adults", "elderly"],
                "duration": "chronic",
                "specialist": "Cardiologist",
                "recommendations": [
                    "Monitor blood pressure regularly",
                    "Reduce sodium intake",
                    "Exercise regularly",
                    "Maintain healthy weight",
                    "Limit alcohol consumption"
                ],
                "red_flags": ["severe chest pain", "severe headache", "vision changes", "difficulty breathing"],
                "icd10": "I10"
            },

            # Neurological Conditions
            "migraine": {
                "symptoms": ["severe headache", "nausea", "light sensitivity", "sound sensitivity", "visual disturbances", "throbbing pain"],
                "description": "Recurring headache disorder",
                "severity": "moderate",
                "category": "neurological",
                "age_groups": ["adults", "teenagers"],
                "duration": "4-72 hours",
                "specialist": "Neurologist",
                "recommendations": [
                    "Rest in dark, quiet room",
                    "Apply cold or warm compress",
                    "Stay hydrated",
                    "Identify and avoid triggers"
                ],
                "red_flags": ["sudden severe headache", "fever with headache", "confusion", "vision loss"],
                "icd10": "G43.9"
            },

            # Musculoskeletal Conditions
            "arthritis": {
                "symptoms": ["joint pain", "joint stiffness", "swelling", "reduced range of motion", "morning stiffness"],
                "description": "Inflammation of one or more joints",
                "severity": "moderate",
                "category": "musculoskeletal",
                "age_groups": ["adults", "elderly"],
                "duration": "chronic",
                "specialist": "Rheumatologist",
                "recommendations": [
                    "Regular gentle exercise",
                    "Maintain healthy weight",
                    "Apply heat or cold therapy",
                    "Take anti-inflammatory medications as prescribed"
                ],
                "red_flags": ["severe joint deformity", "inability to move joint", "signs of infection"],
                "icd10": "M19.9"
            },

            # Dermatological Conditions
            "eczema": {
                "symptoms": ["itchy skin", "red patches", "dry skin", "rash", "skin inflammation", "scaling"],
                "description": "Chronic inflammatory skin condition",
                "severity": "mild",
                "category": "dermatological",
                "age_groups": ["adults", "children"],
                "duration": "chronic",
                "specialist": "Dermatologist",
                "recommendations": [
                    "Keep skin moisturized",
                    "Avoid known triggers",
                    "Use gentle, fragrance-free products",
                    "Apply topical treatments as prescribed"
                ],
                "red_flags": ["signs of infection", "severe widespread rash", "fever with rash"],
                "icd10": "L30.9"
            }
        }
        
        self.symptom_synonyms = {
            "fever": ["temperature", "pyrexia", "high temperature", "hot", "burning up"],
            "headache": ["head pain", "cephalgia", "migraine", "head pressure"],
            "cough": ["coughing", "hacking", "dry cough", "productive cough"],
            "fatigue": ["tiredness", "exhaustion", "weakness", "lethargy"],
            "nausea": ["feeling sick", "queasy", "sick to stomach"],
            "shortness of breath": ["breathlessness", "dyspnea", "difficulty breathing"],
            "chest pain": ["chest discomfort", "chest pressure", "chest tightness"],
            "diarrhea": ["loose stools", "watery stools", "frequent bowel movements"],
            "vomiting": ["throwing up", "being sick", "retching"],
            "dizziness": ["lightheadedness", "vertigo", "spinning sensation"]
        }

class AdvancedSymptomAnalyzer:
    """AI-powered symptom analysis engine"""
    
    def __init__(self, knowledge_base: MedicalKnowledgeBase):
        self.kb = knowledge_base
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self.symptom_classifier = MultinomialNB()
        self.severity_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self._initialize_models()
        
    def _initialize_models(self):
        """Initialize and train ML models"""
        # Prepare training data
        conditions = []
        symptom_texts = []
        severities = []
        
        for condition, data in self.kb.conditions_db.items():
            symptom_text = " ".join(data["symptoms"])
            conditions.append(condition)
            symptom_texts.append(symptom_text)
            severities.append(self._encode_severity(data["severity"]))
        
        # Train vectorizer and classifiers
        X = self.vectorizer.fit_transform(symptom_texts)
        
        # Train condition classifier
        self.symptom_classifier.fit(X, conditions)
        
        # Train severity classifier
        self.severity_classifier.fit(X, severities)
        
    def _encode_severity(self, severity: str) -> int:
        """Encode severity levels"""
        mapping = {"mild": 1, "moderate": 2, "serious": 3, "critical": 4}
        return mapping.get(severity, 2)
    
    def _decode_severity(self, encoded: int) -> str:
        """Decode severity levels"""
        mapping = {1: "mild", 2: "moderate", 3: "serious", 4: "critical"}
        return mapping.get(encoded, "moderate")
    
    def preprocess_symptoms(self, symptoms_text: str) -> str:
        """Clean and preprocess symptom text"""
        # Convert to lowercase
        text = symptoms_text.lower()
        
        # Expand symptom synonyms
        for main_symptom, synonyms in self.kb.symptom_synonyms.items():
            for synonym in synonyms:
                text = text.replace(synonym, main_symptom)
        
        # Remove extra whitespace and punctuation
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def analyze_symptoms(self, symptoms_text: str, age: int = 30, gender: str = "unknown") -> Dict:
        """Main symptom analysis function"""
        try:
            # Preprocess input
            processed_symptoms = self.preprocess_symptoms(symptoms_text)
            
            if not processed_symptoms:
                raise ValueError("No valid symptoms detected")
            
            # Vectorize input symptoms
            symptom_vector = self.vectorizer.transform([processed_symptoms])
            
            # Get condition predictions with probabilities
            condition_probs = self.symptom_classifier.predict_proba(symptom_vector)[0]
            condition_classes = self.symptom_classifier.classes_
            
            # Get severity prediction
            severity_encoded = self.severity_classifier.predict(symptom_vector)[0]
            predicted_severity = self._decode_severity(severity_encoded)
            
            # Calculate similarity scores for all conditions
            results = []
            for i, condition in enumerate(condition_classes):
                if condition_probs[i] > 0.01:  # Minimum threshold
                    condition_data = self.kb.conditions_db[condition]
                    
                    # Calculate detailed similarity
                    condition_symptoms = " ".join(condition_data["symptoms"])
                    condition_vector = self.vectorizer.transform([condition_symptoms])
                    similarity = cosine_similarity(symptom_vector, condition_vector)[0][0]
                    
                    # Age and gender adjustments
                    age_group = self._determine_age_group(age)
                    age_factor = 1.0 if age_group in condition_data["age_groups"] else 0.8
                    
                    final_confidence = (condition_probs[i] * 0.7 + similarity * 0.3) * age_factor
                    
                    results.append({
                        "condition": condition.replace('_', ' ').title(),
                        "confidence": round(final_confidence * 100, 1),
                        "probability": round(condition_probs[i] * 100, 1),
                        "similarity": round(similarity * 100, 1),
                        "description": condition_data["description"],
                        "severity": condition_data["severity"],
                        "category": condition_data["category"],
                        "specialist": condition_data["specialist"],
                        "duration": condition_data["duration"],
                        "recommendations": condition_data["recommendations"],
                        "red_flags": condition_data["red_flags"],
                        "icd10": condition_data["icd10"]
                    })
            
            # Sort by confidence and return top results
            results.sort(key=lambda x: x["confidence"], reverse=True)
            
            # Generate triage recommendation
            triage = self._generate_triage_recommendation(results[:3], processed_symptoms)
            
            return {
                "status": "success",
                "input_symptoms": symptoms_text,
                "processed_symptoms": processed_symptoms.split(),
                "predicted_severity": predicted_severity,
                "possible_conditions": results[:5],  # Top 5 conditions
                "triage_recommendation": triage,
                "analysis_timestamp": datetime.now().isoformat(),
                "confidence_threshold": "Results shown have >1% confidence",
                "medical_disclaimer": "This AI analysis is for informational purposes only and should not replace professional medical consultation."
            }
            
        except Exception as e:
            logger.error(f"Error in symptom analysis: {str(e)}")
            return {
                "status": "error",
                "error": str(e),
                "message": "Unable to analyze symptoms. Please try again."
            }
    
    def _determine_age_group(self, age: int) -> str:
        """Determine age group category"""
        if age < 18:
            return "children"
        elif age < 65:
            return "adults"
        else:
            return "elderly"
    
    def _generate_triage_recommendation(self, top_conditions: List[Dict], symptoms: str) -> Dict:
        """Generate triage recommendation based on analysis"""
        if not top_conditions:
            return {
                "level": "consult_gp",
                "urgency": "routine",
                "message": "Consult your GP for proper evaluation"
            }
        
        top_condition = top_conditions[0]
        severity = top_condition["severity"]
        
        # Check for red flag symptoms
        red_flags_present = []
        for condition in top_conditions:
            for flag in condition["red_flags"]:
                if flag.lower() in symptoms.lower():
                    red_flags_present.append(flag)
        
        if red_flags_present or severity == "critical":
            return {
                "level": "emergency",
                "urgency": "immediate",
                "message": "Seek immediate emergency medical attention",
                "red_flags_detected": red_flags_present
            }
        elif severity == "serious":
            return {
                "level": "urgent_care",
                "urgency": "within_24_hours",
                "message": "Seek medical attention within 24 hours"
            }
        elif severity == "moderate":
            return {
                "level": "consult_doctor",
                "urgency": "within_few_days",
                "message": "Schedule appointment with healthcare provider"
            }
        else:
            return {
                "level": "self_care",
                "urgency": "monitor",
                "message": "Monitor symptoms and practice self-care"
            }

# Initialize the AI system
knowledge_base = MedicalKnowledgeBase()
symptom_analyzer = AdvancedSymptomAnalyzer(knowledge_base)

# Database setup for session tracking
def init_db():
    """Initialize SQLite database for session tracking"""
    conn = sqlite3.connect('symptom_checker.db')
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS symptom_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT UNIQUE,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            symptoms TEXT,
            age INTEGER,
            gender TEXT,
            location TEXT,
            results TEXT,
            feedback INTEGER DEFAULT NULL
        )
    ''')
    
    conn.commit()
    conn.close()

# Initialize database
init_db()

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'service': 'Nabha AI Symptom Checker',
        'version': '2.0',
        'capabilities': [
            'Advanced symptom analysis',
            'Multi-condition prediction',
            'Triage recommendations',
            'Severity assessment',
            'Medical knowledge base'
        ]
    })

@app.route('/api/analyze-symptoms', methods=['POST'])
def analyze_symptoms():
    """Main symptom analysis endpoint"""
    try:
        data = request.get_json()
        
        # Validate input
        symptoms = data.get('symptoms', '').strip()
        if not symptoms:
            return jsonify({
                'status': 'error',
                'error': 'No symptoms provided',
                'message': 'Please describe your symptoms'
            }), 400
        
        age = int(data.get('age', 30))
        gender = data.get('gender', 'unknown').lower()
        location = data.get('location', '')
        
        # Generate session ID
        session_data = f"{symptoms}{age}{gender}{datetime.now().isoformat()}"
        session_id = hashlib.md5(session_data.encode()).hexdigest()[:16]
        
        # Perform analysis
        results = symptom_analyzer.analyze_symptoms(symptoms, age, gender)
        
        # Store session in database
        conn = sqlite3.connect('symptom_checker.db')
        cursor = conn.cursor()
        cursor.execute('''
            INSERT OR REPLACE INTO symptom_sessions 
            (session_id, symptoms, age, gender, location, results)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (session_id, symptoms, age, gender, location, json.dumps(results)))
        conn.commit()
        conn.close()
        
        # Add session ID to results
        results['session_id'] = session_id
        
        return jsonify(results)
        
    except Exception as e:
        logger.error(f"Error in analyze_symptoms: {str(e)}")
        return jsonify({
            'status': 'error',
            'error': str(e),
            'message': 'An error occurred during analysis'
        }), 500

@app.route('/api/get-follow-up-questions', methods=['POST'])
def get_follow_up_questions():
    """Get intelligent follow-up questions based on initial symptoms"""
    try:
        data = request.get_json()
        session_id = data.get('session_id')
        
        if not session_id:
            return jsonify({'error': 'Session ID required'}), 400
        
        # Retrieve session data
        conn = sqlite3.connect('symptom_checker.db')
        cursor = conn.cursor()
        cursor.execute('SELECT results FROM symptom_sessions WHERE session_id = ?', (session_id,))
        row = cursor.fetchone()
        conn.close()
        
        if not row:
            return jsonify({'error': 'Session not found'}), 404
        
        results = json.loads(row[0])
        top_conditions = results.get('possible_conditions', [])[:3]
        
        # Generate intelligent follow-up questions
        questions = []
        
        if top_conditions:
            # Generate condition-specific questions
            for condition in top_conditions:
                condition_name = condition['condition'].lower()
                
                if 'respiratory' in condition.get('category', ''):
                    questions.extend([
                        "Do you have difficulty breathing or shortness of breath?",
                        "Are you experiencing chest pain or tightness?",
                        "Is your cough dry or producing mucus?"
                    ])
                elif 'gastrointestinal' in condition.get('category', ''):
                    questions.extend([
                        "How many times have you vomited in the last 24 hours?",
                        "Are you able to keep fluids down?",
                        "Do you have blood in your stool or vomit?"
                    ])
                elif 'cardiovascular' in condition.get('category', ''):
                    questions.extend([
                        "Have you checked your blood pressure recently?",
                        "Do you experience chest pain during physical activity?",
                        "Are you taking any blood pressure medications?"
                    ])
        
        # Remove duplicates and limit questions
        questions = list(dict.fromkeys(questions))[:5]
        
        if not questions:
            questions = [
                "How long have you been experiencing these symptoms?",
                "Have you taken any medications for these symptoms?",
                "Do you have any known allergies or medical conditions?"
            ]
        
        return jsonify({
            'status': 'success',
            'follow_up_questions': questions,
            'instructions': 'Please answer these questions to improve diagnosis accuracy'
        })
        
    except Exception as e:
        logger.error(f"Error generating follow-up questions: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/submit-feedback', methods=['POST'])
def submit_feedback():
    """Submit feedback on symptom analysis accuracy"""
    try:
        data = request.get_json()
        session_id = data.get('session_id')
        feedback = data.get('feedback')  # 1-5 rating
        comments = data.get('comments', '')
        
        if not session_id or feedback is None:
            return jsonify({'error': 'Session ID and feedback required'}), 400
        
        # Update database with feedback
        conn = sqlite3.connect('symptom_checker.db')
        cursor = conn.cursor()
        cursor.execute('''
            UPDATE symptom_sessions 
            SET feedback = ? 
            WHERE session_id = ?
        ''', (feedback, session_id))
        conn.commit()
        conn.close()
        
        return jsonify({
            'status': 'success',
            'message': 'Thank you for your feedback'
        })
        
    except Exception as e:
        logger.error(f"Error submitting feedback: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/get-conditions-by-category', methods=['GET'])
def get_conditions_by_category():
    """Get all conditions organized by medical category"""
    categories = {}
    
    for condition, data in knowledge_base.conditions_db.items():
        category = data['category']
        if category not in categories:
            categories[category] = []
        
        categories[category].append({
            'name': condition.replace('_', ' ').title(),
            'description': data['description'],
            'severity': data['severity'],
            'common_symptoms': data['symptoms'][:3]  # Top 3 symptoms
        })
    
    return jsonify({
        'status': 'success',
        'categories': categories,
        'total_conditions': len(knowledge_base.conditions_db)
    })

if __name__ == '__main__':
    logger.info("Starting Nabha AI Symptom Checker Service...")
    app.run(debug=True, host='0.0.0.0', port=5001)
