import os
import joblib
import pandas as pd
import numpy as np
import google.generativeai as genai
import random
import time
from google.generativeai.types import FunctionDeclaration, Tool

# ==========================================
# 1. CONFIGURATION
# ==========================================
GOOGLE_API_KEY = "AIzaSyAXFmdJuPtAy5T4kr5YDy8Knm51bBtn2Eg" # <--- PASTE YOUR KEY HERE
DATA_PATH = "../processed_data/SDHAR/final_processed_data_ALL_DAYS.csv"
MODEL_PATH = "../models/SDHAR/RandomForest_first_iteration.joblib"

# Context Scope for the LLM
SYSTEM_SCOPE = """
YOU ARE: The AI Analyst for the SDHAR-HOME Project.
YOUR DATA: A dataset of 2 months of sensor readings from a smart home with 2 residents.
YOUR TOOLS: A trained Random Forest Classifier and a Historical Database.

RULES:
1. "Unknown" Activity: If the model predicts "Unknown", explain that this indicates a sensor reading the model was not trained to recognize.
2. SCOPE: Answer questions about user behavior, trends, and sensor data. 
3. FORMAT: Be concise. Use bullet points for stats.
"""

ACTIVITY_MAP_INV = {
    0: "BATHROOM ACTIVITY", 1: "CHORES", 2: "COOK", 3: "DISHWASHING", 
    4: "DRESS", 5: "EAT", 6: "LAUNDRY", 7: "MAKE SIMPLE FOOD", 
    8: "OUT HOME", 9: "PET", 10: "READ", 11: "RELAX", 
    12: "SHOWER", 13: "SLEEP", 14: "TAKE MEDS", 
    15: "WATCH TV", 16: "WORK", 17: "OTHER"
}

class SDHARAnalyst:
    def __init__(self):
        print(" [System] Loading Data & Model...")
        try:
            self.df = pd.read_csv(DATA_PATH)
            
            # --- ROBUST TIMESTAMP PROCESSING ---
            if 'timestamp' in self.df.columns:
                self.df['timestamp'] = pd.to_datetime(self.df['timestamp'], errors='coerce')
                self.df = self.df.dropna(subset=['timestamp'])
                
                # String conversion for easy filtering
                self.df['day_name'] = self.df['timestamp'].dt.day_name().astype(str)
                self.df['hour'] = self.df['timestamp'].dt.hour.astype(int)
                self.time_aware = True
                print(" [System] Timestamps processed. Trend analysis enabled.")
            else:
                self.time_aware = False
                print(" [Warning] 'timestamp' column missing. Did you run aggregate_data.py?")

            self.model = joblib.load(MODEL_PATH)
            
            # Identify sensor columns
            ignore = ['activity_user_1', 'activity_user_2', 'timestamp', 'day_name', 'hour', 'model_prediction']
            self.feature_cols = [c for c in self.df.columns if c not in ignore]
            
            # Run Batch Inference on a sample to seed "Model Trends"
            self._run_batch_inference()
            
        except Exception as e:
            print(f" [Startup Error] {e}")
            self.df = pd.DataFrame() 

    def _run_batch_inference(self):
        """Runs model on a sample to populate the 'ai_prediction' column."""
        print(" [System] Running AI Analysis on Historical Data...")
        if len(self.df) > 60:
            sample_size = min(2000, len(self.df)-61) # Small sample to save time/memory
            indices = np.random.choice(len(self.df) - 61, sample_size, replace=False)
            
            X_batch = []
            valid_idx = []
            
            for i in indices:
                # Create window and flatten
                win = self.df.iloc[i:i+60][self.feature_cols].values
                X_batch.append(win.flatten())
                valid_idx.append(i+59)
            
            preds = self.model.predict(np.array(X_batch))
            
            # Create a dedicated analysis dataframe
            self.analysis_df = self.df.iloc[valid_idx].copy()
            # FIX: Force int conversion to map correctly
            self.analysis_df['ai_prediction'] = [ACTIVITY_MAP_INV.get(int(p), "OTHER") for p in preds]
        else:
            self.analysis_df = self.df.copy()

    def analyze_model_trends(self, user="User 1", day_filter=None, time_of_day=None):
        """Returns stats based on the MODEL'S predictions."""
        print(f"   📊 Query: {user} | Day: {day_filter} | Time: {time_of_day} (Source: AI Model)")
        return self._calculate_stats(self.analysis_df, 'ai_prediction', day_filter, time_of_day)

    def analyze_ground_truth(self, user="User 1", day_filter=None, time_of_day=None):
        """Returns stats based on the CSV labels."""
        print(f"   📊 Query: {user} | Day: {day_filter} | Time: {time_of_day} (Source: Ground Truth)")
        target_col = 'activity_user_1' if '1' in str(user) else 'activity_user_2'
        return self._calculate_stats(self.df, target_col, day_filter, time_of_day)

    def _calculate_stats(self, dataframe, target_col, day, time_of_day):
        subset = dataframe.copy()
        
        # Filtering
        if self.time_aware:
            if day: subset = subset[subset['day_name'].str.lower() == str(day).lower()]
            if time_of_day:
                tod = str(time_of_day).lower()
                if "morning" in tod: subset = subset[(subset['hour'] >= 6) & (subset['hour'] < 12)]
                elif "afternoon" in tod: subset = subset[(subset['hour'] >= 12) & (subset['hour'] < 18)]
                elif "evening" in tod: subset = subset[(subset['hour'] >= 18) & (subset['hour'] < 22)]
                elif "night" in tod: subset = subset[(subset['hour'] >= 22) | (subset['hour'] < 6)]

        if len(subset) == 0: return {"result": "No data found for this period."}

        # Stats
        try:
            counts = subset[target_col].value_counts(normalize=True) * 100
            report = {}
            for act_id, pct in counts.head(5).items():
                # Fix for Ground Truth (ints) vs Model (strings)
                if isinstance(act_id, (int, np.integer, float)):
                    label = ACTIVITY_MAP_INV.get(int(act_id), "OTHER")
                else:
                    label = str(act_id)
                
                report[label] = f"{float(pct):.1f}%"
            
            return {
                "summary": f"Top activities for {user}",
                "record_count": int(len(subset)),
                "stats": report
            }
        except Exception as e:
            return {"error": str(e)}

    def check_scope(self, query):
        return "Valid" # Simplified to prevent over-rejection

def main():
    genai.configure(api_key=GOOGLE_API_KEY)
    
    try:
        analyst = SDHARAnalyst()
    except Exception as e:
        print(f"Startup Error: {e}")
        return

    # Auto-Detect Model
    try:
        models = [m.name for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]
        target = 'models/gemini-1.5-flash' if 'models/gemini-1.5-flash' in models else models[0]
    except:
        target = 'models/gemini-pro'

    print(f" [System] Connecting to {target}...")

    model = genai.GenerativeModel(
        model_name=target,
        tools=[analyst.analyze_model_trends, analyst.analyze_ground_truth],
        system_instruction=SYSTEM_SCOPE
    )

    # Start Chat with Manual Rate Limit Handling
    chat = model.start_chat(enable_automatic_function_calling=True)

    print("\n✅ AGENT ONLINE")
    print("============================================================")

    while True:
        q = input("\nUser Query > ")
        if q.lower() in ['exit', 'quit']: break
        
        # Retry Loop for 429 Errors
        max_retries = 3
        for attempt in range(max_retries):
            try:
                print("   (Agent Thinking...)")
                response = chat.send_message(q)
                print(f"AI: {response.text}")
                break # Success, exit retry loop
            except Exception as e:
                if "429" in str(e):
                    wait_time = 10 * (attempt + 1)
                    print(f"   [Rate Limit Hit] Waiting {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    print(f"Error: {e}")
                    break

if __name__ == "__main__":
    main()